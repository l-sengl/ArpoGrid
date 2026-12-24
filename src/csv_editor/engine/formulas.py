"""Dual Calc-formula & Python/Polars expression engine.

Supports:
- LibreOffice Calc formulas starting with `=` (English & German function names,
  `;` or `,` argument separators, German decimal commas, `&` string concatenation,
  cell refs `A1`/`$A$1`/`AA100`, and range refs `B1:B1000`/`B:B` for aggregates).
- `FormulaCompiler`: compiles relative row-wise Calc formulas directly into
  vectorized Polars `pl.Expr` (with per-row Calc error propagation & commercial
  rounding parity) so Auto-Fill across 1M-10M rows runs in < 1s.
- Polars (`c("Col") * 1.19`, `col_A`) and Python (`row["Col"]`, `val`, `A`, `B`)
  column transformations with 20-row live preview and 65k-batch streaming.

No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

import ast
import datetime
import math
import re
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_DOWN, ROUND_HALF_UP, ROUND_UP, Decimal, InvalidOperation
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import polars as pl
import pyarrow as pa

from csv_editor.engine._arrow_utils import (
    arrow_to_polars_type,
    build_pid_membership,
    infer_arrow_type_from_sample,
    iter_row_id_chunks,
)
from csv_editor.engine._formula_agg import (
    CondAggKind,
    build_canonical_match_key_expr,
    build_hash_lookup_conditional_agg,
    column_has_dynamic_criteria_syntax,
    eval_conditional_agg_streaming,
    has_unescaped_wildcards,
    search_calc_wildcard,
    unescape_calc_wildcards,
    wildcard_to_regex,
)
from csv_editor.engine._formula_dates import (
    VALID_WEEKDAY_TYPES,
    VALID_WEEKNUM_TYPES,
    build_date_from_ymd_expr,
    build_parse_calc_date_expr,
    compute_weekday_expr,
    compute_weeknum_expr,
    eval_date_func_scalar,
)
from csv_editor.engine.calc_parser import (
    CALC_ERROR_CODES,
    ERR_DIV0,
    ERR_NA,
    ERR_NAME,
    ERR_NUM,
    ERR_REF,
    ERR_VALUE,
    BinOpNode,
    BoolNode,
    CalcError,
    CalcNode,
    CellRefNode,
    ErrorNode,
    FuncCallNode,
    NumberNode,
    OmittedArgNode,
    RangeRefNode,
    StringNode,
    UnaryOpNode,
    UnknownNameNode,
    is_calc_error_value,
    parse_calc_formula,
)
from csv_editor.engine.calc_parser import (
    shift_calc_formula as shift_calc_formula,
)
from csv_editor.engine.exporter import (
    read_columns_as_polars_frame,
    read_columns_for_physical_ids,
    read_row_ids_slice,
)
from csv_editor.engine.numbers import (
    build_parse_float_expr,
    infer_arrow_type_from_series,
    parse_number_scalar,
    safe_series_to_sidecar_batch,
    safe_values_to_sidecar_batch,
)
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import ManagedIpcWriter, TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    INSERTED_ROW_BIT,
    CancelToken,
    ColumnRef,
    ExpressionMode,
    ProgressCallback,
    TableSnapshot,
    excel_col_name,
    noop_progress,
)
from csv_editor.i18n import t

# Canonical English Calc function names (German aliases mapped here).
# NOTE: REPLACE/ERSETZEN (position-based, 1-indexed) and SUBSTITUTE/WECHSELN
# (search-text-based) are strictly separated as in LibreOffice Calc.
_FUNC_ALIASES: dict[str, str] = {
    "IF": "IF",
    "WENN": "IF",
    "IFERROR": "IFERROR",
    "WENNFEHLER": "IFERROR",
    "SUM": "SUM",
    "SUMME": "SUM",
    "AVG": "AVG",
    "AVERAGE": "AVG",
    "MITTELWERT": "AVG",
    "MIN": "MIN",
    "MAX": "MAX",
    "COUNT": "COUNT",
    "ANZAHL": "COUNT",
    "COUNTA": "COUNTA",
    "ANZAHL2": "COUNTA",
    "ROUND": "ROUND",
    "RUNDEN": "ROUND",
    "ABS": "ABS",
    "LEFT": "LEFT",
    "LINKS": "LEFT",
    "RIGHT": "RIGHT",
    "RECHTS": "RIGHT",
    "MID": "MID",
    "TEIL": "MID",
    "LEN": "LEN",
    "LÄNGE": "LEN",
    "LAENGE": "LEN",
    "TRIM": "TRIM",
    "GLÄTTEN": "TRIM",
    "GLAETTEN": "TRIM",
    "UPPER": "UPPER",
    "GROSS": "UPPER",
    "LOWER": "LOWER",
    "KLEIN": "LOWER",
    "CONCAT": "CONCAT",
    "CONCATENATE": "CONCAT",
    "VERKETTEN": "CONCAT",
    "REPLACE": "REPLACE",
    "ERSETZEN": "REPLACE",
    "SUBSTITUTE": "SUBSTITUTE",
    "WECHSELN": "SUBSTITUTE",
    "AND": "AND",
    "UND": "AND",
    "OR": "OR",
    "ODER": "OR",
    "NOT": "NOT",
    "NICHT": "NOT",
    # Phase 34e — Date functions (DE + EN)
    "TODAY": "TODAY",
    "HEUTE": "TODAY",
    "NOW": "NOW",
    "JETZT": "NOW",
    "YEAR": "YEAR",
    "JAHR": "YEAR",
    "MONTH": "MONTH",
    "MONAT": "MONTH",
    "DAY": "DAY",
    "TAG": "DAY",
    "WEEKDAY": "WEEKDAY",
    "WOCHENTAG": "WEEKDAY",
    "WEEKNUM": "WEEKNUM",
    "KALENDERWOCHE": "WEEKNUM",
    "ISOWEEKNUM": "ISOWEEKNUM",
    "ISOKALENDERWOCHE": "ISOWEEKNUM",
    "DATE": "DATE",
    "DATUM": "DATE",
    "DAYS": "DAYS",
    "TAGE": "DAYS",
    # Phase 34e — Text, Logic, Inspection & Math functions (DE + EN)
    "FIND": "FIND",
    "FINDEN": "FIND",
    "SEARCH": "SEARCH",
    "SUCHEN": "SEARCH",
    "TEXTJOIN": "TEXTJOIN",
    "TEXTVERKETTEN": "TEXTJOIN",
    "ISBLANK": "ISBLANK",
    "ISTLEER": "ISBLANK",
    "ISNUMBER": "ISNUMBER",
    "ISTZAHL": "ISNUMBER",
    "ISERROR": "ISERROR",
    "ISTFEHLER": "ISERROR",
    "IFS": "IFS",
    "WENNS": "IFS",
    "ROUNDUP": "ROUNDUP",
    "AUFRUNDEN": "ROUNDUP",
    "ROUNDDOWN": "ROUNDDOWN",
    "ABRUNDEN": "ROUNDDOWN",
    "INT": "INT",
    "GANZZAHL": "INT",
    "MOD": "MOD",
    "REST": "MOD",
    # Phase 34e — Conditional Aggregates (DE + EN)
    "COUNTIF": "COUNTIF",
    "ZÄHLENWENN": "COUNTIF",
    "ZAEHLENWENN": "COUNTIF",
    "SUMIF": "SUMIF",
    "SUMMEWENN": "SUMIF",
    "AVERAGEIF": "AVERAGEIF",
    "MITTELWERTWENN": "AVERAGEIF",
}

_DATE_FUNCS: frozenset[str] = frozenset(
    {
        "TODAY",
        "NOW",
        "YEAR",
        "MONTH",
        "DAY",
        "WEEKDAY",
        "WEEKNUM",
        "ISOWEEKNUM",
        "DATE",
        "DAYS",
    }
)
_COND_AGG_FUNCS: frozenset[str] = frozenset({"COUNTIF", "SUMIF", "AVERAGEIF"})

_CALC_ERROR_LIST: tuple[str, ...] = tuple(sorted(CALC_ERROR_CODES))
_SPACES_RE = re.compile(r" +")
_INT_SAFE_LIMIT: float = float(1 << 53)


@dataclass(frozen=True, slots=True)
class CellRef:
    col_idx: int
    row_idx: int  # 0-based visual row index (A1 -> row_idx=0, A2 -> row_idx=1)
    abs_col: bool
    abs_row: bool


@dataclass(frozen=True, slots=True)
class RangeRef:
    start_col: int
    end_col: int
    start_row: int | None  # None => entire column (e.g. B:B)
    end_row: int | None


def _error_detail_for_code(code: str) -> str:
    if code == ERR_DIV0:
        return t("engine.formulas.err_div_zero")
    if code == ERR_REF:
        return t("engine.formulas.err_invalid_ref")
    if code == ERR_NAME:
        return t("engine.formulas.err_unknown_name", name="?")
    if code == ERR_NUM:
        return t("engine.formulas.err_invalid_num")
    if code == ERR_VALUE:
        return t("engine.formulas.err_invalid_value")
    if code == ERR_NA:
        return t("engine.formulas.err_na")
    return t("engine.formulas.err_empty_expr")


def _check_error(val: Any) -> None:
    if is_calc_error_value(val):
        raise CalcError(str(val), _error_detail_for_code(str(val)))


def _parse_calc_float(val: Any) -> float | None:
    """Parse scalar or numeric string (including German comma & thousands) to finite float."""
    parsed = parse_number_scalar(val)
    if parsed is None:
        return None
    f = float(parsed)
    return f if math.isfinite(f) else None


def _to_number(val: Any) -> float:
    _check_error(val)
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
        parsed = _parse_calc_float(val)
        if parsed is not None:
            return parsed
    raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))


def _to_bool(val: Any) -> bool:
    _check_error(val)
    if val is None:
        return False
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        if not math.isfinite(float(val)):
            raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
        return val != 0
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return False
        up = s.upper()
        if up in ("TRUE", "WAHR"):
            return True
        if up in ("FALSE", "FALSCH"):
            return False
        parsed = _parse_calc_float(s)
        if parsed is not None:
            return parsed != 0.0
    raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))


def _to_text(val: Any) -> str:
    _check_error(val)
    if val is None:
        return ""
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, str):
        return val
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
        if val == 0.0:
            return "0"
        if val.is_integer() and abs(val) < _INT_SAFE_LIMIT:
            return str(int(val))
        return str(val)
    return str(val)


def _calc_round(val: float, digits: int) -> float:
    """LibreOffice Calc commercial rounding (half away from zero, supports negative digits)."""
    if not math.isfinite(val):
        raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
    if digits > 15:
        return 0.0 if val == 0.0 else val
    if digits < -308:
        return 0.0
    try:
        dec = (
            Decimal(f"{val:.15g}")
            if digits > 0 and abs(val) < float(1 << 53)
            else Decimal(str(val))
        )
        quant = Decimal(f"1E{-digits}")
        rounded = float(dec.quantize(quant, rounding=ROUND_HALF_UP))
    except (InvalidOperation, ValueError, OverflowError) as exc:
        raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num")) from exc
    if not math.isfinite(rounded):
        raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
    return 0.0 if rounded == 0.0 else rounded


def _calc_round_directed(val: float, digits: int, mode: Literal["up", "down"]) -> float:
    """LibreOffice Calc `ROUNDUP` (away from zero) / `ROUNDDOWN` (toward zero)."""
    if not math.isfinite(val):
        raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
    if val == 0.0:
        return 0.0
    if digits > 15:
        return val
    if digits < -308:
        return 0.0
    try:
        dec = Decimal(str(val))
        quant = Decimal(f"1E{-digits}")
        rounded = float(dec.quantize(quant, rounding=ROUND_UP if mode == "up" else ROUND_DOWN))
    except (InvalidOperation, ValueError, OverflowError) as exc:
        raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num")) from exc
    if not math.isfinite(rounded):
        raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
    return 0.0 if rounded == 0.0 else rounded


def _calc_trim(text: str) -> str:
    """LibreOffice Calc TRIM / GLÄTTEN: strip outer spaces & collapse internal space runs."""
    return _SPACES_RE.sub(" ", text.strip(" "))


def _normalize_scalar(val: Any) -> Any:
    if isinstance(val, bool):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            return ERR_NUM
        if val == 0.0:
            return 0
        if val.is_integer() and abs(val) < _INT_SAFE_LIMIT:
            return int(val)
    return val


def _compare_calc_values(op: str, left_val: Any, right_val: Any) -> bool:
    """LibreOffice Calc comparison semantics shared with `FormulaCompiler`."""
    _check_error(left_val)
    _check_error(right_val)

    if isinstance(left_val, bool) and isinstance(right_val, bool):
        a: Any = left_val
        b: Any = right_val
    else:
        l_blank = left_val is None or (isinstance(left_val, str) and left_val == "")
        r_blank = right_val is None or (isinstance(right_val, str) and right_val == "")
        ln = None if (l_blank or isinstance(left_val, bool)) else _parse_calc_float(left_val)
        rn = None if (r_blank or isinstance(right_val, bool)) else _parse_calc_float(right_val)
        if l_blank and rn is not None:
            ln = 0.0
        elif r_blank and ln is not None:
            rn = 0.0

        if ln is not None and rn is not None:
            a, b = ln, rn
        else:
            a, b = _to_text(left_val), _to_text(right_val)

    if op == "=":
        return bool(a == b)
    if op == "<>":
        return bool(a != b)
    if op == "<":
        return bool(a < b)
    if op == "<=":
        return bool(a <= b)
    if op == ">":
        return bool(a > b)
    if op == ">=":
        return bool(a >= b)
    raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))


def validate_calc_formula_syntax(formula: str) -> str | None:
    """Validate Calc formula syntax and return a localized error message or `None` if valid."""
    try:
        parse_calc_formula(formula)
    except CalcError as exc:
        return exc.detail
    return None


def collect_referenced_col_ids(
    formula: str,
    snapshot: TableSnapshot,
    col_shift: int = 0,
) -> set[str]:
    """Return the set of `col_id`s referenced by a Calc formula (for self-reference checks)."""
    try:
        tree = parse_calc_formula(formula)
    except CalcError:
        return set()

    n_cols = len(snapshot.columns)
    refs: set[str] = set()

    def _walk(node: CalcNode) -> None:
        if isinstance(node, CellRefNode):
            c_idx = node.col_idx + (0 if node.abs_col else col_shift)
            if 0 <= c_idx < n_cols:
                refs.add(snapshot.columns[c_idx].col_id)
        elif isinstance(node, RangeRefNode):
            c1 = node.start_col + (0 if node.abs_c1 else col_shift)
            c2 = node.end_col + (0 if node.abs_c2 else col_shift)
            lo, hi = min(c1, c2), max(c1, c2)
            for ci in range(max(0, lo), min(n_cols, hi + 1)):
                refs.add(snapshot.columns[ci].col_id)
        elif isinstance(node, UnaryOpNode):
            _walk(node.operand)
        elif isinstance(node, BinOpNode):
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, FuncCallNode):
            for arg in node.args:
                _walk(arg)

    _walk(tree)
    return refs


# ---------------------------------------------------------------------------
# Single-Cell & Range Calc Formula Evaluator
# ---------------------------------------------------------------------------


def _validate_range_ref(
    ref: RangeRef, snapshot: TableSnapshot
) -> tuple[tuple[ColumnRef, ...], int, int]:
    """Validate range bounds (raising `#REF!` on invalid columns or negative rows)."""
    n_cols = len(snapshot.columns)
    if ref.start_col < 0 or ref.end_col < 0 or ref.start_col >= n_cols or ref.end_col >= n_cols:
        raise CalcError(ERR_REF, t("engine.formulas.err_invalid_ref"))
    if ref.start_row is not None and ref.start_row < 0:
        raise CalcError(ERR_REF, t("engine.formulas.err_invalid_ref"))
    if ref.end_row is not None and ref.end_row < 0:
        raise CalcError(ERR_REF, t("engine.formulas.err_invalid_ref"))

    cols = snapshot.columns[ref.start_col : ref.end_col + 1]
    if snapshot.visible_rows <= 0:
        return cols, 0, 0
    r_start = 0 if ref.start_row is None else ref.start_row
    r_end = (
        snapshot.visible_rows
        if ref.end_row is None
        else min(snapshot.visible_rows, ref.end_row + 1)
    )
    if r_start >= r_end:
        return cols, 0, 0
    return cols, r_start, r_end


MAX_CALC_CONCAT_CHARS: int = 10_000_000


def _iter_range_values(
    ref: RangeRef,
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    temp_store: TempStore,
) -> Iterator[Any]:
    """Stream values for a range reference in row-major order in bounded 65k-row batches."""
    cols, r_start, r_end = _validate_range_ref(ref, snapshot)
    if r_start >= r_end or not cols:
        return

    row_ids_path = (
        snapshot.view_row_ids_path
        if snapshot.view_row_ids_path is not None
        else snapshot.base_row_ids_path
    )
    pos = r_start
    while pos < r_end:
        take = min(BATCH_SIZE, r_end - pos)
        if row_ids_path is not None:
            pids: Sequence[int] = read_row_ids_slice(row_ids_path, pos, take, temp_store)
        else:
            pids = range(pos, pos + take)
        col_data = read_columns_for_physical_ids(cols, pids, temp_store, overlay=overlay)
        if len(cols) == 1:
            yield from col_data[cols[0].col_id]
        else:
            col_lists = [col_data[c.col_id] for c in cols]
            for r_i in range(len(pids)):
                for cl in col_lists:
                    yield cl[r_i]
        pos += take


def _stream_range_values(
    ref: RangeRef,
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    temp_store: TempStore,
) -> list[Any]:
    """Read values for a range reference in row-major order (left-to-right, top-to-bottom)."""
    return list(_iter_range_values(ref, snapshot, overlay, temp_store))


def _aggregate_range(
    func_name: str,
    ref: RangeRef,
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    temp_store: TempStore,
) -> float | int:
    """Stream-aggregate `SUM`/`AVG`/`MIN`/`MAX`/`COUNT`/`COUNTA` over arbitrarily large ranges."""
    cols, r_start, r_end = _validate_range_ref(ref, snapshot)
    if r_start >= r_end or not cols:
        if func_name == "AVG":
            raise CalcError(ERR_DIV0, t("engine.formulas.err_div_zero"))
        return 0

    row_ids_path = (
        snapshot.view_row_ids_path
        if snapshot.view_row_ids_path is not None
        else snapshot.base_row_ids_path
    )
    total_sum = 0.0
    num_count = 0
    non_empty_count = 0
    min_v: float | None = None
    max_v: float | None = None

    pos = r_start
    while pos < r_end:
        take = min(BATCH_SIZE, r_end - pos)
        if row_ids_path is not None:
            pids: Sequence[int] = read_row_ids_slice(row_ids_path, pos, take, temp_store)
        else:
            pids = range(pos, pos + take)
        col_data = read_columns_for_physical_ids(cols, pids, temp_store, overlay=overlay)
        for col in cols:
            for val in col_data[col.col_id]:
                if func_name == "COUNTA":
                    if val is not None and not (isinstance(val, str) and val == ""):
                        non_empty_count += 1
                    continue
                if is_calc_error_value(val):
                    if func_name == "COUNT":
                        continue
                    raise CalcError(str(val), _error_detail_for_code(str(val)))
                num = _parse_calc_float(val)
                if num is None:
                    continue
                num_count += 1
                total_sum += num
                if min_v is None or num < min_v:
                    min_v = num
                if max_v is None or num > max_v:
                    max_v = num
        pos += take

    if func_name == "COUNTA":
        return non_empty_count
    if func_name == "COUNT":
        return num_count
    if func_name == "SUM":
        return _normalize_scalar(total_sum)
    if num_count == 0:
        if func_name == "AVG":
            raise CalcError(ERR_DIV0, t("engine.formulas.err_div_zero"))
        return 0
    if func_name == "AVG":
        return _normalize_scalar(total_sum / num_count)
    if func_name == "MIN":
        return _normalize_scalar(min_v)
    if func_name == "MAX":
        return _normalize_scalar(max_v)
    return 0


def _read_single_cell(
    col_idx: int,
    visual_row: int,
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    temp_store: TempStore,
) -> Any:
    if col_idx < 0 or col_idx >= len(snapshot.columns) or visual_row < 0:
        raise CalcError(ERR_REF, t("engine.formulas.err_invalid_ref"))
    if visual_row >= snapshot.visible_rows:
        return None
    col = snapshot.columns[col_idx]
    row_ids_path = (
        snapshot.view_row_ids_path
        if snapshot.view_row_ids_path is not None
        else snapshot.base_row_ids_path
    )
    if row_ids_path is not None:
        pids: Sequence[int] = read_row_ids_slice(row_ids_path, visual_row, 1, temp_store)
    else:
        pids = [visual_row]
    data = read_columns_for_physical_ids((col,), pids, temp_store, overlay=overlay)
    vals = data.get(col.col_id)
    return vals[0] if vals else None


def diagnose_calc_formula(
    formula: str,
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    temp_store: TempStore,
    row_shift: int = 0,
    col_shift: int = 0,
) -> tuple[Any, str | None]:
    """Evaluate a Calc formula and return `(result_value, localized_error_detail_or_None)`."""
    try:
        tree = parse_calc_formula(formula)
    except CalcError as exc:
        return exc.code, exc.detail

    def _resolve_range_node(node: RangeRefNode) -> RangeRef:
        sc1 = node.start_col + (0 if node.abs_c1 else col_shift)
        sc2 = node.end_col + (0 if node.abs_c2 else col_shift)
        sr1 = (
            node.start_row + (0 if node.abs_r1 else row_shift)
            if node.start_row is not None
            else None
        )
        sr2 = (
            node.end_row + (0 if node.abs_r2 else row_shift)
            if node.end_row is not None
            else None
        )
        if sc1 < 0 or sc2 < 0 or (sr1 is not None and sr1 < 0) or (sr2 is not None and sr2 < 0):
            raise CalcError(ERR_REF, t("engine.formulas.err_invalid_ref"))
        if sr1 is not None and sr2 is not None:
            sr1, sr2 = min(sr1, sr2), max(sr1, sr2)
        return RangeRef(
            start_col=min(sc1, sc2),
            end_col=max(sc1, sc2),
            start_row=sr1,
            end_row=sr2,
        )

    def _eval(node: CalcNode) -> Any:
        if isinstance(node, NumberNode):
            return node.value
        if isinstance(node, StringNode):
            return node.value
        if isinstance(node, BoolNode):
            return node.value
        if isinstance(node, ErrorNode):
            raise CalcError(node.code, _error_detail_for_code(node.code))
        if isinstance(node, OmittedArgNode):
            return None
        if isinstance(node, UnknownNameNode):
            raise CalcError(ERR_NAME, t("engine.formulas.err_unknown_name", name=node.name))
        if isinstance(node, CellRefNode):
            c_idx = node.col_idx + (0 if node.abs_col else col_shift)
            r_idx = node.row_idx + (0 if node.abs_row else row_shift)
            val = _read_single_cell(c_idx, r_idx, snapshot, overlay, temp_store)
            return val
        if isinstance(node, RangeRefNode):
            return _resolve_range_node(node)
        if isinstance(node, UnaryOpNode):
            operand = _eval(node.operand)
            num = _to_number(operand)
            if node.op == "+":
                return num
            if node.op == "-":
                return -num
            if node.op == "%":
                return num / 100.0
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
        if isinstance(node, BinOpNode):
            left = _eval(node.left)
            right = _eval(node.right)
            if node.op == "&":
                return _to_text(left) + _to_text(right)
            if node.op in ("=", "<>", "<", "<=", ">", ">="):
                return _compare_calc_values(node.op, left, right)
            lnum = _to_number(left)
            rnum = _to_number(right)
            if node.op == "+":
                res = lnum + rnum
            elif node.op == "-":
                res = lnum - rnum
            elif node.op == "*":
                res = lnum * rnum
            elif node.op == "/":
                if rnum == 0.0:
                    raise CalcError(ERR_DIV0, t("engine.formulas.err_div_zero"))
                res = lnum / rnum
            elif node.op == "^":
                if lnum < 0.0 and not rnum.is_integer():
                    raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
                if lnum == 0.0 and rnum < 0.0:
                    raise CalcError(ERR_DIV0, t("engine.formulas.err_div_zero"))
                try:
                    res = lnum**rnum
                except OverflowError as exc:
                    raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num")) from exc
            else:
                raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
            if isinstance(res, complex) or not math.isfinite(float(res)):
                raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
            return float(res)
        if isinstance(node, FuncCallNode):
            canon = _FUNC_ALIASES.get(node.name.upper())
            if canon is None:
                raise CalcError(
                    ERR_NAME,
                    t("engine.formulas.err_unknown_func", name=node.name),
                )

            # Short-circuit IF / WENN (1 to 3 args)
            if canon == "IF":
                if not (1 <= len(node.args) <= 3):
                    raise CalcError(
                        ERR_VALUE,
                        t("engine.formulas.err_invalid_args", name=node.name),
                    )
                cond = _to_bool(_eval(node.args[0]))
                if cond:
                    if len(node.args) < 2:
                        return True
                    if isinstance(node.args[1], OmittedArgNode):
                        return 0
                    val = _eval(node.args[1])
                    _check_error(val)
                    return val
                if len(node.args) < 3:
                    return False
                if isinstance(node.args[2], OmittedArgNode):
                    return 0
                val = _eval(node.args[2])
                _check_error(val)
                return val

            # Short-circuit IFERROR / WENNFEHLER (exactly 2 args)
            if canon == "IFERROR":
                if len(node.args) != 2:
                    raise CalcError(
                        ERR_VALUE,
                        t("engine.formulas.err_invalid_args", name=node.name),
                    )
                try:
                    primary = _eval(node.args[0])
                    if isinstance(primary, RangeRef):
                        raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
                    _check_error(primary)
                    return primary
                except CalcError:
                    if isinstance(node.args[1], OmittedArgNode):
                        return 0
                    fallback = _eval(node.args[1])
                    _check_error(fallback)
                    return fallback

            # Short-circuit ISERROR / ISTFEHLER (1 arg; catches CalcError -> True)
            if canon == "ISERROR":
                if len(node.args) != 1:
                    raise CalcError(
                        ERR_VALUE,
                        t("engine.formulas.err_invalid_args", name=node.name),
                    )
                try:
                    val = _eval(node.args[0])
                    if isinstance(val, RangeRef):
                        return True
                    return is_calc_error_value(val)
                except CalcError:
                    return True

            # Short-circuit ISBLANK / ISTLEER (1 arg; errors return False)
            if canon == "ISBLANK":
                if len(node.args) != 1:
                    raise CalcError(
                        ERR_VALUE,
                        t("engine.formulas.err_invalid_args", name=node.name),
                    )
                try:
                    val = _eval(node.args[0])
                except CalcError:
                    return False
                if isinstance(val, RangeRef) or is_calc_error_value(val):
                    return False
                return val is None or (isinstance(val, str) and val == "")

            # Short-circuit ISNUMBER / ISTZAHL (1 arg; errors/bools/empty return False)
            if canon == "ISNUMBER":
                if len(node.args) != 1:
                    raise CalcError(
                        ERR_VALUE,
                        t("engine.formulas.err_invalid_args", name=node.name),
                    )
                try:
                    val = _eval(node.args[0])
                except CalcError:
                    return False
                if isinstance(val, (RangeRef, bool)) or is_calc_error_value(val):
                    return False
                return _parse_calc_float(val) is not None

            # Short-circuit IFS / WENNS (even number of args >= 2; #N/A if none match)
            if canon == "IFS":
                if len(node.args) < 2 or (len(node.args) % 2) != 0:
                    raise CalcError(
                        ERR_VALUE,
                        t("engine.formulas.err_invalid_args", name=node.name),
                    )
                for idx_p in range(0, len(node.args), 2):
                    cond_v = _to_bool(_eval(node.args[idx_p]))
                    if cond_v:
                        res_arg = node.args[idx_p + 1]
                        if isinstance(res_arg, OmittedArgNode):
                            return 0
                        val = _eval(res_arg)
                        _check_error(val)
                        return val
                raise CalcError(ERR_NA, t("engine.formulas.err_na"))

            raw_args: list[Any] = []
            is_literal_arg: list[bool] = []
            for arg in node.args:
                if isinstance(arg, OmittedArgNode):
                    raw_args.append(None)
                    is_literal_arg.append(False)
                else:
                    raw_args.append(_eval(arg))
                    is_literal_arg.append(isinstance(arg, (StringNode, NumberNode, BoolNode)))
            return _eval_calc_func(
                canon,
                node.name,
                raw_args,
                is_literal_arg,
                snapshot,
                overlay,
                temp_store,
            )

        raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))

    try:
        result = _eval(tree)
        if isinstance(result, RangeRef):
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
        if is_calc_error_value(result):
            return str(result), _error_detail_for_code(str(result))
        norm = _normalize_scalar(result)
        if is_calc_error_value(norm):
            return str(norm), _error_detail_for_code(str(norm))
        return norm, None
    except CalcError as exc:
        return exc.code, exc.detail
    except ZeroDivisionError:
        return ERR_DIV0, t("engine.formulas.err_div_zero")
    except Exception:  # noqa: BLE001
        return ERR_VALUE, t("engine.formulas.err_invalid_value")


def evaluate_calc_formula(
    formula: str,
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    temp_store: TempStore,
    row_shift: int = 0,
    col_shift: int = 0,
) -> Any:
    """Evaluate a Calc formula (`=...`) against `snapshot` + `overlay`."""
    val, _err_detail = diagnose_calc_formula(
        formula=formula,
        snapshot=snapshot,
        overlay=overlay,
        temp_store=temp_store,
        row_shift=row_shift,
        col_shift=col_shift,
    )
    return val


def _eval_calc_func(
    canon: str,
    orig_name: str,
    args: list[Any],
    is_literal_arg: list[bool],
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    temp_store: TempStore,
) -> Any:
    if canon in ("SUM", "AVG", "MIN", "MAX", "COUNT", "COUNTA"):
        if not args:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        if len(args) == 1 and isinstance(args[0], RangeRef):
            return _aggregate_range(canon, args[0], snapshot, overlay, temp_store)
        if canon == "COUNTA":
            total_ne = 0
            for arg in args:
                if isinstance(arg, RangeRef):
                    total_ne += int(_aggregate_range("COUNTA", arg, snapshot, overlay, temp_store))
                elif arg is not None and not (isinstance(arg, str) and arg == ""):
                    total_ne += 1
            return total_ne

        total_sum = 0.0
        num_count = 0
        min_v: float | None = None
        max_v: float | None = None

        def _acc_num(val_f: float) -> None:
            nonlocal total_sum, num_count, min_v, max_v
            total_sum += val_f
            num_count += 1
            if min_v is None or val_f < min_v:
                min_v = val_f
            if max_v is None or val_f > max_v:
                max_v = val_f

        for arg, is_lit in zip(args, is_literal_arg, strict=True):
            if isinstance(arg, RangeRef):
                for v in _iter_range_values(arg, snapshot, overlay, temp_store):
                    if is_calc_error_value(v):
                        if canon == "COUNT":
                            continue
                        raise CalcError(str(v), _error_detail_for_code(str(v)))
                    parsed = _parse_calc_float(v)
                    if parsed is not None:
                        _acc_num(parsed)
            else:
                if is_calc_error_value(arg):
                    if canon == "COUNT":
                        continue
                    raise CalcError(str(arg), _error_detail_for_code(str(arg)))
                if isinstance(arg, bool):
                    if is_lit:
                        _acc_num(1.0 if arg else 0.0)
                    continue
                parsed = _parse_calc_float(arg)
                if parsed is not None:
                    _acc_num(parsed)
                elif is_lit and isinstance(arg, str) and canon != "COUNT":
                    raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
        if canon == "COUNT":
            return num_count
        if canon == "SUM":
            return total_sum
        if num_count == 0:
            if canon == "AVG":
                raise CalcError(ERR_DIV0, t("engine.formulas.err_div_zero"))
            return 0
        if canon == "AVG":
            return total_sum / num_count
        if canon == "MIN":
            return min_v if min_v is not None else 0
        if canon == "MAX":
            return max_v if max_v is not None else 0

    if canon == "ROUND":
        if not (1 <= len(args) <= 2):
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        val = _to_number(args[0])
        digits = int(math.trunc(_to_number(args[1]))) if len(args) > 1 else 0
        return _calc_round(val, digits)

    if canon == "ABS":
        if len(args) != 1:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        return abs(_to_number(args[0]))

    if canon == "LEFT":
        if not (1 <= len(args) <= 2):
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        s = _to_text(args[0])
        n = int(math.trunc(_to_number(args[1]))) if len(args) > 1 else 1
        if n < 0:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
        return s[:n]

    if canon == "RIGHT":
        if not (1 <= len(args) <= 2):
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        s = _to_text(args[0])
        n = int(math.trunc(_to_number(args[1]))) if len(args) > 1 else 1
        if n < 0:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
        return s[-n:] if n > 0 else ""

    if canon == "MID":
        if len(args) != 3:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        s = _to_text(args[0])
        start_1 = int(math.trunc(_to_number(args[1])))
        length = int(math.trunc(_to_number(args[2])))
        if start_1 < 1 or length < 0:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
        start = start_1 - 1
        return s[start : start + length]

    if canon == "LEN":
        if len(args) != 1:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        return len(_to_text(args[0]))

    if canon == "TRIM":
        if len(args) != 1:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        return _calc_trim(_to_text(args[0]))

    if canon == "UPPER":
        if len(args) != 1:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        return _to_text(args[0]).upper()

    if canon == "LOWER":
        if len(args) != 1:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        return _to_text(args[0]).lower()

    if canon == "CONCAT":
        if not args:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        parts: list[str] = []
        total_chars = 0
        for a in args:
            if isinstance(a, RangeRef):
                for v in _iter_range_values(a, snapshot, overlay, temp_store):
                    txt = _to_text(v)
                    total_chars += len(txt)
                    if total_chars > MAX_CALC_CONCAT_CHARS:
                        raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
                    parts.append(txt)
            else:
                txt = _to_text(a)
                total_chars += len(txt)
                if total_chars > MAX_CALC_CONCAT_CHARS:
                    raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
                parts.append(txt)
        return "".join(parts)

    if canon == "REPLACE":
        # Calc REPLACE / ERSETZEN(text; start_pos; num_chars; new_text) — strictly 4 args, 1-indexed
        if len(args) != 4:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        s = _to_text(args[0])
        pos_1 = int(math.trunc(_to_number(args[1])))
        length = int(math.trunc(_to_number(args[2])))
        new_t = _to_text(args[3])
        if pos_1 < 1 or length < 0:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
        pos = pos_1 - 1
        return s[:pos] + new_t + s[pos + length :]

    if canon == "SUBSTITUTE":
        # Calc SUBSTITUTE / WECHSELN(text; old_text; new_text; [instance_num]) — 3 or 4 args
        if not (3 <= len(args) <= 4):
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        s = _to_text(args[0])
        old_t = _to_text(args[1])
        new_t = _to_text(args[2])
        if len(args) == 3:
            if old_t == "":
                return s
            return s.replace(old_t, new_t)
        instance = int(math.trunc(_to_number(args[3])))
        if instance < 1:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
        if old_t == "":
            return s
        search_from = 0
        found_at = -1
        for _ in range(instance):
            idx = s.find(old_t, search_from)
            if idx == -1:
                return s
            found_at = idx
            search_from = idx + len(old_t)
        return s[:found_at] + new_t + s[found_at + len(old_t) :]

    if canon in ("AND", "OR"):
        if not args:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        saw_bool = False
        result_b = True if canon == "AND" else False
        for a in args:
            if isinstance(a, RangeRef):
                for v in _iter_range_values(a, snapshot, overlay, temp_store):
                    _check_error(v)
                    if v is None or (isinstance(v, str) and not v.strip()):
                        continue
                    if isinstance(v, bool):
                        bv = v
                    else:
                        parsed = _parse_calc_float(v)
                        if parsed is None:
                            continue
                        bv = parsed != 0.0
                    saw_bool = True
                    if canon == "AND" and not bv:
                        result_b = False
                    elif canon == "OR" and bv:
                        result_b = True
            else:
                bv = _to_bool(a)
                saw_bool = True
                if canon == "AND" and not bv:
                    result_b = False
                elif canon == "OR" and bv:
                    result_b = True
        if not saw_bool:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
        return result_b

    if canon == "NOT":
        if len(args) != 1:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        return not _to_bool(args[0])

    if canon in _DATE_FUNCS:
        return eval_date_func_scalar(canon, orig_name, args)

    if canon == "FIND":
        if not (2 <= len(args) <= 3):
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        needle = _to_text(args[0])
        haystack = _to_text(args[1])
        start_1 = (
            int(math.trunc(_to_number(args[2])))
            if len(args) == 3 and args[2] is not None
            else 1
        )
        if start_1 < 1 or start_1 > len(haystack) + 1:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
        if needle == "":
            return start_1
        idx = haystack.find(needle, start_1 - 1)
        if idx == -1:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
        return idx + 1

    if canon == "SEARCH":
        if not (2 <= len(args) <= 3):
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        needle = _to_text(args[0])
        haystack = _to_text(args[1])
        start_1 = (
            int(math.trunc(_to_number(args[2])))
            if len(args) == 3 and args[2] is not None
            else 1
        )
        if start_1 < 1 or start_1 > len(haystack) + 1:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
        sub = haystack[start_1 - 1 :]
        if has_unescaped_wildcards(needle):
            pos_w = search_calc_wildcard(needle, sub)
            if pos_w == -1:
                raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
            return start_1 + pos_w
        lit = unescape_calc_wildcards(needle)
        if lit == "":
            return start_1
        idx = sub.lower().find(lit.lower())
        if idx == -1:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
        return start_1 + idx

    if canon == "TEXTJOIN":
        if len(args) < 3:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        delim = _to_text(args[0])
        ignore_empty = _to_bool(args[1])
        joined: list[str] = []
        total_chars = 0
        for a in args[2:]:
            if isinstance(a, RangeRef):
                for v in _iter_range_values(a, snapshot, overlay, temp_store):
                    txt = _to_text(v)
                    if ignore_empty and txt == "":
                        continue
                    total_chars += len(txt) + (len(delim) if joined else 0)
                    if total_chars > MAX_CALC_CONCAT_CHARS:
                        raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
                    joined.append(txt)
            else:
                txt = _to_text(a)
                if ignore_empty and txt == "":
                    continue
                total_chars += len(txt) + (len(delim) if joined else 0)
                if total_chars > MAX_CALC_CONCAT_CHARS:
                    raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
                joined.append(txt)
        return delim.join(joined)

    if canon == "ROUNDUP":
        if not (1 <= len(args) <= 2):
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        val = _to_number(args[0])
        digits = (
            int(math.trunc(_to_number(args[1])))
            if len(args) > 1 and args[1] is not None
            else 0
        )
        return _calc_round_directed(val, digits, "up")

    if canon == "ROUNDDOWN":
        if not (1 <= len(args) <= 2):
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        val = _to_number(args[0])
        digits = (
            int(math.trunc(_to_number(args[1])))
            if len(args) > 1 and args[1] is not None
            else 0
        )
        return _calc_round_directed(val, digits, "down")

    if canon == "INT":
        if len(args) != 1:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        return int(math.floor(_to_number(args[0])))

    if canon == "MOD":
        if len(args) != 2:
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        num = _to_number(args[0])
        div = _to_number(args[1])
        if div == 0.0:
            raise CalcError(ERR_DIV0, t("engine.formulas.err_div_zero"))
        res = num - div * math.floor(num / div)
        if not math.isfinite(res):
            raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
        return 0.0 if res == 0.0 else res

    if canon in _COND_AGG_FUNCS:
        if canon == "COUNTIF":
            if len(args) != 2:
                raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        else:
            if not (2 <= len(args) <= 3):
                raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_args", name=orig_name))
        if not isinstance(args[0], RangeRef):
            raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
        crit_cols, c_start, c_end = _validate_range_ref(args[0], snapshot)
        sum_cols: tuple[ColumnRef, ...] | None = None
        s_start = c_start
        if len(args) == 3 and args[2] is not None:
            if not isinstance(args[2], RangeRef):
                raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
            sum_cols, s_start, _s_end = _validate_range_ref(args[2], snapshot)
        cond_kind: CondAggKind = (
            "COUNTIF" if canon == "COUNTIF" else ("SUMIF" if canon == "SUMIF" else "AVERAGEIF")
        )
        return eval_conditional_agg_streaming(
            func_name=cond_kind,
            crit_cols=crit_cols,
            crit_start=c_start,
            crit_end=c_end,
            crit_val=args[1],
            sum_cols=sum_cols,
            sum_start=s_start,
            snapshot=snapshot,
            overlay=overlay,
            temp_store=temp_store,
        )

    raise CalcError(ERR_NAME, t("engine.formulas.err_unknown_func", name=orig_name))


# ---------------------------------------------------------------------------
# FormulaCompiler: Vectorized Polars pl.Expr Compiler for 10M-Row Auto-Fill
# ---------------------------------------------------------------------------

_NodeKind = Literal["num", "str", "bool", "any"]


@dataclass(frozen=True, slots=True)
class _CompiledNode:
    val: pl.Expr
    err: pl.Expr | None
    kind: _NodeKind


@dataclass(frozen=True, slots=True)
class CompiledFormula:
    """Result of compiling a relative Calc formula into a vectorized Polars expression."""

    expr: pl.Expr
    referenced_col_ids: tuple[str, ...]
    err_expr: pl.Expr | None = None
    normalize_int: bool = False


def _err_node(code: str, kind: _NodeKind = "num") -> _CompiledNode:
    dtype: pl.DataType = (
        pl.String() if kind == "str" else (pl.Boolean() if kind == "bool" else pl.Float64())
    )
    return _CompiledNode(val=pl.lit(None, dtype=dtype), err=pl.lit(code), kind=kind)


def _overflow_err(res: pl.Expr) -> pl.Expr:
    return pl.when(res.is_not_null() & (~res.is_finite())).then(pl.lit(ERR_NUM)).otherwise(None)


def _coalesce_errs(*errs: pl.Expr | None) -> pl.Expr | None:
    non_none = [e for e in errs if e is not None]
    if not non_none:
        return None
    if len(non_none) == 1:
        return non_none[0]
    return pl.coalesce(non_none)


def _const_int_arg(node: CalcNode) -> int | None:
    """Extract a constant integer literal (including unary +/-) for compile-time Polars args."""
    if isinstance(node, NumberNode):
        return int(math.trunc(float(node.value)))
    if isinstance(node, UnaryOpNode) and isinstance(node.operand, NumberNode):
        v = float(node.operand.value)
        if node.op == "-":
            return int(math.trunc(-v))
        if node.op == "+":
            return int(math.trunc(v))
    return None


class FormulaCompiler:
    """Compiles row-wise Calc formulas into native vectorized Polars `pl.Expr`."""

    def __init__(
        self,
        snapshot: TableSnapshot,
        overlay: EditOverlay,
        temp_store: TempStore,
    ) -> None:
        self._snapshot = snapshot
        self._overlay = overlay
        self._temp_store = temp_store

    def try_compile(
        self,
        formula: str,
        source_row: int | None = None,
    ) -> CompiledFormula | None:
        """Compile `formula` into a Polars `pl.Expr`, or return `None` if not vectorizable.

        If `source_row` is provided (e.g. from `auto_fill`), relative cell references must
        match `source_row` (same-row relative formula); if `source_row is None` (column
        expression mode), any relative cell reference maps to its column in the current row.
        """
        try:
            tree = parse_calc_formula(formula)
        except CalcError:
            return None

        referenced: list[str] = []
        seen_cols: set[str] = set()
        col_dtypes = {c.col_id: c.dtype for c in self._snapshot.columns}

        def _col_node(c_idx: int) -> _CompiledNode | None:
            if c_idx < 0 or c_idx >= len(self._snapshot.columns):
                return None
            col = self._snapshot.columns[c_idx]
            cid = col.col_id
            if cid not in seen_cols:
                seen_cols.add(cid)
                referenced.append(cid)
            dtype = col_dtypes[cid]
            col_ov = self._overlay.get(cid)
            if dtype.is_numeric():
                # Numeric Arrow columns may still contain string overlay edits (widened to String
                # in `_make_polars_series`), so keep `kind="any"` only if overlay has non-numeric
                # edits in this column; otherwise fast `kind="num"` with zero overhead!
                has_non_num_edit = col_ov is not None and any(
                    isinstance(v, (str, bool)) for v in col_ov.values()
                )
                if not has_non_num_edit:
                    return _CompiledNode(val=pl.col(cid), err=None, kind="num")
            if dtype == pl.Boolean:
                has_non_bool_edit = col_ov is not None and any(
                    not isinstance(v, bool) and v is not None for v in col_ov.values()
                )
                if not has_non_bool_edit:
                    return _CompiledNode(val=pl.col(cid), err=None, kind="bool")
            s = pl.col(cid).cast(pl.String, strict=False)
            cell_err = pl.when(s.is_in(_CALC_ERROR_LIST)).then(s).otherwise(None)
            return _CompiledNode(val=pl.col(cid), err=cell_err, kind="any")

        def _is_empty_expr(cn: _CompiledNode) -> pl.Expr:
            if cn.kind in ("num", "bool"):
                return cn.val.is_null()
            s = cn.val.cast(pl.String, strict=False)
            return cn.val.is_null() | (s == "")

        def _try_num_expr(cn: _CompiledNode) -> pl.Expr:
            if cn.kind == "num":
                return cn.val.cast(pl.Float64, strict=False)
            if cn.kind == "bool":
                return pl.lit(None, dtype=pl.Float64)
            return build_parse_float_expr(cn.val)

        def _arith_num(cn: _CompiledNode) -> tuple[pl.Expr, pl.Expr | None]:
            if cn.kind == "num":
                return cn.val.cast(pl.Float64, strict=False).fill_null(0.0), cn.err
            if cn.kind == "bool":
                return cn.val.cast(pl.Float64, strict=False).fill_null(0.0), cn.err
            s = cn.val.cast(pl.String, strict=False)
            is_blank = cn.val.is_null() | (s.str.strip_chars().str.len_chars() == 0)
            parsed = build_parse_float_expr(cn.val)
            num = pl.when(is_blank).then(0.0).otherwise(parsed)
            bad = pl.when((~is_blank) & parsed.is_null()).then(pl.lit(ERR_VALUE)).otherwise(None)
            return num, _coalesce_errs(cn.err, bad)

        def _bool_expr(cn: _CompiledNode) -> tuple[pl.Expr, pl.Expr | None]:
            if cn.kind == "bool":
                return cn.val.cast(pl.Boolean, strict=False).fill_null(False), cn.err
            if cn.kind == "num":
                f = cn.val.cast(pl.Float64, strict=False).fill_null(0.0)
                return f != 0.0, cn.err
            s = cn.val.cast(pl.String, strict=False).str.strip_chars()
            is_blank = cn.val.is_null() | (s.str.len_chars() == 0)
            up = s.str.to_uppercase()
            is_true = up.is_in(["TRUE", "WAHR"])
            is_false = up.is_in(["FALSE", "FALSCH"])
            parsed = build_parse_float_expr(cn.val)
            bval = (
                pl.when(is_blank | is_false)
                .then(False)
                .when(is_true)
                .then(True)
                .when(parsed.is_not_null())
                .then(parsed != 0.0)
                .otherwise(False)
            )
            bad = (
                pl.when((~is_blank) & (~is_true) & (~is_false) & parsed.is_null())
                .then(pl.lit(ERR_VALUE))
                .otherwise(None)
            )
            return bval, _coalesce_errs(cn.err, bad)

        def _str_expr(cn: _CompiledNode) -> pl.Expr:
            if cn.kind == "str":
                return cn.val.cast(pl.String, strict=False).fill_null("")
            if cn.kind == "bool":
                b = cn.val.cast(pl.Boolean, strict=False)
                return (
                    pl.when(b.is_null())
                    .then(pl.lit(""))
                    .when(b)
                    .then(pl.lit("TRUE"))
                    .otherwise(pl.lit("FALSE"))
                )
            if cn.kind == "num":
                f = cn.val.cast(pl.Float64, strict=False)
                is_int = (
                    f.is_not_null()
                    & f.is_finite()
                    & (f == f.floor())
                    & (f.abs() < _INT_SAFE_LIMIT)
                )
                return (
                    pl.when(f.is_null())
                    .then(pl.lit(""))
                    .when(f == 0.0)
                    .then(pl.lit("0"))
                    .when(is_int)
                    .then(f.cast(pl.Int64, strict=False).cast(pl.String))
                    .otherwise(f.cast(pl.String, strict=False))
                )
            return cn.val.cast(pl.String, strict=False).fill_null("")

        def _apply_cmp(op: str, a: pl.Expr, b: pl.Expr) -> pl.Expr:
            if op == "=":
                return a == b
            if op == "<>":
                return a != b
            if op == "<":
                return a < b
            if op == "<=":
                return a <= b
            if op == ">":
                return a > b
            return a >= b

        def _expand_same_row_range(rnode: RangeRefNode) -> list[_CompiledNode] | None:
            if rnode.start_row is None or rnode.end_row is None:
                return None
            if rnode.abs_r1 or rnode.abs_r2:
                return None
            if rnode.start_row != rnode.end_row:
                return None
            if source_row is not None and rnode.start_row != source_row:
                return None
            lo = min(rnode.start_col, rnode.end_col)
            hi = max(rnode.start_col, rnode.end_col)
            if lo < 0 or hi >= len(self._snapshot.columns) or (hi - lo) > 64:
                return None
            nodes: list[_CompiledNode] = []
            for ci in range(lo, hi + 1):
                cn = _col_node(ci)
                if cn is None:
                    return None
                nodes.append(cn)
            return nodes

        def _is_fully_absolute_range(rnode: RangeRefNode) -> bool:
            if rnode.start_row is None and rnode.end_row is None:
                return True
            return rnode.abs_r1 and rnode.abs_r2

        def _compile_scalar_lit(val: Any) -> _CompiledNode:
            if is_calc_error_value(val):
                return _err_node(str(val), "num")
            if val is None:
                return _CompiledNode(val=pl.lit(None), err=None, kind="any")
            if isinstance(val, bool):
                return _CompiledNode(val=pl.lit(val), err=None, kind="bool")
            if isinstance(val, (int, float)):
                return _CompiledNode(val=pl.lit(float(val)), err=None, kind="num")
            return _CompiledNode(val=pl.lit(str(val)), err=None, kind="str")

        def _compile(node: CalcNode) -> _CompiledNode | None:
            if isinstance(node, NumberNode):
                return _CompiledNode(val=pl.lit(float(node.value)), err=None, kind="num")
            if isinstance(node, StringNode):
                return _CompiledNode(val=pl.lit(node.value), err=None, kind="str")
            if isinstance(node, BoolNode):
                return _CompiledNode(val=pl.lit(node.value), err=None, kind="bool")
            if isinstance(node, ErrorNode):
                return _err_node(node.code, "num")
            if isinstance(node, OmittedArgNode):
                return _CompiledNode(val=pl.lit(0.0), err=None, kind="num")
            if isinstance(node, UnknownNameNode):
                return _err_node(ERR_NAME, "num")

            if isinstance(node, CellRefNode):
                if (
                    node.col_idx < 0
                    or node.col_idx >= len(self._snapshot.columns)
                    or node.row_idx < 0
                ):
                    return _err_node(ERR_REF, "num")
                if node.abs_row:
                    try:
                        scalar = _read_single_cell(
                            node.col_idx,
                            node.row_idx,
                            self._snapshot,
                            self._overlay,
                            self._temp_store,
                        )
                    except CalcError as exc:
                        return _err_node(exc.code, "num")
                    return _compile_scalar_lit(scalar)
                if source_row is not None and node.row_idx != source_row:
                    return None
                return _col_node(node.col_idx)

            if isinstance(node, RangeRefNode):
                return None

            if isinstance(node, UnaryOpNode):
                inner = _compile(node.operand)
                if inner is None:
                    return None
                num, err = _arith_num(inner)
                if node.op == "+":
                    return _CompiledNode(val=num, err=err, kind="num")
                if node.op == "-":
                    return _CompiledNode(val=-num, err=err, kind="num")
                if node.op == "%":
                    return _CompiledNode(val=num / 100.0, err=err, kind="num")
                return None

            if isinstance(node, BinOpNode):
                left = _compile(node.left)
                right = _compile(node.right)
                if left is None or right is None:
                    return None
                if node.op == "&":
                    return _CompiledNode(
                        val=pl.concat_str([_str_expr(left), _str_expr(right)]),
                        err=_coalesce_errs(left.err, right.err),
                        kind="str",
                    )
                if node.op in ("=", "<>", "<", "<=", ">", ">="):
                    err = _coalesce_errs(left.err, right.err)
                    if left.kind == "bool" and right.kind == "bool":
                        lb = left.val.cast(pl.Boolean, strict=False)
                        rb = right.val.cast(pl.Boolean, strict=False)
                        return _CompiledNode(val=_apply_cmp(node.op, lb, rb), err=err, kind="bool")
                    if left.kind == "num" and right.kind == "num":
                        ln = left.val.cast(pl.Float64, strict=False).fill_null(0.0)
                        rn = right.val.cast(pl.Float64, strict=False).fill_null(0.0)
                        return _CompiledNode(val=_apply_cmp(node.op, ln, rn), err=err, kind="bool")
                    ln_raw = _try_num_expr(left)
                    rn_raw = _try_num_expr(right)
                    l_blank = _is_empty_expr(left)
                    r_blank = _is_empty_expr(right)
                    l_eff = pl.when(l_blank & rn_raw.is_not_null()).then(0.0).otherwise(ln_raw)
                    r_eff = pl.when(r_blank & ln_raw.is_not_null()).then(0.0).otherwise(rn_raw)
                    both_num = l_eff.is_not_null() & r_eff.is_not_null()
                    cmp_val = (
                        pl.when(both_num)
                        .then(_apply_cmp(node.op, l_eff, r_eff))
                        .otherwise(_apply_cmp(node.op, _str_expr(left), _str_expr(right)))
                    )
                    return _CompiledNode(val=cmp_val, err=err, kind="bool")

                ln, lerr = _arith_num(left)
                rn, rerr = _arith_num(right)
                base_err = _coalesce_errs(lerr, rerr)
                if node.op == "+":
                    res = ln + rn
                    return _CompiledNode(
                        val=res, err=_coalesce_errs(base_err, _overflow_err(res)), kind="num"
                    )
                if node.op == "-":
                    res = ln - rn
                    return _CompiledNode(
                        val=res, err=_coalesce_errs(base_err, _overflow_err(res)), kind="num"
                    )
                if node.op == "*":
                    res = ln * rn
                    return _CompiledNode(
                        val=res, err=_coalesce_errs(base_err, _overflow_err(res)), kind="num"
                    )
                if node.op == "/":
                    div_err = pl.when(rn == 0.0).then(pl.lit(ERR_DIV0)).otherwise(None)
                    res = pl.when(rn != 0.0).then(ln / rn).otherwise(None)
                    return _CompiledNode(
                        val=res,
                        err=_coalesce_errs(base_err, div_err, _overflow_err(res)),
                        kind="num",
                    )
                if node.op == "^":
                    neg_non_int = (ln < 0.0) & (rn != rn.floor())
                    zero_neg = (ln == 0.0) & (rn < 0.0)
                    p_err = (
                        pl.when(neg_non_int)
                        .then(pl.lit(ERR_NUM))
                        .when(zero_neg)
                        .then(pl.lit(ERR_DIV0))
                        .otherwise(None)
                    )
                    res = pl.when(neg_non_int | zero_neg).then(None).otherwise(ln.pow(rn))
                    return _CompiledNode(
                        val=res,
                        err=_coalesce_errs(base_err, p_err, _overflow_err(res)),
                        kind="num",
                    )
                return None

            if isinstance(node, FuncCallNode):
                canon = _FUNC_ALIASES.get(node.name.upper())
                if canon is None:
                    return _err_node(ERR_NAME, "num")

                # IF / WENN
                if canon == "IF":
                    if not (1 <= len(node.args) <= 3):
                        return _err_node(ERR_VALUE, "num")
                    c_node = _compile(node.args[0])
                    if c_node is None:
                        return None
                    t_node = (
                        _compile(node.args[1])
                        if len(node.args) > 1
                        else _CompiledNode(val=pl.lit(True), err=None, kind="bool")
                    )
                    f_node = (
                        _compile(node.args[2])
                        if len(node.args) > 2
                        else _CompiledNode(val=pl.lit(False), err=None, kind="bool")
                    )
                    if t_node is None or f_node is None:
                        return None
                    # Preserve exact Python type parity when branches have incompatible types
                    if t_node.kind != f_node.kind and "any" not in (t_node.kind, f_node.kind):
                        return None
                    c_bool, c_err = _bool_expr(c_node)
                    res_kind: _NodeKind = t_node.kind if t_node.kind == f_node.kind else "any"
                    t_val = _arith_num(t_node)[0] if res_kind == "num" else (
                        _str_expr(t_node) if res_kind == "str" else t_node.val
                    )
                    f_val = _arith_num(f_node)[0] if res_kind == "num" else (
                        _str_expr(f_node) if res_kind == "str" else f_node.val
                    )
                    if res_kind == "any":
                        # Avoid Polars schema mismatch if one branch is typed literal and other col
                        if t_node.kind != f_node.kind:
                            return None
                    branch_err: pl.Expr | None
                    if t_node.err is None and f_node.err is None:
                        branch_err = None
                    else:
                        te = t_node.err if t_node.err is not None else pl.lit(None, dtype=pl.String)
                        fe = f_node.err if f_node.err is not None else pl.lit(None, dtype=pl.String)
                        branch_err = pl.when(c_bool).then(te).otherwise(fe)
                    return _CompiledNode(
                        val=pl.when(c_bool).then(t_val).otherwise(f_val),
                        err=_coalesce_errs(c_err, branch_err),
                        kind=res_kind,
                    )

                # IFERROR / WENNFEHLER
                if canon == "IFERROR":
                    if len(node.args) != 2:
                        return _err_node(ERR_VALUE, "num")
                    p_node = _compile(node.args[0])
                    fb_node = _compile(node.args[1])
                    if p_node is None or fb_node is None:
                        return None
                    if p_node.err is None:
                        return p_node
                    if p_node.kind != fb_node.kind and "any" not in (p_node.kind, fb_node.kind):
                        return None
                    res_kind = p_node.kind if p_node.kind == fb_node.kind else "any"
                    if res_kind == "any" and p_node.kind != fb_node.kind:
                        return None
                    has_err = p_node.err.is_not_null()
                    p_val = _arith_num(p_node)[0] if res_kind == "num" else (
                        _str_expr(p_node) if res_kind == "str" else p_node.val
                    )
                    fb_val = _arith_num(fb_node)[0] if res_kind == "num" else (
                        _str_expr(fb_node) if res_kind == "str" else fb_node.val
                    )
                    out_err = (
                        pl.when(has_err).then(fb_node.err).otherwise(None)
                        if fb_node.err is not None
                        else None
                    )
                    return _CompiledNode(
                        val=pl.when(has_err).then(fb_val).otherwise(p_val),
                        err=out_err,
                        kind=res_kind,
                    )

                # Aggregates: pre-eval absolute ranges once, or vectorize horizontal same-row
                if canon in ("SUM", "AVG", "MIN", "MAX", "COUNT"):
                    if not node.args:
                        return _err_node(ERR_VALUE, "num")
                    if (
                        len(node.args) == 1
                        and isinstance(node.args[0], RangeRefNode)
                        and _is_fully_absolute_range(node.args[0])
                    ):
                        range_node = node.args[0]
                        sr1, sr2 = range_node.start_row, range_node.end_row
                        if sr1 is not None and sr2 is not None:
                            sr1, sr2 = min(sr1, sr2), max(sr1, sr2)
                        ref = RangeRef(
                            start_col=min(range_node.start_col, range_node.end_col),
                            end_col=max(range_node.start_col, range_node.end_col),
                            start_row=sr1,
                            end_row=sr2,
                        )
                        try:
                            agg_val = _aggregate_range(
                                canon, ref, self._snapshot, self._overlay, self._temp_store
                            )
                        except CalcError as exc:
                            return _CompiledNode(
                                val=pl.lit(None, dtype=pl.Float64),
                                err=pl.lit(exc.code),
                                kind="num",
                            )
                        return _CompiledNode(val=pl.lit(float(agg_val)), err=None, kind="num")

                    # Horizontal same-row args / range
                    item_nodes: list[tuple[_CompiledNode, bool]] = []
                    for arg in node.args:
                        if isinstance(arg, RangeRefNode):
                            expanded = _expand_same_row_range(arg)
                            if expanded is None:
                                return None
                            for cn in expanded:
                                item_nodes.append((cn, False))
                        else:
                            comp_arg = _compile(arg)
                            if comp_arg is None:
                                return None
                            is_lit = isinstance(arg, (StringNode, NumberNode, BoolNode))
                            if is_lit and isinstance(arg, StringNode) and canon != "COUNT":
                                if _parse_calc_float(arg.value) is None:
                                    return _CompiledNode(
                                        val=pl.lit(None, dtype=pl.Float64),
                                        err=pl.lit(ERR_VALUE),
                                        kind="num",
                                    )
                            item_nodes.append((comp_arg, is_lit))
                    if not item_nodes:
                        return None

                    num_exprs: list[pl.Expr] = []
                    item_errs: list[pl.Expr | None] = []
                    for cn, is_lit in item_nodes:
                        if canon != "COUNT":
                            item_errs.append(cn.err)
                        if cn.kind == "bool":
                            if is_lit:
                                num_exprs.append(cn.val.cast(pl.Float64, strict=False))
                            else:
                                num_exprs.append(pl.lit(None, dtype=pl.Float64))
                        else:
                            num_exprs.append(_try_num_expr(cn))

                    agg_err = _coalesce_errs(*item_errs) if canon != "COUNT" else None
                    cnt_e = pl.sum_horizontal([e.is_not_null().cast(pl.Int64) for e in num_exprs])
                    if canon == "COUNT":
                        return _CompiledNode(val=cnt_e.cast(pl.Float64), err=None, kind="num")
                    if canon == "SUM":
                        sum_e = pl.sum_horizontal([e.fill_null(0.0) for e in num_exprs])
                        return _CompiledNode(val=sum_e, err=agg_err, kind="num")
                    if canon == "AVG":
                        sum_e = pl.sum_horizontal([e.fill_null(0.0) for e in num_exprs])
                        div0 = pl.when(cnt_e == 0).then(pl.lit(ERR_DIV0)).otherwise(None)
                        val_e = (
                            pl.when(cnt_e > 0)
                            .then(sum_e / cnt_e.cast(pl.Float64))
                            .otherwise(None)
                        )
                        return _CompiledNode(
                            val=val_e, err=_coalesce_errs(agg_err, div0), kind="num"
                        )
                    if canon == "MIN":
                        min_e = pl.min_horizontal(num_exprs).fill_null(0.0)
                        return _CompiledNode(val=min_e, err=agg_err, kind="num")
                    if canon == "MAX":
                        max_e = pl.max_horizontal(num_exprs).fill_null(0.0)
                        return _CompiledNode(val=max_e, err=agg_err, kind="num")

                if canon == "COUNTA":
                    return None

                # ROUND / RUNDEN (commercial half-away-from-zero, exact Decimal parity)
                if canon == "ROUND":
                    if not (1 <= len(node.args) <= 2):
                        return _err_node(ERR_VALUE, "num")
                    digits = 0
                    if len(node.args) == 2:
                        if isinstance(node.args[1], OmittedArgNode):
                            digits = 0
                        else:
                            c_dig = _const_int_arg(node.args[1])
                            if c_dig is None or not (-15 <= c_dig <= 15):
                                return None
                            digits = c_dig
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    num, err = _arith_num(a0)
                    if digits == 0:
                        rounded = num.round(0, mode="half_away_from_zero")
                    elif digits > 0:
                        scale = 10.0 ** digits
                        adj = pl.when(num.abs() * scale < 1e14).then(
                            num * (1.0 + 1e-15)
                        ).otherwise(num)
                        rounded = (
                            pl.when(num.abs() >= float(1 << 53))
                            .then(num)
                            .otherwise(adj.round(digits, mode="half_away_from_zero"))
                        )
                    else:
                        inv = 10.0 ** (-digits)
                        rounded = (num / inv).round(0, mode="half_away_from_zero") * inv
                    rounded = pl.when(rounded == 0.0).then(0.0).otherwise(rounded)
                    return _CompiledNode(val=rounded, err=err, kind="num")

                # ABS
                if canon == "ABS":
                    if len(node.args) != 1:
                        return _err_node(ERR_VALUE, "num")
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    num, err = _arith_num(a0)
                    return _CompiledNode(val=num.abs(), err=err, kind="num")

                # LEFT / LINKS
                if canon == "LEFT":
                    if not (1 <= len(node.args) <= 2):
                        return _err_node(ERR_VALUE, "str")
                    if len(node.args) == 2:
                        n_val = _const_int_arg(node.args[1])
                        if n_val is None:
                            return None
                        if n_val < 0:
                            return _err_node(ERR_VALUE, "str")
                    else:
                        n_val = 1
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    return _CompiledNode(
                        val=_str_expr(a0).str.slice(0, n_val),
                        err=a0.err,
                        kind="str",
                    )

                # RIGHT / RECHTS
                if canon == "RIGHT":
                    if not (1 <= len(node.args) <= 2):
                        return _err_node(ERR_VALUE, "str")
                    if len(node.args) == 2:
                        n_val = _const_int_arg(node.args[1])
                        if n_val is None:
                            return None
                        if n_val < 0:
                            return _err_node(ERR_VALUE, "str")
                    else:
                        n_val = 1
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    out_s = pl.lit("") if n_val == 0 else _str_expr(a0).str.tail(n_val)
                    return _CompiledNode(val=out_s, err=a0.err, kind="str")

                # MID / TEIL
                if canon == "MID":
                    if len(node.args) != 3:
                        return _err_node(ERR_VALUE, "str")
                    s_pos = _const_int_arg(node.args[1])
                    length = _const_int_arg(node.args[2])
                    if s_pos is None or length is None:
                        return None
                    if s_pos < 1 or length < 0:
                        return _err_node(ERR_VALUE, "str")
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    return _CompiledNode(
                        val=_str_expr(a0).str.slice(s_pos - 1, length),
                        err=a0.err,
                        kind="str",
                    )

                # LEN / LÄNGE
                if canon == "LEN":
                    if len(node.args) != 1:
                        return _err_node(ERR_VALUE, "num")
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    return _CompiledNode(
                        val=_str_expr(a0).str.len_chars().cast(pl.Int64),
                        err=a0.err,
                        kind="num",
                    )

                # TRIM / GLÄTTEN (strip outer spaces & collapse multiple internal spaces)
                if canon == "TRIM":
                    if len(node.args) != 1:
                        return _err_node(ERR_VALUE, "str")
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    return _CompiledNode(
                        val=_str_expr(a0).str.strip_chars(" ").str.replace_all(r" +", " "),
                        err=a0.err,
                        kind="str",
                    )

                # UPPER / GROSS
                if canon == "UPPER":
                    if len(node.args) != 1:
                        return _err_node(ERR_VALUE, "str")
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    return _CompiledNode(
                        val=_str_expr(a0).str.to_uppercase(),
                        err=a0.err,
                        kind="str",
                    )

                # LOWER / KLEIN
                if canon == "LOWER":
                    if len(node.args) != 1:
                        return _err_node(ERR_VALUE, "str")
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    return _CompiledNode(
                        val=_str_expr(a0).str.to_lowercase(),
                        err=a0.err,
                        kind="str",
                    )

                # CONCAT / VERKETTEN
                if canon == "CONCAT":
                    if not node.args:
                        return _err_node(ERR_VALUE, "str")
                    str_parts: list[pl.Expr] = []
                    errs: list[pl.Expr | None] = []
                    for arg in node.args:
                        if isinstance(arg, RangeRefNode):
                            expanded = _expand_same_row_range(arg)
                            if expanded is None:
                                return None
                            for cn in expanded:
                                str_parts.append(_str_expr(cn))
                                errs.append(cn.err)
                        else:
                            comp_part = _compile(arg)
                            if comp_part is None:
                                return None
                            str_parts.append(_str_expr(comp_part))
                            errs.append(comp_part.err)
                    return _CompiledNode(
                        val=pl.concat_str(str_parts),
                        err=_coalesce_errs(*errs),
                        kind="str",
                    )

                # REPLACE / ERSETZEN(text; start_pos; num_chars; new_text) — 4 args, 1-indexed
                if canon == "REPLACE":
                    if len(node.args) != 4:
                        return _err_node(ERR_VALUE, "str")
                    pos_1 = _const_int_arg(node.args[1])
                    length = _const_int_arg(node.args[2])
                    if pos_1 is None or length is None:
                        return None
                    if pos_1 < 1 or length < 0:
                        return _err_node(ERR_VALUE, "str")
                    a0 = _compile(node.args[0])
                    a3 = _compile(node.args[3])
                    if a0 is None or a3 is None:
                        return None
                    s_e = _str_expr(a0)
                    new_e = _str_expr(a3)
                    pos0 = pos_1 - 1
                    prefix = s_e.str.slice(0, pos0)
                    suffix = s_e.str.slice(pos0 + length)
                    return _CompiledNode(
                        val=pl.concat_str([prefix, new_e, suffix]),
                        err=_coalesce_errs(a0.err, a3.err),
                        kind="str",
                    )

                # SUBSTITUTE / WECHSELN(text; old_text; new_text; [instance_num])
                if canon == "SUBSTITUTE":
                    if not (3 <= len(node.args) <= 4):
                        return _err_node(ERR_VALUE, "str")
                    if len(node.args) == 4:
                        # 4th-arg specific-instance replacement falls back cleanly to row eval
                        return None
                    if not (
                        isinstance(node.args[1], StringNode)
                        and isinstance(node.args[2], StringNode)
                    ):
                        return None
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    s_e = _str_expr(a0)
                    old_s = node.args[1].value
                    new_s = node.args[2].value
                    if old_s == "":
                        return _CompiledNode(val=s_e, err=a0.err, kind="str")
                    return _CompiledNode(
                        val=s_e.str.replace_all(old_s, new_s, literal=True),
                        err=a0.err,
                        kind="str",
                    )

                # AND / UND
                if canon == "AND":
                    if not node.args:
                        return _err_node(ERR_VALUE, "bool")
                    b_exprs: list[pl.Expr] = []
                    errs = []
                    for arg in node.args:
                        comp_bool = _compile(arg)
                        if comp_bool is None:
                            return None
                        be, berr = _bool_expr(comp_bool)
                        b_exprs.append(be)
                        errs.append(berr)
                    res = b_exprs[0]
                    for e in b_exprs[1:]:
                        res = res & e
                    return _CompiledNode(val=res, err=_coalesce_errs(*errs), kind="bool")

                # OR / ODER
                if canon == "OR":
                    if not node.args:
                        return _err_node(ERR_VALUE, "bool")
                    b_exprs = []
                    errs = []
                    for arg in node.args:
                        comp_bool = _compile(arg)
                        if comp_bool is None:
                            return None
                        be, berr = _bool_expr(comp_bool)
                        b_exprs.append(be)
                        errs.append(berr)
                    res = b_exprs[0]
                    for e in b_exprs[1:]:
                        res = res | e
                    return _CompiledNode(val=res, err=_coalesce_errs(*errs), kind="bool")

                # NOT / NICHT
                if canon == "NOT":
                    if len(node.args) != 1:
                        return _err_node(ERR_VALUE, "bool")
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    be, berr = _bool_expr(a0)
                    return _CompiledNode(val=~be, err=berr, kind="bool")

                # ISBLANK / ISTLEER
                if canon == "ISBLANK":
                    if len(node.args) != 1:
                        return _err_node(ERR_VALUE, "bool")
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    blank = _is_empty_expr(a0)
                    val_b = (
                        pl.when(a0.err.is_not_null()).then(False).otherwise(blank)
                        if a0.err is not None
                        else blank
                    )
                    return _CompiledNode(val=val_b, err=None, kind="bool")

                # ISNUMBER / ISTZAHL
                if canon == "ISNUMBER":
                    if len(node.args) != 1:
                        return _err_node(ERR_VALUE, "bool")
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    if a0.kind == "bool":
                        return _CompiledNode(val=pl.lit(False), err=None, kind="bool")
                    num_ok = _try_num_expr(a0).is_not_null()
                    val_b = (
                        pl.when(a0.err.is_not_null()).then(False).otherwise(num_ok)
                        if a0.err is not None
                        else num_ok
                    )
                    return _CompiledNode(val=val_b, err=None, kind="bool")

                # ISERROR / ISTFEHLER
                if canon == "ISERROR":
                    if len(node.args) != 1:
                        return _err_node(ERR_VALUE, "bool")
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    val_b = a0.err.is_not_null() if a0.err is not None else pl.lit(False)
                    return _CompiledNode(val=val_b, err=None, kind="bool")

                # IFS / WENNS(cond1; val1; cond2; val2; ...)
                if canon == "IFS":
                    if len(node.args) < 2 or (len(node.args) % 2) != 0:
                        return _err_node(ERR_VALUE, "num")
                    pairs_compiled: list[tuple[pl.Expr, pl.Expr | None, _CompiledNode]] = []
                    for idx_p in range(0, len(node.args), 2):
                        cn_c = _compile(node.args[idx_p])
                        cn_v = _compile(node.args[idx_p + 1])
                        if cn_c is None or cn_v is None:
                            return None
                        cb, cerr = _bool_expr(cn_c)
                        pairs_compiled.append((cb, cerr, cn_v))
                    kinds = {p[2].kind for p in pairs_compiled}
                    if len(kinds) > 1:
                        return None
                    res_k: _NodeKind = next(iter(kinds))
                    val_out: pl.Expr = pl.lit(
                        None,
                        dtype=(
                            pl.String
                            if res_k == "str"
                            else (pl.Boolean if res_k == "bool" else pl.Float64)
                        ),
                    )
                    err_out: pl.Expr = pl.lit(ERR_NA, dtype=pl.String)
                    for cb, cerr, cn_v in reversed(pairs_compiled):
                        v_e = (
                            _arith_num(cn_v)[0]
                            if res_k == "num"
                            else (_str_expr(cn_v) if res_k == "str" else cn_v.val)
                        )
                        v_err = (
                            cn_v.err if cn_v.err is not None else pl.lit(None, dtype=pl.String)
                        )
                        val_out = pl.when(cb).then(v_e).otherwise(val_out)
                        next_err = pl.when(cb).then(v_err).otherwise(err_out)
                        if cerr is not None:
                            err_out = pl.when(cerr.is_not_null()).then(cerr).otherwise(next_err)
                        else:
                            err_out = next_err
                    return _CompiledNode(val=val_out, err=err_out, kind=res_k)

                # ROUNDUP / AUFRUNDEN & ROUNDDOWN / ABRUNDEN
                if canon in ("ROUNDUP", "ROUNDDOWN"):
                    if not (1 <= len(node.args) <= 2):
                        return _err_node(ERR_VALUE, "num")
                    digits = 0
                    if len(node.args) == 2 and not isinstance(node.args[1], OmittedArgNode):
                        c_dig = _const_int_arg(node.args[1])
                        if c_dig is None or not (-15 <= c_dig <= 15):
                            return None
                        digits = c_dig
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    num, err = _arith_num(a0)
                    ax = num.abs()
                    if digits == 0:
                        mag = ax.ceil() if canon == "ROUNDUP" else ax.floor()
                    elif digits > 0:
                        step = 10.0 ** (-digits)
                        r = ax.round(digits)
                        if canon == "ROUNDUP":
                            raw_mag = pl.when(r >= ax).then(r).otherwise((r + step).round(digits))
                        else:
                            raw_mag = pl.when(r <= ax).then(r).otherwise((r - step).round(digits))
                        mag = pl.when(ax >= float(1 << 53)).then(ax).otherwise(raw_mag)
                    else:
                        inv = 10.0 ** (-digits)
                        q = (ax / inv).round(0) * inv
                        if canon == "ROUNDUP":
                            raw_mag = pl.when(q >= ax).then(q).otherwise(q + inv)
                        else:
                            raw_mag = pl.when(q <= ax).then(q).otherwise(q - inv)
                        mag = pl.when(ax >= inv * float(1 << 53)).then(ax).otherwise(raw_mag)
                    signed = (
                        pl.when(num == 0.0)
                        .then(0.0)
                        .when(num < 0.0)
                        .then(-mag)
                        .otherwise(mag)
                    )
                    return _CompiledNode(
                        val=signed,
                        err=_coalesce_errs(err, _overflow_err(signed)),
                        kind="num",
                    )

                # INT / GANZZAHL
                if canon == "INT":
                    if len(node.args) != 1:
                        return _err_node(ERR_VALUE, "num")
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    num, err = _arith_num(a0)
                    return _CompiledNode(val=num.floor(), err=err, kind="num")

                # MOD / REST
                if canon == "MOD":
                    if len(node.args) != 2:
                        return _err_node(ERR_VALUE, "num")
                    a0 = _compile(node.args[0])
                    a1 = _compile(node.args[1])
                    if a0 is None or a1 is None:
                        return None
                    ln, lerr = _arith_num(a0)
                    rn, rerr = _arith_num(a1)
                    div0 = pl.when(rn == 0.0).then(pl.lit(ERR_DIV0)).otherwise(None)
                    raw_mod = ln - rn * (ln / rn).floor()
                    mod_val = pl.when(rn != 0.0).then(
                        pl.when(raw_mod == 0.0).then(0.0).otherwise(raw_mod)
                    ).otherwise(None)
                    return _CompiledNode(
                        val=mod_val,
                        err=_coalesce_errs(lerr, rerr, div0, _overflow_err(mod_val)),
                        kind="num",
                    )

                # FIND / FINDEN & SEARCH / SUCHEN
                if canon in ("FIND", "SEARCH"):
                    if not (2 <= len(node.args) <= 3):
                        return _err_node(ERR_VALUE, "num")
                    if not isinstance(node.args[0], StringNode):
                        return None
                    start_1 = 1
                    if len(node.args) == 3 and not isinstance(node.args[2], OmittedArgNode):
                        c_s = _const_int_arg(node.args[2])
                        if c_s is None:
                            return None
                        if c_s < 1:
                            return _err_node(ERR_VALUE, "num")
                        start_1 = c_s
                    a1 = _compile(node.args[1])
                    if a1 is None:
                        return None
                    s_e = _str_expr(a1)
                    needle = node.args[0].value
                    valid_start = (s_e.str.len_chars().cast(pl.Int64) + 1) >= start_1
                    sub = s_e if start_1 == 1 else s_e.str.slice(start_1 - 1)
                    if canon == "FIND":
                        if needle == "":
                            pos_e = pl.when(valid_start).then(float(start_1)).otherwise(None)
                            nf_err = (
                                pl.when(~valid_start).then(pl.lit(ERR_VALUE)).otherwise(None)
                            )
                            return _CompiledNode(
                                val=pos_e, err=_coalesce_errs(a1.err, nf_err), kind="num"
                            )
                        found_0 = sub.str.find(needle, literal=True)
                    else:
                        if has_unescaped_wildcards(needle):
                            pat = wildcard_to_regex(needle, anchor=False)
                            found_0 = sub.str.find(pat, literal=False)
                        else:
                            lit_low = unescape_calc_wildcards(needle).lower()
                            if lit_low == "":
                                pos_e = (
                                    pl.when(valid_start).then(float(start_1)).otherwise(None)
                                )
                                nf_err = (
                                    pl.when(~valid_start).then(pl.lit(ERR_VALUE)).otherwise(None)
                                )
                                return _CompiledNode(
                                    val=pos_e, err=_coalesce_errs(a1.err, nf_err), kind="num"
                                )
                            found_0 = sub.str.to_lowercase().str.find(lit_low, literal=True)
                    ok = valid_start & found_0.is_not_null()
                    pos_e = pl.when(ok).then(found_0.cast(pl.Float64) + float(start_1)).otherwise(
                        None
                    )
                    nf_err = pl.when(~ok).then(pl.lit(ERR_VALUE)).otherwise(None)
                    return _CompiledNode(
                        val=pos_e, err=_coalesce_errs(a1.err, nf_err), kind="num"
                    )

                # TEXTJOIN / TEXTVERKETTEN(delimiter; ignore_empty; text1; ...)
                if canon == "TEXTJOIN":
                    if len(node.args) < 3:
                        return _err_node(ERR_VALUE, "str")
                    if not isinstance(node.args[0], StringNode):
                        return None
                    delim_str = node.args[0].value
                    if isinstance(node.args[1], BoolNode):
                        ignore_empty = node.args[1].value
                    elif isinstance(node.args[1], NumberNode):
                        ignore_empty = float(node.args[1].value) != 0.0
                    else:
                        return None
                    tj_parts: list[pl.Expr] = []
                    tj_errs: list[pl.Expr | None] = []
                    for arg in node.args[2:]:
                        if isinstance(arg, RangeRefNode):
                            expanded = _expand_same_row_range(arg)
                            if expanded is None:
                                return None
                            for cn in expanded:
                                se = _str_expr(cn)
                                tj_parts.append(
                                    pl.when(se == "").then(None).otherwise(se)
                                    if ignore_empty
                                    else se
                                )
                                tj_errs.append(cn.err)
                        else:
                            comp_p = _compile(arg)
                            if comp_p is None:
                                return None
                            se = _str_expr(comp_p)
                            tj_parts.append(
                                pl.when(se == "").then(None).otherwise(se) if ignore_empty else se
                            )
                            tj_errs.append(comp_p.err)
                    return _CompiledNode(
                        val=pl.concat_str(
                            tj_parts, separator=delim_str, ignore_nulls=ignore_empty
                        ).fill_null(""),
                        err=_coalesce_errs(*tj_errs),
                        kind="str",
                    )

                # Date functions (Phase 34e)
                if canon == "TODAY":
                    if len(node.args) != 0:
                        return _err_node(ERR_VALUE, "str")
                    return _CompiledNode(
                        val=pl.lit(datetime.date.today().isoformat()), err=None, kind="str"
                    )

                if canon == "NOW":
                    if len(node.args) != 0:
                        return _err_node(ERR_VALUE, "str")
                    return _CompiledNode(
                        val=pl.lit(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                        err=None,
                        kind="str",
                    )

                if canon in ("YEAR", "MONTH", "DAY", "ISOWEEKNUM"):
                    if len(node.args) != 1:
                        return _err_node(ERR_VALUE, "num")
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    d_e = build_parse_calc_date_expr(a0.val, a0.kind)
                    bad_d = pl.when(d_e.is_null()).then(pl.lit(ERR_VALUE)).otherwise(None)
                    if canon == "YEAR":
                        out_e = d_e.dt.year().cast(pl.Float64)
                    elif canon == "MONTH":
                        out_e = d_e.dt.month().cast(pl.Float64)
                    elif canon == "DAY":
                        out_e = d_e.dt.day().cast(pl.Float64)
                    else:
                        out_e = d_e.dt.week().cast(pl.Float64)
                    return _CompiledNode(
                        val=out_e, err=_coalesce_errs(a0.err, bad_d), kind="num"
                    )

                if canon == "WEEKNUM":
                    if not (1 <= len(node.args) <= 2):
                        return _err_node(ERR_VALUE, "num")
                    rt = 1
                    if len(node.args) == 2 and not isinstance(node.args[1], OmittedArgNode):
                        c_rt = _const_int_arg(node.args[1])
                        if c_rt is None:
                            return None
                        if c_rt not in VALID_WEEKNUM_TYPES:
                            return _err_node(ERR_NUM, "num")
                        rt = c_rt
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    d_e = build_parse_calc_date_expr(a0.val, a0.kind)
                    bad_d = pl.when(d_e.is_null()).then(pl.lit(ERR_VALUE)).otherwise(None)
                    return _CompiledNode(
                        val=compute_weeknum_expr(d_e, rt).cast(pl.Float64),
                        err=_coalesce_errs(a0.err, bad_d),
                        kind="num",
                    )

                if canon == "WEEKDAY":
                    if not (1 <= len(node.args) <= 2):
                        return _err_node(ERR_VALUE, "num")
                    rt = 1
                    if len(node.args) == 2 and not isinstance(node.args[1], OmittedArgNode):
                        c_rt = _const_int_arg(node.args[1])
                        if c_rt is None:
                            return None
                        if c_rt not in VALID_WEEKDAY_TYPES:
                            return _err_node(ERR_NUM, "num")
                        rt = c_rt
                    a0 = _compile(node.args[0])
                    if a0 is None:
                        return None
                    d_e = build_parse_calc_date_expr(a0.val, a0.kind)
                    bad_d = pl.when(d_e.is_null()).then(pl.lit(ERR_VALUE)).otherwise(None)
                    return _CompiledNode(
                        val=compute_weekday_expr(d_e, rt).cast(pl.Float64),
                        err=_coalesce_errs(a0.err, bad_d),
                        kind="num",
                    )

                if canon == "DATE":
                    if len(node.args) != 3:
                        return _err_node(ERR_VALUE, "str")
                    ay = _compile(node.args[0])
                    am = _compile(node.args[1])
                    ad = _compile(node.args[2])
                    if ay is None or am is None or ad is None:
                        return None
                    yn, yerr = _arith_num(ay)
                    mn, merr = _arith_num(am)
                    dn, derr = _arith_num(ad)
                    iso_e, num_err = build_date_from_ymd_expr(
                        yn.cast(pl.Int64), mn.cast(pl.Int64), dn.cast(pl.Int64)
                    )
                    return _CompiledNode(
                        val=iso_e,
                        err=_coalesce_errs(yerr, merr, derr, num_err),
                        kind="str",
                    )

                if canon == "DAYS":
                    if len(node.args) != 2:
                        return _err_node(ERR_VALUE, "num")
                    a0 = _compile(node.args[0])
                    a1 = _compile(node.args[1])
                    if a0 is None or a1 is None:
                        return None
                    d_end = build_parse_calc_date_expr(a0.val, a0.kind)
                    d_start = build_parse_calc_date_expr(a1.val, a1.kind)
                    bad_d = (
                        pl.when(d_end.is_null() | d_start.is_null())
                        .then(pl.lit(ERR_VALUE))
                        .otherwise(None)
                    )
                    diff_e = (
                        d_end.cast(pl.Int32).cast(pl.Int64)
                        - d_start.cast(pl.Int32).cast(pl.Int64)
                    ).cast(pl.Float64)
                    return _CompiledNode(
                        val=diff_e, err=_coalesce_errs(a0.err, a1.err, bad_d), kind="num"
                    )

                # Conditional Aggregates: COUNTIF / ZÄHLENWENN, SUMIF / SUMMEWENN,
                # AVERAGEIF / MITTELWERTWENN — O(N) streaming / hash-aggregation!
                if canon in _COND_AGG_FUNCS:
                    if canon == "COUNTIF":
                        if len(node.args) != 2:
                            return _err_node(ERR_VALUE, "num")
                    else:
                        if not (2 <= len(node.args) <= 3):
                            return _err_node(ERR_VALUE, "num")
                    if not isinstance(node.args[0], RangeRefNode):
                        return _err_node(ERR_VALUE, "num")
                    crit_rnode = node.args[0]
                    if not _is_fully_absolute_range(crit_rnode):
                        return None
                    sr1, sr2 = crit_rnode.start_row, crit_rnode.end_row
                    if sr1 is not None and sr2 is not None:
                        sr1, sr2 = min(sr1, sr2), max(sr1, sr2)
                    crit_ref = RangeRef(
                        start_col=min(crit_rnode.start_col, crit_rnode.end_col),
                        end_col=max(crit_rnode.start_col, crit_rnode.end_col),
                        start_row=sr1,
                        end_row=sr2,
                    )
                    try:
                        crit_cols, c_start, c_end = _validate_range_ref(
                            crit_ref, self._snapshot
                        )
                    except CalcError as exc:
                        return _err_node(exc.code, "num")

                    sum_cols: tuple[ColumnRef, ...] | None = None
                    s_start = c_start
                    if len(node.args) == 3 and not isinstance(node.args[2], OmittedArgNode):
                        if not isinstance(node.args[2], RangeRefNode):
                            return _err_node(ERR_VALUE, "num")
                        sum_rnode = node.args[2]
                        if not _is_fully_absolute_range(sum_rnode):
                            return None
                        ssr1, ssr2 = sum_rnode.start_row, sum_rnode.end_row
                        if ssr1 is not None and ssr2 is not None:
                            ssr1, ssr2 = min(ssr1, ssr2), max(ssr1, ssr2)
                        sum_ref = RangeRef(
                            start_col=min(sum_rnode.start_col, sum_rnode.end_col),
                            end_col=max(sum_rnode.start_col, sum_rnode.end_col),
                            start_row=ssr1,
                            end_row=ssr2,
                        )
                        try:
                            sum_cols, s_start, _s_end = _validate_range_ref(
                                sum_ref, self._snapshot
                            )
                        except CalcError as exc:
                            return _err_node(exc.code, "num")

                    cond_kind: CondAggKind = (
                        "COUNTIF"
                        if canon == "COUNTIF"
                        else ("SUMIF" if canon == "SUMIF" else "AVERAGEIF")
                    )

                    # Case 1: Constant criteria (literal or absolute cell ref) -> single O(N) pass
                    crit_arg = node.args[1]
                    const_crit_found = False
                    const_crit_val: Any = None
                    if isinstance(crit_arg, (StringNode, NumberNode, BoolNode)):
                        const_crit_found = True
                        const_crit_val = crit_arg.value
                    elif isinstance(crit_arg, OmittedArgNode):
                        const_crit_found = True
                        const_crit_val = None
                    elif isinstance(crit_arg, CellRefNode) and crit_arg.abs_row:
                        try:
                            const_crit_val = _read_single_cell(
                                crit_arg.col_idx,
                                crit_arg.row_idx,
                                self._snapshot,
                                self._overlay,
                                self._temp_store,
                            )
                            const_crit_found = True
                        except CalcError as exc:
                            return _err_node(exc.code, "num")

                    if const_crit_found:
                        try:
                            agg_val = eval_conditional_agg_streaming(
                                func_name=cond_kind,
                                crit_cols=crit_cols,
                                crit_start=c_start,
                                crit_end=c_end,
                                crit_val=const_crit_val,
                                sum_cols=sum_cols,
                                sum_start=s_start,
                                snapshot=self._snapshot,
                                overlay=self._overlay,
                                temp_store=self._temp_store,
                            )
                        except CalcError as exc:
                            return _err_node(exc.code, "num")
                        return _CompiledNode(val=pl.lit(float(agg_val)), err=None, kind="num")

                    # Case 2: Row-wise relative criteria (e.g. `=COUNTIF($A:$A; A2)`)
                    # -> O(N) 65k-batch Polars hash aggregation + O(1) per-row lookup!
                    # Dynamic expression criteria like `">" & B1` must fall back to the
                    # exact evaluator so comparison operators & wildcards are interpreted.
                    if not isinstance(crit_arg, CellRefNode):
                        return None
                    if len(crit_cols) != 1 or (sum_cols is not None and len(sum_cols) != 1):
                        return None
                    # Check full criteria column across all batches for dynamic operator/wildcard
                    # syntax (`">10"`, `"*abc*"`); when lookup col == range col, reuse the
                    # deduplicated hash-agg keys in O(unique_keys) instead of scanning twice.
                    same_lookup_col = False
                    if 0 <= crit_arg.col_idx < len(self._snapshot.columns):
                        lookup_col_ref = self._snapshot.columns[crit_arg.col_idx]
                        if lookup_col_ref.col_id == crit_cols[0].col_id:
                            same_lookup_col = True
                        elif column_has_dynamic_criteria_syntax(
                            lookup_col_ref, self._snapshot, self._overlay, self._temp_store
                        ):
                            return None
                    crit_compiled = _compile(crit_arg)
                    if crit_compiled is None:
                        return None
                    lookup_key = build_canonical_match_key_expr(
                        crit_compiled.val, crit_compiled.kind
                    )
                    hash_res = build_hash_lookup_conditional_agg(
                        func_name=cond_kind,
                        crit_col=crit_cols[0],
                        crit_start=c_start,
                        crit_end=c_end,
                        sum_col=sum_cols[0] if sum_cols is not None else None,
                        sum_start=s_start,
                        lookup_key_expr=lookup_key,
                        snapshot=self._snapshot,
                        overlay=self._overlay,
                        temp_store=self._temp_store,
                        abort_on_dynamic_key=same_lookup_col,
                    )
                    if hash_res is None:
                        return None
                    val_e, agg_err = hash_res
                    return _CompiledNode(
                        val=val_e,
                        err=_coalesce_errs(crit_compiled.err, agg_err),
                        kind="num",
                    )

                return None

            return None

        compiled = _compile(tree)
        if compiled is None:
            return None
        return CompiledFormula(
            expr=compiled.val,
            referenced_col_ids=tuple(referenced),
            err_expr=compiled.err,
            normalize_int=compiled.kind == "num",
        )


# ---------------------------------------------------------------------------
# Polars & Python Column Expression Evaluators (Preview + Streaming Apply)
# ---------------------------------------------------------------------------
# NOTE: Restricting Python builtins + AST checks is pragmatic defense-in-depth,
# NOT a cryptographically airtight VM sandbox. Untrusted `.csvrecipe.json`
# files still require explicit user confirmation (GUI dialog / `--allow-code`).

SAFE_PYTHON_BUILTINS: Mapping[str, Any] = MappingProxyType(
    {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "chr": chr,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "frozenset": frozenset,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "ord": ord,
        "pow": pow,
        "range": range,
        "repr": repr,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
    }
)

_BLOCKED_PYTHON_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "__builtins__",
        "__build_class__",
        "__loader__",
        "__spec__",
        "open",
        "eval",
        "exec",
        "compile",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "object",
        "super",
        "input",
        "breakpoint",
        "help",
        "exit",
        "quit",
    }
)

_BLOCKED_ATTR_NAMES: frozenset[str] = _BLOCKED_PYTHON_NAMES | frozenset(
    {
        # String format attribute-traversal vectors
        "format",
        "format_map",
        # Frame / generator / coroutine / traceback / code introspection vectors
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "tb_frame",
        "tb_next",
        "f_back",
        "f_globals",
        "f_builtins",
        "f_locals",
        "f_code",
        "co_consts",
        "func_globals",
        "func_code",
        "im_func",
        "im_self",
        "im_class",
        # Polars callback / I/O / module-leak attributes
        "map_elements",
        "map_batches",
        "map_groups",
        "map_dict",
        "selectors",
        "read_csv",
        "read_parquet",
        "read_ipc",
        "read_json",
        "read_ndjson",
        "read_database",
        "read_excel",
        "read_clipboard",
        "scan_csv",
        "scan_parquet",
        "scan_ipc",
        "scan_ndjson",
        "write_csv",
        "write_parquet",
        "write_ipc",
        "write_json",
        "write_ndjson",
        "write_database",
        "write_excel",
        "write_clipboard",
        "sink_csv",
        "sink_parquet",
        "sink_ipc",
        "sink_ndjson",
        # Common stdlib module leaks on raw modules
        "os",
        "sys",
        "builtins",
        "bltns",
        "enum",
        "subprocess",
        "importlib",
        "pathlib",
    }
)

_ALLOWED_EXPR_AST_NODES: tuple[type[ast.AST], ...] = (
    ast.Expression,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Call,
    ast.keyword,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.JoinedStr,
    ast.FormattedValue,
    ast.Tuple,
    ast.List,
    ast.Set,
    ast.Dict,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.comprehension,
    # Operators
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
    ast.Invert,
    ast.LShift,
    ast.RShift,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
)


class _FrozenNamespace:
    """Immutable allowlist proxy exposing only explicitly permitted symbols (no raw modules)."""

    __slots__ = ("_ns_name", "_ns_members")

    def __init__(self, name: str, members: Mapping[str, Any]) -> None:
        object.__setattr__(self, "_ns_name", name)
        object.__setattr__(self, "_ns_members", MappingProxyType(dict(members)))

    def __getattr__(self, item: str) -> Any:
        members: Mapping[str, Any] = object.__getattribute__(self, "_ns_members")
        if item in members:
            return members[item]
        ns_name: str = object.__getattribute__(self, "_ns_name")
        raise AttributeError(f"Safe namespace {ns_name!r} has no allowed attribute {item!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("Safe namespace proxy is read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("Safe namespace proxy is read-only")

    def __dir__(self) -> list[str]:
        members: Mapping[str, Any] = object.__getattribute__(self, "_ns_members")
        return sorted(members.keys())

    def __repr__(self) -> str:
        ns_name: str = object.__getattribute__(self, "_ns_name")
        return f"<SafeNamespace {ns_name!r}>"


SAFE_MATH_NAMESPACE = _FrozenNamespace(
    "math",
    {
        "ceil": math.ceil,
        "comb": math.comb,
        "copysign": math.copysign,
        "degrees": math.degrees,
        "e": math.e,
        "exp": math.exp,
        "fabs": math.fabs,
        "factorial": math.factorial,
        "floor": math.floor,
        "fmod": math.fmod,
        "fsum": math.fsum,
        "gcd": math.gcd,
        "hypot": math.hypot,
        "inf": math.inf,
        "isclose": math.isclose,
        "isfinite": math.isfinite,
        "isinf": math.isinf,
        "isnan": math.isnan,
        "isqrt": math.isqrt,
        "lcm": math.lcm,
        "log": math.log,
        "log10": math.log10,
        "log2": math.log2,
        "modf": math.modf,
        "nan": math.nan,
        "perm": math.perm,
        "pi": math.pi,
        "pow": math.pow,
        "prod": math.prod,
        "radians": math.radians,
        "remainder": math.remainder,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "atan2": math.atan2,
        "sqrt": math.sqrt,
        "tau": math.tau,
        "trunc": math.trunc,
    },
)

SAFE_RE_NAMESPACE = _FrozenNamespace(
    "re",
    {
        "match": re.match,
        "fullmatch": re.fullmatch,
        "search": re.search,
        "sub": re.sub,
        "subn": re.subn,
        "split": re.split,
        "findall": re.findall,
        "escape": re.escape,
        "IGNORECASE": int(re.IGNORECASE),
        "I": int(re.I),
        "MULTILINE": int(re.MULTILINE),
        "M": int(re.M),
        "DOTALL": int(re.DOTALL),
        "S": int(re.S),
        "ASCII": int(re.ASCII),
        "A": int(re.A),
    },
)

SAFE_DATETIME_NAMESPACE = _FrozenNamespace(
    "datetime",
    {
        "date": datetime.date,
        "time": datetime.time,
        "datetime": datetime.datetime,
        "timedelta": datetime.timedelta,
        "timezone": datetime.timezone,
        "MINYEAR": datetime.MINYEAR,
        "MAXYEAR": datetime.MAXYEAR,
    },
)

_SAFE_POLARS_BASE_MEMBERS: Mapping[str, Any] = MappingProxyType(
    {
        # Pure expression constructors (NO I/O, NO DataFrame/LazyFrame, NO selectors/os)
        "lit": pl.lit,
        "when": pl.when,
        "coalesce": pl.coalesce,
        "concat_str": pl.concat_str,
        "concat_list": pl.concat_list,
        "min_horizontal": pl.min_horizontal,
        "max_horizontal": pl.max_horizontal,
        "sum_horizontal": pl.sum_horizontal,
        "mean_horizontal": pl.mean_horizontal,
        "any_horizontal": pl.any_horizontal,
        "all_horizontal": pl.all_horizontal,
        "cum_sum": pl.cum_sum,
        "len": pl.len,
        "int_range": pl.int_range,
        "date": pl.date,
        "datetime": pl.datetime,
        "time": pl.time,
        "duration": pl.duration,
        "struct": pl.struct,
        # Safe DataType tokens for `.cast(...)`
        "String": pl.String,
        "Utf8": pl.String,
        "Int8": pl.Int8,
        "Int16": pl.Int16,
        "Int32": pl.Int32,
        "Int64": pl.Int64,
        "UInt8": pl.UInt8,
        "UInt16": pl.UInt16,
        "UInt32": pl.UInt32,
        "UInt64": pl.UInt64,
        "Float32": pl.Float32,
        "Float64": pl.Float64,
        "Boolean": pl.Boolean,
        "Date": pl.Date,
        "Datetime": pl.Datetime,
        "Time": pl.Time,
        "Duration": pl.Duration,
        "Null": pl.Null,
    }
)


def _make_safe_polars_namespace(col_resolver: Any) -> _FrozenNamespace:
    """Build a frozen `SafePolarsNamespace` binding `pl.col(...)` to tracked column lookup."""
    members = dict(_SAFE_POLARS_BASE_MEMBERS)
    members["col"] = col_resolver
    return _FrozenNamespace("polars", members)


def _validate_safe_expr_ast(expr_text: str) -> ast.Expression:
    """Parse `expr_text` in eval mode and enforce a strict AST allowlist and symbol blocklist."""
    tree = ast.parse(expr_text, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_EXPR_AST_NODES):
            raise ValueError(
                t("engine.formulas.blocked_python_symbol", symbol=type(node).__name__)
            )
        if isinstance(node, ast.Name):
            if node.id in _BLOCKED_PYTHON_NAMES or node.id.startswith("__"):
                raise ValueError(t("engine.formulas.blocked_python_symbol", symbol=node.id))
        elif isinstance(node, ast.Attribute):
            if node.attr in _BLOCKED_ATTR_NAMES or node.attr.startswith("_"):
                raise ValueError(t("engine.formulas.blocked_python_symbol", symbol=node.attr))
    return tree


def _compile_safe_python_expr(expr_text: str) -> Any:
    """Validate and compile a row-wise Python expression with restricted builtins."""
    tree = _validate_safe_expr_ast(expr_text)
    return compile(tree, "<python_expr>", "eval")


def _build_polars_expr_from_text(
    expr_text: str,
    columns: Sequence[ColumnRef],
) -> tuple[pl.Expr, tuple[str, ...]]:
    """Evaluate a user Polars expression string with `c("Name")` & `col_A` helpers."""
    tree = _validate_safe_expr_ast(expr_text)
    code_obj = compile(tree, "<polars_expr>", "eval")

    by_name = {col.name: col.col_id for col in columns}
    by_id = {col.col_id: col.col_id for col in columns}
    by_letter = {excel_col_name(i): col.col_id for i, col in enumerate(columns)}
    used_ids: list[str] = []
    seen: set[str] = set()

    def _track(cid: str) -> pl.Expr:
        if cid not in seen:
            seen.add(cid)
            used_ids.append(cid)
        return pl.col(cid)

    def c(name_or_id: str) -> pl.Expr:
        if name_or_id in by_name:
            return _track(by_name[name_or_id])
        if name_or_id in by_id:
            return _track(by_id[name_or_id])
        upper = name_or_id.upper()
        if upper in by_letter:
            return _track(by_letter[upper])
        raise KeyError(t("engine.formulas.unknown_column", col=repr(name_or_id)))

    # Collect exact identifier names from the validated AST (prevents `col_A` vs `col_AA`)
    referenced_names: set[str] = {
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
    }

    safe_pl = _make_safe_polars_namespace(c)
    env: dict[str, Any] = {"pl": safe_pl, "c": c, "math": SAFE_MATH_NAMESPACE}
    for idx, col in enumerate(columns):
        letter = excel_col_name(idx)
        key = f"col_{letter}"
        env[key] = _track(col.col_id) if key in referenced_names else pl.col(col.col_id)

    result = eval(code_obj, {"__builtins__": {}}, env)  # noqa: S307
    if not isinstance(result, pl.Expr):
        result = pl.lit(result)

    # Track any columns discovered by Polars expression root_names() as well
    try:
        for root_name in result.meta.root_names():
            if root_name in by_id and root_name not in seen:
                seen.add(root_name)
                used_ids.append(root_name)
    except Exception:  # noqa: BLE001
        pass

    return result, tuple(used_ids)


def _eval_python_batch(
    code_obj: Any,
    columns: Sequence[ColumnRef],
    col_data: dict[str, list[Any]],
    source_col_id: str | None,
    row_count: int,
    error_value: Any = "#FEHLER",
) -> list[Any]:
    """Evaluate a compiled Python row expression across a 65k batch with restricted builtins."""
    col_names = [col.name for col in columns]
    col_letters = [excel_col_name(i) for i in range(len(columns))]
    col_lists = [col_data[col.col_id] for col in columns]
    src_vals = col_data.get(source_col_id) if source_col_id is not None else None

    safe_globals: dict[str, Any] = {
        "__builtins__": SAFE_PYTHON_BUILTINS,
        "math": SAFE_MATH_NAMESPACE,
        "re": SAFE_RE_NAMESPACE,
        "datetime": SAFE_DATETIME_NAMESPACE,
    }
    out: list[Any] = [None] * row_count
    for r in range(row_count):
        row_dict: dict[str, Any] = {}
        local_ns: dict[str, Any] = {"row": row_dict}
        for i, cname in enumerate(col_names):
            v = col_lists[i][r]
            row_dict[cname] = v
            local_ns[col_letters[i]] = v
        default_val = col_lists[0][r] if col_lists else None
        local_ns["val"] = src_vals[r] if src_vals is not None else default_val
        try:
            out[r] = eval(code_obj, safe_globals, local_ns)  # noqa: S307
        except Exception:  # noqa: BLE001
            out[r] = error_value
    return out


def eval_batch_polars_series(
    expr: pl.Expr,
    ref_cols: Sequence[ColumnRef],
    phys_ids: Sequence[int] | np.ndarray,
    overlay: EditOverlay,
    temp_store: TempStore,
    err_expr: pl.Expr | None = None,
    normalize_int: bool = False,
    *,
    use_cache: bool = True,
) -> pl.Series | list[Any]:
    """Evaluate a compiled Polars expression directly on zero-copy Arrow -> Polars batches.

    Returns a `pl.Series` directly (0 Python cell objects) whenever no Calc error strings
    need to be mixed into a numeric series; falls back to `list[Any]` only on batches that
    actually produce mixed error strings.
    """
    n_rows = len(phys_ids)
    if n_rows == 0:
        return pl.Series("__out__", [], dtype=pl.Null)
    if ref_cols:
        df = read_columns_as_polars_frame(
            ref_cols,
            phys_ids,
            temp_store,
            overlay=overlay,
            use_cache=use_cache,
        )
    else:
        df = pl.DataFrame({"__dummy__": pl.repeat(0, n_rows, dtype=pl.Int8, eager=True)})

    def _maybe_norm_series(s: pl.Series) -> pl.Series:
        if not normalize_int or s.dtype != pl.Float64:
            return s
        non_null = s.drop_nulls()
        if len(non_null) == 0:
            return s
        all_int = bool(
            (
                non_null.is_finite()
                & (non_null == non_null.floor())
                & (non_null.abs() < _INT_SAFE_LIMIT)
            ).all()
        )
        if all_int:
            return s.cast(pl.Int64)
        return s

    def _ensure_len(s: pl.Series) -> pl.Series:
        if len(s) == 1 and n_rows > 1:
            return pl.repeat(s[0], n_rows, dtype=s.dtype, eager=True).alias(s.name)
        return s

    if err_expr is None:
        res_series = _maybe_norm_series(df.select(expr.alias("__out__"))["__out__"])
        return _ensure_len(res_series)

    res_df = df.select([expr.alias("__out__"), err_expr.alias("__err__")])
    out_s = res_df["__out__"]
    err_s = res_df["__err__"]
    if err_s.null_count() == len(err_s):
        return _ensure_len(_maybe_norm_series(out_s))

    out_vals = out_s.to_list()
    err_vals = err_s.to_list()
    if len(out_vals) == 1 and n_rows > 1:
        out_vals = out_vals * n_rows
    if len(err_vals) == 1 and n_rows > 1:
        err_vals = err_vals * n_rows
    return [
        err_v if err_v is not None else (_normalize_scalar(out_v) if normalize_int else out_v)
        for out_v, err_v in zip(out_vals, err_vals, strict=True)
    ]


def eval_batch_polars_expr(
    expr: pl.Expr,
    ref_cols: Sequence[ColumnRef],
    phys_ids: Sequence[int] | np.ndarray,
    overlay: EditOverlay,
    temp_store: TempStore,
    err_expr: pl.Expr | None = None,
    normalize_int: bool = False,
    *,
    use_cache: bool = True,
) -> list[Any]:
    """Evaluate a Polars expression on `phys_ids` and return a Python list of results."""
    if len(phys_ids) == 0:
        return []
    res = eval_batch_polars_series(
        expr,
        ref_cols,
        phys_ids,
        overlay,
        temp_store,
        err_expr=err_expr,
        normalize_int=normalize_int,
        use_cache=use_cache,
    )
    return res.to_list() if isinstance(res, pl.Series) else res


# Backwards-compatible alias for existing tests.
_eval_batch_polars_expr = eval_batch_polars_expr


def preview_expression_op(
    snapshot: TableSnapshot,
    expr_text: str,
    mode: ExpressionMode,
    source_col_id: str | None,
    sample_rows: int,
    overlay: EditOverlay,
    temp_store: TempStore,
) -> list[tuple[Any, Any]]:
    """Evaluate `expr_text` on the first `sample_rows` visible rows -> `[(before, after), ...]`."""
    n_rows = min(max(0, sample_rows), snapshot.visible_rows)
    if n_rows == 0 or not snapshot.columns:
        return []

    row_ids_path = (
        snapshot.view_row_ids_path
        if snapshot.view_row_ids_path is not None
        else snapshot.base_row_ids_path
    )
    if row_ids_path is not None:
        pids: Sequence[int] = read_row_ids_slice(row_ids_path, 0, n_rows, temp_store)
    else:
        pids = range(0, n_rows)

    before_col = (
        next((c for c in snapshot.columns if c.col_id == source_col_id), snapshot.columns[0])
        if source_col_id is not None
        else snapshot.columns[0]
    )
    before_vals = read_columns_for_physical_ids(
        (before_col,), pids, temp_store, overlay=overlay
    )[before_col.col_id]

    if mode == "calc":
        syntax_err = validate_calc_formula_syntax(expr_text)
        if syntax_err is not None:
            raise ValueError(syntax_err)
        compiler = FormulaCompiler(snapshot, overlay, temp_store)
        compiled = compiler.try_compile(expr_text, source_row=None)
        if compiled is not None:
            col_map = {c.col_id: c for c in snapshot.columns}
            ref_cols = tuple(col_map[cid] for cid in compiled.referenced_col_ids)
            after_vals = _eval_batch_polars_expr(
                compiled.expr,
                ref_cols,
                pids,
                overlay,
                temp_store,
                err_expr=compiled.err_expr,
                normalize_int=compiled.normalize_int,
            )
        else:
            after_vals = [
                evaluate_calc_formula(expr_text, snapshot, overlay, temp_store, row_shift=r)
                for r in range(n_rows)
            ]
    elif mode == "polars":
        pl_expr, ref_ids = _build_polars_expr_from_text(expr_text, snapshot.columns)
        col_map = {c.col_id: c for c in snapshot.columns}
        ref_cols = tuple(col_map[cid] for cid in ref_ids)
        after_vals = _eval_batch_polars_expr(pl_expr, ref_cols, pids, overlay, temp_store)
    elif mode == "python":
        code_obj = _compile_safe_python_expr(expr_text)
        col_data = read_columns_for_physical_ids(
            snapshot.columns, pids, temp_store, overlay=overlay
        )
        after_vals = _eval_python_batch(
            code_obj,
            snapshot.columns,
            col_data,
            source_col_id=before_col.col_id,
            row_count=len(pids),
        )
    else:
        raise ValueError(f"Unsupported expression mode: {mode!r}")

    return list(zip(before_vals, after_vals, strict=True))


# Backwards-compatible aliases (canonical implementations live in `_arrow_utils.py`).
_infer_arrow_type_from_sample = infer_arrow_type_from_sample
_arrow_to_polars = arrow_to_polars_type


def _values_to_arrow_array(values: Sequence[Any], arrow_type: pa.DataType) -> pa.Array:
    if pa.types.is_string(arrow_type):
        coerced_s = [None if v is None else (v if isinstance(v, str) else str(v)) for v in values]
        return pa.array(coerced_s, type=pa.string())
    if pa.types.is_float64(arrow_type):
        coerced_f = [None if v is None else float(v) for v in values]
        return pa.array(coerced_f, type=pa.float64())
    if pa.types.is_int64(arrow_type):
        coerced_i = [None if v is None else int(v) for v in values]
        return pa.array(coerced_i, type=pa.int64())
    if pa.types.is_boolean(arrow_type):
        coerced_b = [None if v is None else bool(v) for v in values]
        return pa.array(coerced_b, type=pa.bool_())
    return pa.array(values, type=arrow_type)


def apply_expression_column_op(
    snapshot: TableSnapshot,
    target_col_name: str,
    overwrite_col_id: str | None,
    expr_text: str,
    mode: ExpressionMode,
    only_visible: bool,
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> tuple[tuple[ColumnRef, ...], EditOverlay]:
    """Compute a new or overwritten column in 65k-row batches into a new sidecar Arrow file."""
    col_map = {c.col_id: c for c in snapshot.columns}
    if overwrite_col_id is not None and overwrite_col_id not in col_map:
        raise KeyError(f"Unknown column id: {overwrite_col_id!r}")

    overwrite_col = col_map[overwrite_col_id] if overwrite_col_id is not None else None
    target_col_id = (
        overwrite_col.col_id if overwrite_col is not None else f"col_{uuid.uuid4().hex[:12]}"
    )
    physical_name = overwrite_col.physical_name if overwrite_col is not None else target_col_id

    # Compile expression once up front
    pl_expr: pl.Expr | None = None
    pl_err_expr: pl.Expr | None = None
    pl_normalize_int: bool = False
    ref_cols: tuple[ColumnRef, ...] = ()
    py_code: Any = None

    unfiltered_snap: TableSnapshot | None = (
        replace(snapshot, view_row_ids_path=None, visible_rows=snapshot.total_rows)
        if (not only_visible and snapshot.view_row_ids_path is not None)
        else None
    )
    eval_snap = unfiltered_snap if unfiltered_snap is not None else snapshot

    if mode == "calc":
        compiler = FormulaCompiler(eval_snap, overlay, temp_store)
        compiled = compiler.try_compile(expr_text, source_row=None)
        if compiled is not None:
            pl_expr = compiled.expr
            pl_err_expr = compiled.err_expr
            pl_normalize_int = compiled.normalize_int
            ref_cols = tuple(col_map[cid] for cid in compiled.referenced_col_ids)
    elif mode == "polars":
        pl_expr, ref_ids = _build_polars_expr_from_text(expr_text, snapshot.columns)
        ref_cols = tuple(col_map[cid] for cid in ref_ids)
    elif mode == "python":
        py_code = _compile_safe_python_expr(expr_text)
    else:
        raise ValueError(f"Unsupported expression mode: {mode!r}")

    # Optional visible-row mask when `only_visible=True` and filter is active
    vis_mask: np.ndarray | None = None
    if only_visible and snapshot.view_row_ids_path is not None and snapshot.physical_row_count > 0:
        vis_mask, _ = build_pid_membership(
            snapshot.view_row_ids_path,
            snapshot.visible_rows,
            snapshot.physical_row_count,
            temp_store,
            cancel=cancel,
        )

    phys_count = snapshot.physical_row_count
    num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE if phys_count > 0 else 0
    sidecar_path: Path | None = None
    target_arrow_type: pa.DataType = pa.string()

    # Build visual-row mapping for non-vectorizable Calc formulas & collect synthetic inserted rows
    phys_to_vis_vrow: np.ndarray | None = None
    phys_to_base_vrow: np.ndarray | None = None
    inserted_vis_entries: list[tuple[int, int]] = []

    active_ids_path = (
        eval_snap.view_row_ids_path
        if eval_snap.view_row_ids_path is not None
        else eval_snap.base_row_ids_path
    )
    active_row_total = (
        eval_snap.visible_rows
        if eval_snap.view_row_ids_path is not None
        else eval_snap.total_rows
    )

    need_calc_map = mode == "calc" and pl_expr is None
    if need_calc_map and phys_count > 0 and active_ids_path is not None:
        phys_to_vis_vrow = np.full(phys_count, -1, dtype=np.int32)

    if active_ids_path is not None and active_row_total > 0:
        vpos = 0
        for chunk in iter_row_id_chunks(active_ids_path, active_row_total, temp_store):
            if cancel is not None:
                cancel.raise_if_cancelled()
            for off_i, raw_pid in enumerate(chunk.tolist()):
                pid_i = int(raw_pid)
                vrow_i = vpos + off_i
                if pid_i >= INSERTED_ROW_BIT:
                    inserted_vis_entries.append((vrow_i, pid_i))
                elif phys_to_vis_vrow is not None and 0 <= pid_i < phys_count:
                    phys_to_vis_vrow[pid_i] = vrow_i
            vpos += int(chunk.size)

    progress(0, t("engine.formulas.start", name=target_col_name))

    if phys_count > 0:
        sidecar_path = temp_store.next_path(prefix="sidecar", suffix=".arrow")
        writer: ManagedIpcWriter | None = None
        schema: pa.Schema | None = None
        try:
            for b_idx in range(num_batches):
                if cancel is not None:
                    cancel.raise_if_cancelled()

                b_start = b_idx * BATCH_SIZE
                expected = min(BATCH_SIZE, phys_count - b_start)
                pids = range(b_start, b_start + expected)
                use_batch_cache = temp_store.memory_mode != "eco"

                batch_series: pl.Series | None = None
                vals: list[Any] | None = None
                if pl_expr is not None:
                    res = eval_batch_polars_series(
                        pl_expr,
                        ref_cols,
                        pids,
                        overlay,
                        temp_store,
                        err_expr=pl_err_expr,
                        normalize_int=pl_normalize_int,
                        use_cache=use_batch_cache,
                    )
                    if isinstance(res, pl.Series):
                        batch_series = res
                    else:
                        vals = res
                elif mode == "python":
                    col_data = read_columns_for_physical_ids(
                        snapshot.columns,
                        pids,
                        temp_store,
                        overlay=overlay,
                        use_cache=use_batch_cache,
                    )
                    vals = _eval_python_batch(
                        py_code,
                        snapshot.columns,
                        col_data,
                        source_col_id=overwrite_col_id,
                        row_count=expected,
                    )
                else:
                    if phys_to_vis_vrow is None:
                        vals = [
                            evaluate_calc_formula(
                                expr_text, eval_snap, overlay, temp_store, row_shift=r
                            )
                            for r in range(b_start, b_start + expected)
                        ]
                    else:
                        vals = [None] * expected
                        orig_fallback: list[Any] | None = None
                        for i in range(expected):
                            pid_i = b_start + i
                            vrow_i = int(phys_to_vis_vrow[pid_i])
                            if vrow_i >= 0:
                                vals[i] = evaluate_calc_formula(
                                    expr_text, eval_snap, overlay, temp_store, row_shift=vrow_i
                                )
                            elif (
                                not only_visible
                                and phys_to_base_vrow is not None
                                and unfiltered_snap is not None
                                and int(phys_to_base_vrow[pid_i]) >= 0
                            ):
                                vals[i] = evaluate_calc_formula(
                                    expr_text,
                                    unfiltered_snap,
                                    overlay,
                                    temp_store,
                                    row_shift=int(phys_to_base_vrow[pid_i]),
                                )
                            elif overwrite_col is not None:
                                if orig_fallback is None:
                                    orig_fallback = read_columns_for_physical_ids(
                                        (overwrite_col,), pids, temp_store, overlay=overlay
                                    )[overwrite_col.col_id]
                                vals[i] = orig_fallback[i]

                # Preserve non-visible rows if `only_visible=True`
                if vis_mask is not None:
                    sub_mask = vis_mask[b_start : b_start + expected]
                    if not np.all(sub_mask):
                        if batch_series is not None:
                            vals = batch_series.to_list()
                            batch_series = None
                        assert vals is not None
                        if overwrite_col is not None:
                            orig_vals = read_columns_for_physical_ids(
                                (overwrite_col,),
                                pids,
                                temp_store,
                                overlay=overlay,
                                use_cache=use_batch_cache,
                            )[overwrite_col.col_id]
                        else:
                            orig_vals = [None] * expected
                        for i in range(expected):
                            if not sub_mask[i]:
                                vals[i] = orig_vals[i]

                if batch_series is not None:
                    if writer is None:
                        target_arrow_type = infer_arrow_type_from_series(batch_series)
                        schema = pa.schema([pa.field(physical_name, target_arrow_type)])
                        writer = temp_store.create_writer(sidecar_path, schema)

                    assert schema is not None
                    sidecar_path, schema, writer, target_arrow_type = (
                        safe_series_to_sidecar_batch(
                            batch_series,
                            physical_name,
                            sidecar_path,
                            schema,
                            writer,
                            target_arrow_type,
                            temp_store,
                            cancel=cancel,
                        )
                    )
                else:
                    assert vals is not None
                    if writer is None:
                        target_arrow_type = _infer_arrow_type_from_sample(vals)
                        schema = pa.schema([pa.field(physical_name, target_arrow_type)])
                        writer = temp_store.create_writer(sidecar_path, schema)

                    assert schema is not None
                    sidecar_path, schema, writer, target_arrow_type = (
                        safe_values_to_sidecar_batch(
                            vals,
                            physical_name,
                            sidecar_path,
                            schema,
                            writer,
                            target_arrow_type,
                            temp_store,
                            cancel=cancel,
                        )
                    )

                pct = min(99, int(((b_idx + 1) * 100) // max(num_batches, 1)))
                progress(pct, t("engine.formulas.progress", name=target_col_name, pct=pct))
        except BaseException:
            if writer is not None:
                writer.abort()
            else:
                temp_store.remove_file(sidecar_path)
            raise
        else:
            if writer is not None:
                writer.close()

    # Evaluate synthetic inserted rows (`pid >= INSERTED_ROW_BIT`) into `cur_overlay`
    inserted_updates: dict[int, Any] = {}

    def _eval_inserted_group(
        entries: list[tuple[int, int]],
        eval_snap: TableSnapshot,
    ) -> None:
        if not entries:
            return
        for start_i in range(0, len(entries), BATCH_SIZE):
            if cancel is not None:
                cancel.raise_if_cancelled()
            sub = entries[start_i : start_i + BATCH_SIZE]
            ins_pids = [pid_i for _, pid_i in sub]
            if pl_expr is not None:
                ins_vals = _eval_batch_polars_expr(
                    pl_expr,
                    ref_cols,
                    ins_pids,
                    overlay,
                    temp_store,
                    err_expr=pl_err_expr,
                    normalize_int=pl_normalize_int,
                )
            elif mode == "python":
                col_data = read_columns_for_physical_ids(
                    snapshot.columns, ins_pids, temp_store, overlay=overlay
                )
                ins_vals = _eval_python_batch(
                    py_code,
                    snapshot.columns,
                    col_data,
                    source_col_id=overwrite_col_id,
                    row_count=len(ins_pids),
                )
            else:
                ins_vals = [
                    evaluate_calc_formula(
                        expr_text, eval_snap, overlay, temp_store, row_shift=vrow_i
                    )
                    for vrow_i, _ in sub
                ]
            for (_, pid_i), val_i in zip(sub, ins_vals, strict=True):
                inserted_updates[pid_i] = val_i

    _eval_inserted_group(inserted_vis_entries, eval_snap)

    if phys_count == 0 and inserted_updates:
        target_arrow_type = _infer_arrow_type_from_sample(list(inserted_updates.values()))

    cur_overlay = overlay
    if overwrite_col is not None:
        if only_visible:
            cur_overlay = cur_overlay.without_physical_edits(overwrite_col.col_id, phys_count)
        else:
            cur_overlay = cur_overlay.without_columns([overwrite_col.col_id])
        if inserted_updates:
            cur_overlay = cur_overlay.with_edits({overwrite_col.col_id: inserted_updates})
        new_ref = replace(
            overwrite_col,
            name=target_col_name or overwrite_col.name,
            ipc_path=sidecar_path,
            physical_name=physical_name,
            dtype=_arrow_to_polars(target_arrow_type),
            is_date=False,
        )
        new_cols = tuple(
            new_ref if c.col_id == overwrite_col.col_id else c for c in snapshot.columns
        )
    else:
        if inserted_updates:
            cur_overlay = cur_overlay.with_edits({target_col_id: inserted_updates})
        new_ref = ColumnRef(
            col_id=target_col_id,
            name=target_col_name,
            ipc_path=sidecar_path,
            physical_name=physical_name,
            dtype=_arrow_to_polars(target_arrow_type),
        )
        new_cols = (*snapshot.columns, new_ref)

    progress(100, t("engine.formulas.done", name=new_ref.name))
    return new_cols, cur_overlay
