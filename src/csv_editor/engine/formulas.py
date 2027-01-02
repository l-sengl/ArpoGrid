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

import math
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, ROUND_UP, Decimal, InvalidOperation, localcontext
from typing import Any, Literal

import numpy as np
import polars as pl

from csv_editor.engine._arrow_utils import (
    arrow_to_polars_type,
    infer_arrow_type_from_sample,
)
from csv_editor.engine._calc_compiler import (
    CompiledFormula as CompiledFormula,
)
from csv_editor.engine._calc_compiler import (
    FormulaCompiler as _BaseFormulaCompiler,
)
from csv_editor.engine._calc_compiler import (
    validate_column_formula_row_semantics as validate_column_formula_row_semantics,
)
from csv_editor.engine._expression_ops import (
    SAFE_DATETIME_NAMESPACE as SAFE_DATETIME_NAMESPACE,
)
from csv_editor.engine._expression_ops import (
    SAFE_MATH_NAMESPACE as SAFE_MATH_NAMESPACE,
)
from csv_editor.engine._expression_ops import (
    SAFE_PYTHON_BUILTINS as SAFE_PYTHON_BUILTINS,
)
from csv_editor.engine._expression_ops import (
    SAFE_RE_NAMESPACE as SAFE_RE_NAMESPACE,
)
from csv_editor.engine._expression_ops import (
    FrozenNamespace,
    analyze_python_expr_columns,
    build_polars_expr_from_text,
    compile_safe_python_expr,
    eval_batch_polars_expr,
    eval_batch_polars_series,
    eval_python_batch,
    extract_fallback_cell_refs,
    make_safe_polars_namespace,
    mix_visible_series_polars,
    normalize_scalar,
    validate_safe_expr_ast,
    values_to_arrow_array,
)
from csv_editor.engine._expression_ops import (
    apply_expression_column_op as _apply_expression_column_impl,
)
from csv_editor.engine._expression_ops import (
    preview_expression_detailed_op as _preview_expression_detailed_impl,
)
from csv_editor.engine._expression_ops import (
    preview_expression_op as _preview_expression_impl,
)
from csv_editor.engine._formula_agg import (
    CondAggKind,
    build_conditional_agg_lookup,
    eval_conditional_agg_streaming,
    has_unescaped_wildcards,
    search_calc_wildcard,
    unescape_calc_wildcards,
)
from csv_editor.engine._formula_dates import eval_date_func_scalar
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
    error_detail_for_code,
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
    read_row_ids_slice_numpy,
)
from csv_editor.engine.numbers import (
    build_parse_float_expr,
    parse_number_scalar,
)
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    CancelToken,
    ColumnRef,
    ExpressionErrorPolicy,
    ExpressionMode,
    ExpressionRunStats,
    ProgressCallback,
    TableSnapshot,
    noop_progress,
)
from csv_editor.i18n import t

# Canonical English Calc function names (German aliases mapped here).
# NOTE: REPLACE/ERSETZEN (position-based, 1-indexed) and SUBSTITUTE/WECHSELN
# (search-text-based) are strictly separated as in LibreOffice Calc.
FUNC_ALIASES: dict[str, str] = {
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
_FUNC_ALIASES = FUNC_ALIASES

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


_error_detail_for_code = error_detail_for_code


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
    if digits > 15 or (digits >= 0 and abs(val) >= float(1 << 53)):
        return 0.0 if val == 0.0 else val
    if digits < -308:
        return 0.0
    try:
        dec = Decimal(str(val))
        quant = Decimal(f"1E{-digits}")
        with localcontext() as ctx:
            ctx.prec = 400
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
    if digits > 15 or (digits >= 0 and abs(val) >= float(1 << 53)):
        return val
    if digits < -308:
        return 0.0
    try:
        dec = Decimal(str(val))
        quant = Decimal(f"1E{-digits}")
        with localcontext() as ctx:
            ctx.prec = 400
            rounded = float(dec.quantize(quant, rounding=ROUND_UP if mode == "up" else ROUND_DOWN))
    except (InvalidOperation, ValueError, OverflowError) as exc:
        raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num")) from exc
    if not math.isfinite(rounded):
        raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
    return 0.0 if rounded == 0.0 else rounded


def _calc_trim(text: str) -> str:
    """LibreOffice Calc TRIM / GLÄTTEN: strip outer spaces & collapse internal space runs."""
    return _SPACES_RE.sub(" ", text.strip(" "))


_normalize_scalar = normalize_scalar


_EXPLICIT_STR_FUNCS: frozenset[str] = frozenset(
    {
        "LEFT",
        "RIGHT",
        "MID",
        "TRIM",
        "UPPER",
        "LOWER",
        "CONCAT",
        "REPLACE",
        "SUBSTITUTE",
        "TEXTJOIN",
        "DATE",
        "TODAY",
        "NOW",
    }
)


def _is_explicit_str_node(node: CalcNode) -> bool:
    """Return True for AST nodes guaranteed to produce explicit text (matching compiler `str`)."""
    if isinstance(node, StringNode):
        return True
    if isinstance(node, BinOpNode) and node.op == "&":
        return True
    if isinstance(node, FuncCallNode):
        canon = _FUNC_ALIASES.get(node.name.upper())
        if canon in _EXPLICIT_STR_FUNCS:
            return True
    return False


def _compare_calc_values(
    op: str,
    left_val: Any,
    right_val: Any,
    *,
    left_is_str: bool = False,
    right_is_str: bool = False,
) -> bool:
    """LibreOffice Calc comparison semantics shared with `FormulaCompiler`."""
    _check_error(left_val)
    _check_error(right_val)

    if isinstance(left_val, bool) and isinstance(right_val, bool):
        a: Any = left_val
        b: Any = right_val
    elif left_is_str and right_is_str:
        a, b = _to_text(left_val), _to_text(right_val)
    elif (
        left_is_str
        and isinstance(right_val, (int, float))
        and not isinstance(right_val, bool)
    ) or (
        right_is_str
        and isinstance(left_val, (int, float))
        and not isinstance(left_val, bool)
    ):
        # Calc/Excel: explicit text values and numbers are never equal; ordering is number < text.
        if op == "=":
            return False
        if op == "<>":
            return True
        if op in ("<", "<="):
            return not left_is_str
        if op in (">", ">="):
            return left_is_str
        raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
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
    *,
    cancel: CancelToken | None = None,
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
        if cancel is not None:
            cancel.raise_if_cancelled()
        take = min(BATCH_SIZE, r_end - pos)
        pids: Sequence[int] | np.ndarray = (
            read_row_ids_slice_numpy(row_ids_path, pos, take, temp_store, use_cache=False)
            if row_ids_path is not None
            else range(pos, pos + take)
        )
        df = read_columns_as_polars_frame(cols, pids, temp_store, overlay=overlay, use_cache=False)
        if len(cols) == 1:
            yield from df[cols[0].col_id].to_list()
        else:
            col_lists = [df[c.col_id].to_list() for c in cols]
            for r_i in range(len(df)):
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
    *,
    cancel: CancelToken | None = None,
) -> float | int:
    """Vectorized streaming `SUM`/`AVG`/`MIN`/`MAX`/`COUNT`/`COUNTA` over large ranges."""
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
        if cancel is not None:
            cancel.raise_if_cancelled()
        take = min(BATCH_SIZE, r_end - pos)
        pids: Sequence[int] | np.ndarray = (
            read_row_ids_slice_numpy(row_ids_path, pos, take, temp_store, use_cache=False)
            if row_ids_path is not None
            else range(pos, pos + take)
        )
        df = read_columns_as_polars_frame(cols, pids, temp_store, overlay=overlay, use_cache=False)
        if len(df) == 0:
            pos += take
            continue

        if func_name == "COUNTA":
            ne_exprs: list[pl.Expr] = []
            for idx_c, col in enumerate(cols):
                dt = df.schema[col.col_id]
                if dt.is_numeric() or dt == pl.Boolean:
                    ne_exprs.append(pl.col(col.col_id).is_not_null().sum().alias(f"__ne_{idx_c}"))
                else:
                    s_col = pl.col(col.col_id).cast(pl.String, strict=False)
                    ne_exprs.append(
                        (pl.col(col.col_id).is_not_null() & (s_col != ""))
                        .sum()
                        .alias(f"__ne_{idx_c}")
                    )
            row = df.lazy().select(ne_exprs).collect().row(0)
            non_empty_count += sum(int(v or 0) for v in row)
            pos += take
            continue

        # Propagate Calc error strings for SUM / AVG / MIN / MAX (COUNT ignores error cells)
        if func_name != "COUNT":
            for col in cols:
                dt = df.schema[col.col_id]
                if not dt.is_numeric() and dt != pl.Boolean:
                    s_col_series = df[col.col_id].cast(pl.String, strict=False)
                    err_mask = s_col_series.is_in(_CALC_ERROR_LIST)
                    if bool(err_mask.any()):
                        first_err = str(s_col_series.filter(err_mask)[0])
                        raise CalcError(first_err, _error_detail_for_code(first_err))

        staged_num_exprs: list[pl.Expr] = []
        agg_exprs: list[pl.Expr] = []
        active_col_indices: list[int] = []
        for idx_c, col in enumerate(cols):
            dt = df.schema[col.col_id]
            if dt == pl.Boolean:
                continue
            alias = f"__n_{idx_c}"
            if dt.is_numeric():
                f_e = pl.col(col.col_id).cast(pl.Float64, strict=False)
                staged_num_exprs.append(
                    pl.when(f_e.is_finite()).then(f_e).otherwise(None).alias(alias)
                )
            else:
                staged_num_exprs.append(build_parse_float_expr(pl.col(col.col_id)).alias(alias))
            active_col_indices.append(idx_c)
            n_col = pl.col(alias)
            if func_name == "COUNT":
                agg_exprs.append(n_col.is_not_null().sum().alias(f"__c_{idx_c}"))
            elif func_name == "SUM":
                agg_exprs.append(n_col.sum().alias(f"__s_{idx_c}"))
            elif func_name == "AVG":
                agg_exprs.append(n_col.sum().alias(f"__s_{idx_c}"))
                agg_exprs.append(n_col.is_not_null().sum().alias(f"__c_{idx_c}"))
            elif func_name == "MIN":
                agg_exprs.append(n_col.min().alias(f"__min_{idx_c}"))
                agg_exprs.append(n_col.is_not_null().sum().alias(f"__c_{idx_c}"))
            elif func_name == "MAX":
                agg_exprs.append(n_col.max().alias(f"__max_{idx_c}"))
                agg_exprs.append(n_col.is_not_null().sum().alias(f"__c_{idx_c}"))

        if active_col_indices:
            res_row = (
                df.lazy().select(staged_num_exprs).select(agg_exprs).collect().row(0)
            )
            if func_name == "COUNT":
                num_count += sum(int(v or 0) for v in res_row)
            elif func_name == "SUM":
                for v in res_row:
                    if v is not None:
                        total_sum += float(v)
            elif func_name == "AVG":
                for k in range(len(active_col_indices)):
                    sv = res_row[2 * k]
                    cv = int(res_row[2 * k + 1] or 0)
                    if sv is not None:
                        total_sum += float(sv)
                    num_count += cv
            elif func_name == "MIN":
                for k in range(len(active_col_indices)):
                    mv = res_row[2 * k]
                    cv = int(res_row[2 * k + 1] or 0)
                    num_count += cv
                    if mv is not None:
                        fmv = float(mv)
                        if min_v is None or fmv < min_v:
                            min_v = fmv
            elif func_name == "MAX":
                for k in range(len(active_col_indices)):
                    mv = res_row[2 * k]
                    cv = int(res_row[2 * k + 1] or 0)
                    num_count += cv
                    if mv is not None:
                        fmv = float(mv)
                        if max_v is None or fmv > max_v:
                            max_v = fmv

        pos += take

    if func_name == "COUNTA":
        return non_empty_count
    if func_name == "COUNT":
        return num_count
    if func_name == "SUM":
        if not math.isfinite(total_sum):
            raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
        return _normalize_scalar(total_sum)
    if num_count == 0:
        if func_name == "AVG":
            raise CalcError(ERR_DIV0, t("engine.formulas.err_div_zero"))
        return 0
    if func_name == "AVG":
        avg_val = total_sum / num_count
        if not math.isfinite(avg_val):
            raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
        return _normalize_scalar(avg_val)
    if func_name == "MIN":
        if min_v is not None and not math.isfinite(min_v):
            raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
        return _normalize_scalar(min_v)
    if func_name == "MAX":
        if max_v is not None and not math.isfinite(max_v):
            raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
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
    *,
    _cell_reader: Callable[[int, int], Any] | None = None,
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
            if _cell_reader is not None:
                return _cell_reader(c_idx, r_idx)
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
                return _compare_calc_values(
                    node.op,
                    left,
                    right,
                    left_is_str=_is_explicit_str_node(node.left),
                    right_is_str=_is_explicit_str_node(node.right),
                )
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
                elif canon == "COUNTA":
                    try:
                        raw_args.append(_eval(arg))
                    except CalcError as exc:
                        raw_args.append(exc.code)
                    is_literal_arg.append(isinstance(arg, (StringNode, NumberNode, BoolNode)))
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
    *,
    _cell_reader: Callable[[int, int], Any] | None = None,
) -> Any:
    """Evaluate a Calc formula (`=...`) against `snapshot` + `overlay`."""
    val, _err_detail = diagnose_calc_formula(
        formula=formula,
        snapshot=snapshot,
        overlay=overlay,
        temp_store=temp_store,
        row_shift=row_shift,
        col_shift=col_shift,
        _cell_reader=_cell_reader,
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
            if not math.isfinite(total_sum):
                raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
            return total_sum
        if num_count == 0:
            if canon == "AVG":
                raise CalcError(ERR_DIV0, t("engine.formulas.err_div_zero"))
            return 0
        if canon == "AVG":
            avg_v = total_sum / num_count
            if not math.isfinite(avg_v):
                raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
            return avg_v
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
# Public Shared Helpers & Stable Facade Re-Exports (Phase 48b)
# ---------------------------------------------------------------------------

validate_range_ref = _validate_range_ref
aggregate_range = _aggregate_range
read_single_cell = _read_single_cell


class FormulaCompiler(_BaseFormulaCompiler):
    """Facade `FormulaCompiler` bound to `formulas` module hooks for monkeypatch parity."""

    def __init__(
        self,
        snapshot: TableSnapshot,
        overlay: EditOverlay,
        temp_store: TempStore,
    ) -> None:
        super().__init__(
            snapshot,
            overlay,
            temp_store,
            func_aliases=FUNC_ALIASES,
            range_ref_cls=RangeRef,
            validate_range_ref_fn=lambda *a, **kw: _validate_range_ref(*a, **kw),
            aggregate_range_fn=lambda *a, **kw: _aggregate_range(*a, **kw),
            read_single_cell_fn=lambda *a, **kw: _read_single_cell(*a, **kw),
            build_cond_agg_lookup_fn=lambda *a, **kw: build_conditional_agg_lookup(*a, **kw),
            eval_batch_series_fn=eval_batch_polars_series,
        )


def preview_expression_op(
    snapshot: TableSnapshot,
    expr_text: str,
    mode: ExpressionMode,
    source_col_id: str | None,
    sample_rows: int,
    overlay: EditOverlay,
    temp_store: TempStore,
    *,
    cancel: CancelToken | None = None,
    error_policy: ExpressionErrorPolicy = "null",
) -> list[tuple[Any, Any]]:
    """Evaluate `expr_text` on the first `sample_rows` visible rows -> `[(before, after), ...]`."""
    return _preview_expression_impl(
        snapshot,
        expr_text,
        mode,
        source_col_id,
        sample_rows,
        overlay,
        temp_store,
        cancel=cancel,
        error_policy=error_policy,
        compiler_cls=FormulaCompiler,
        validate_syntax_fn=validate_calc_formula_syntax,
        evaluate_calc_fn=evaluate_calc_formula,
    )


def preview_expression_detailed_op(
    snapshot: TableSnapshot,
    expr_text: str,
    mode: ExpressionMode,
    source_col_id: str | None,
    sample_rows: int,
    overlay: EditOverlay,
    temp_store: TempStore,
    *,
    cancel: CancelToken | None = None,
    error_policy: ExpressionErrorPolicy = "null",
) -> Any:
    """Evaluate first `sample_rows` visible rows with referenced input columns & row errors."""
    return _preview_expression_detailed_impl(
        snapshot,
        expr_text,
        mode,
        source_col_id,
        sample_rows,
        overlay,
        temp_store,
        cancel=cancel,
        error_policy=error_policy,
        compiler_cls=FormulaCompiler,
        validate_syntax_fn=validate_calc_formula_syntax,
        evaluate_calc_fn=evaluate_calc_formula,
    )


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
    *,
    error_policy: ExpressionErrorPolicy = "null",
    stats_out: list[ExpressionRunStats] | None = None,
) -> tuple[tuple[ColumnRef, ...], EditOverlay]:
    """Compute a new or overwritten column in 65k-row batches into a new sidecar Arrow file."""
    return _apply_expression_column_impl(
        snapshot,
        target_col_name,
        overwrite_col_id,
        expr_text,
        mode,
        only_visible,
        overlay,
        temp_store,
        cancel=cancel,
        progress=progress,
        error_policy=error_policy,
        stats_out=stats_out,
        compiler_cls=FormulaCompiler,
        evaluate_calc_fn=evaluate_calc_formula,
        read_single_cell_fn=read_single_cell,
    )


# Backwards-compatible aliases for all symbols historically exported by `formulas.py`.
_FrozenNamespace = FrozenNamespace
_make_safe_polars_namespace = make_safe_polars_namespace
_validate_safe_expr_ast = validate_safe_expr_ast
_compile_safe_python_expr = compile_safe_python_expr
_build_polars_expr_from_text = build_polars_expr_from_text
_analyze_python_expr_columns = analyze_python_expr_columns
_eval_python_batch = eval_python_batch
_eval_batch_polars_expr = eval_batch_polars_expr
_infer_arrow_type_from_sample = infer_arrow_type_from_sample
_arrow_to_polars = arrow_to_polars_type
_values_to_arrow_array = values_to_arrow_array
_mix_visible_series_polars = mix_visible_series_polars
_extract_fallback_cell_refs = extract_fallback_cell_refs
