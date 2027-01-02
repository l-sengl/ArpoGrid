"""Vectorized Polars `pl.Expr` compiler for row-wise LibreOffice Calc formulas.

Extracted from `formulas.py` in Phase 48b and decomposed into focused domain helpers:
- Staging & type-coercion helpers
- Cell reference, unary, and binary expression compilation
- Logic & inspection functions (`IF`, `IFERROR`, `IFS`, `AND`, `OR`, `NOT`, `IS*`)
- Math & commercial rounding functions (`ROUND`, `ROUNDUP`, `ROUNDDOWN`, `ABS`, `INT`, `MOD`)
- Text functions (`LEFT`, `RIGHT`, `MID`, `LEN`, `TRIM`, `UPPER`, `LOWER`, `CONCAT`,
  `REPLACE`, `SUBSTITUTE`, `FIND`, `SEARCH`, `TEXTJOIN`)
- Date functions (`TODAY`, `NOW`, `YEAR`, `MONTH`, `DAY`, `WEEKDAY`, `WEEKNUM`,
  `ISOWEEKNUM`, `DATE`, `DAYS`)
- Aggregates & conditional lookups (`SUM`/`AVG`/`MIN`/`MAX`/`COUNT`/`COUNTA`,
  `COUNTIF`/`SUMIF`/`AVERAGEIF`)

No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

import datetime
import math
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext
from typing import Any, Literal

import numpy as np
import polars as pl

from csv_editor.engine._formula_agg import (
    CondAggKind,
    ConditionalAggLookup,
    build_canonical_match_key_expr,
    build_conditional_agg_lookup,
    eval_conditional_agg_streaming,
    has_unescaped_wildcards,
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
from csv_editor.engine.numbers import build_parse_float_expr, parse_number_scalar
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import CancelToken, ColumnRef, TableSnapshot, excel_col_name
from csv_editor.i18n import t

_CALC_ERROR_LIST: tuple[str, ...] = tuple(sorted(CALC_ERROR_CODES))
_INT_SAFE_LIMIT: float = float(1 << 53)

# Hard AST complexity guards to prevent exponential Polars expression growth / OOM.
_MAX_AST_NODES: int = 2_000
_MAX_PRECOMPUTE_COLS: int = 256
_MAX_EXPR_STR_BYTES: int = 200_000

# Bounded FIFO registry of staged `__fpc_*` expressions for legacy callers that invoke
# `eval_batch_polars_expr(compiled.expr, ...)` without forwarding `precompute=compiled.precompute`.
_MAX_RECENT_STAGED: int = 8_192
_RECENT_STAGED_LOCK = threading.Lock()
_RECENT_STAGED_EXPRS: dict[str, pl.Expr] = {}


def lookup_staged_precompute_expr(alias: str) -> pl.Expr | None:
    """Resolve a recently staged `__fpc_*` alias for legacy callers omitting `precompute`."""
    with _RECENT_STAGED_LOCK:
        return _RECENT_STAGED_EXPRS.get(alias)


class _ASTBudgetExceeded(Exception):
    """Internal signal to abort vector compilation and fall back to scalar evaluation."""

_LOGIC_FUNCS: frozenset[str] = frozenset(
    {"IF", "IFERROR", "IFS", "AND", "OR", "NOT", "ISBLANK", "ISNUMBER", "ISERROR"}
)
_MATH_FUNCS: frozenset[str] = frozenset(
    {"ROUND", "ROUNDUP", "ROUNDDOWN", "ABS", "INT", "MOD"}
)
_TEXT_FUNCS: frozenset[str] = frozenset(
    {
        "LEFT",
        "RIGHT",
        "MID",
        "LEN",
        "TRIM",
        "UPPER",
        "LOWER",
        "CONCAT",
        "REPLACE",
        "SUBSTITUTE",
        "FIND",
        "SEARCH",
        "TEXTJOIN",
    }
)
_DATE_COMPILE_FUNCS: frozenset[str] = frozenset(
    {
        "TODAY",
        "NOW",
        "YEAR",
        "MONTH",
        "DAY",
        "ISOWEEKNUM",
        "WEEKNUM",
        "WEEKDAY",
        "DATE",
        "DAYS",
    }
)
_AGG_FUNCS: frozenset[str] = frozenset({"SUM", "AVG", "MIN", "MAX", "COUNT", "COUNTA"})
_COND_AGG_FUNCS: frozenset[str] = frozenset({"COUNTIF", "SUMIF", "AVERAGEIF"})

_NodeKind = Literal["num", "str", "bool", "any"]


@dataclass(frozen=True, slots=True)
class _CompiledNode:
    val: pl.Expr
    err: pl.Expr | None
    kind: _NodeKind
    source_col_id: str | None = None


@dataclass(frozen=True, slots=True)
class CompiledFormula:
    """Result of compiling a relative Calc formula into a vectorized Polars expression."""

    expr: pl.Expr
    referenced_col_ids: tuple[str, ...]
    err_expr: pl.Expr | None = None
    normalize_int: bool = False
    precompute: tuple[pl.Expr, ...] = ()
    date_precompute: tuple[tuple[str, str, str], ...] = ()
    cond_agg_lookups: tuple[ConditionalAggLookup, ...] = ()
    result_kind: _NodeKind = "any"
    is_integer_expr: bool = False

    def close(self) -> None:
        """Deterministically release any OOC scratch files owned by conditional aggregates."""
        for lk in self.cond_agg_lookups:
            lk.close()


_INT_RESULT_FUNCS: frozenset[str] = frozenset(
    {
        "COUNT",
        "COUNTA",
        "COUNTIF",
        "LEN",
        "INT",
        "YEAR",
        "MONTH",
        "DAY",
        "WEEKDAY",
        "WEEKNUM",
        "ISOWEEKNUM",
        "DAYS",
        "FIND",
        "SEARCH",
    }
)


def _format_cell_ref_label(node: CellRefNode) -> str:
    c_prefix = "$" if node.abs_col else ""
    r_prefix = "$" if node.abs_row else ""
    col_str = excel_col_name(node.col_idx) if node.col_idx >= 0 else "?"
    return f"{c_prefix}{col_str}{r_prefix}{node.row_idx + 1}"


def _format_range_ref_label(node: RangeRefNode) -> str:
    col1 = excel_col_name(node.start_col) if node.start_col >= 0 else "?"
    col2 = excel_col_name(node.end_col) if node.end_col >= 0 else "?"
    c1 = f"{'$' if node.abs_c1 else ''}{col1}"
    c2 = f"{'$' if node.abs_c2 else ''}{col2}"
    if node.start_row is None and node.end_row is None:
        return f"{c1}:{c2}"
    r1 = f"{'$' if node.abs_r1 else ''}{node.start_row + 1}" if node.start_row is not None else ""
    r2 = f"{'$' if node.abs_r2 else ''}{node.end_row + 1}" if node.end_row is not None else ""
    return f"{c1}{r1}:{c2}{r2}"


def validate_column_formula_row_semantics(formula: str) -> int:
    """Enforce strict per-row semantics for column formulas BEFORE `try_compile`.

    Rejects:
    - Cross-row relative cell references (e.g. `=A2 - A1`, `=A2 + SUM(B1:D1)`).
    - Multi-row relative or mixed-absolute ranges (e.g. `=SUM(A1:A5)`, `=SUM(A$1:A1)`,
      `=COUNTIF(A1:A100; A1)`).

    Allows:
    - Single-row relative cell and horizontal range references (e.g. `=A5 * 1,19`,
      `=SUM(B1:D1)`).
    - Whole-column (`$A:$A`, `A:A`) and fully absolute row ranges (`$A$1:$A$100`) and
      absolute cell references (`$A$1`).

    Returns the single relative 0-based row index referenced by the formula (or `0` if
    there are no relative row references) so scalar fallback aligns without row offset.
    Raises `ValueError` with a localized message on violation.
    """
    try:
        tree = parse_calc_formula(formula)
    except CalcError as exc:
        raise ValueError(exc.detail or exc.code) from exc

    rel_row_idx: int | None = None
    rel_row_label: str = ""

    def _walk(node: CalcNode) -> None:
        nonlocal rel_row_idx, rel_row_label
        if isinstance(node, CellRefNode):
            if not node.abs_row:
                lbl = _format_cell_ref_label(node)
                if rel_row_idx is None:
                    rel_row_idx = node.row_idx
                    rel_row_label = lbl
                elif node.row_idx != rel_row_idx:
                    raise ValueError(
                        t(
                            "engine.formulas.err_cross_row_ref",
                            ref_a=rel_row_label,
                            ref_b=lbl,
                        )
                    )
        elif isinstance(node, RangeRefNode):
            if node.start_row is None and node.end_row is None:
                return
            if node.abs_r1 and node.abs_r2:
                return
            if (
                node.start_row is not None
                and node.end_row is not None
                and not node.abs_r1
                and not node.abs_r2
                and node.start_row == node.end_row
            ):
                lbl = _format_range_ref_label(node)
                if rel_row_idx is None:
                    rel_row_idx = node.start_row
                    rel_row_label = lbl
                elif node.start_row != rel_row_idx:
                    raise ValueError(
                        t(
                            "engine.formulas.err_cross_row_ref",
                            ref_a=rel_row_label,
                            ref_b=lbl,
                        )
                    )
                return
            raise ValueError(
                t(
                    "engine.formulas.err_cross_row_range",
                    ref=_format_range_ref_label(node),
                )
            )
        elif isinstance(node, UnaryOpNode):
            _walk(node.operand)
        elif isinstance(node, BinOpNode):
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, FuncCallNode):
            for arg in node.args:
                _walk(arg)

    _walk(tree)
    return rel_row_idx if rel_row_idx is not None else 0


def formula_has_range_ref(formula: str) -> bool:
    """Return True if `formula` contains any `RangeRefNode` (e.g. `$A:$A`, `B1:D1`)."""
    try:
        tree = parse_calc_formula(formula)
    except CalcError:
        return False

    def _has_range(node: CalcNode) -> bool:
        if isinstance(node, RangeRefNode):
            return True
        if isinstance(node, UnaryOpNode):
            return _has_range(node.operand)
        if isinstance(node, BinOpNode):
            return _has_range(node.left) or _has_range(node.right)
        if isinstance(node, FuncCallNode):
            return any(_has_range(a) for a in node.args)
        return False

    return _has_range(tree)


def _ast_is_guaranteed_int_expr(
    node: CalcNode,
    columns: Sequence[ColumnRef],
    func_aliases: Mapping[str, str],
) -> bool:
    """Return True if a numeric Calc AST always produces integer values (safe for Int64)."""
    if isinstance(node, NumberNode):
        return isinstance(node.value, int) and not isinstance(node.value, bool)
    if isinstance(node, CellRefNode):
        if 0 <= node.col_idx < len(columns):
            return bool(columns[node.col_idx].dtype.is_integer())
        return False
    if isinstance(node, UnaryOpNode):
        if node.op in ("+", "-"):
            return _ast_is_guaranteed_int_expr(node.operand, columns, func_aliases)
        return False
    if isinstance(node, BinOpNode):
        if node.op in ("+", "-", "*"):
            return _ast_is_guaranteed_int_expr(
                node.left, columns, func_aliases
            ) and _ast_is_guaranteed_int_expr(node.right, columns, func_aliases)
        return False
    if isinstance(node, FuncCallNode):
        canon = func_aliases.get(node.name.upper())
        if canon in _INT_RESULT_FUNCS:
            return True
        if canon == "ABS" and len(node.args) == 1:
            return _ast_is_guaranteed_int_expr(node.args[0], columns, func_aliases)
        if canon == "IFERROR" and len(node.args) == 2:
            return _ast_is_guaranteed_int_expr(
                node.args[0], columns, func_aliases
            ) and _ast_is_guaranteed_int_expr(node.args[1], columns, func_aliases)
        if canon == "IF" and len(node.args) == 3:
            return _ast_is_guaranteed_int_expr(
                node.args[1], columns, func_aliases
            ) and _ast_is_guaranteed_int_expr(node.args[2], columns, func_aliases)
    return False


def _round_decimal_half_up_series(s: pl.Series, digits: int) -> pl.Series:
    """Fast Rust `round()` with exact `Decimal(str(x))` `ROUND_HALF_UP` at midpoint ties."""
    base = s.round(digits, mode="half_away_from_zero")
    if s.len() == 0 or s.null_count() == s.len():
        return base
    arr = s.cast(pl.Float64, strict=False).to_numpy(writable=False)
    scale = 10.0**digits
    with np.errstate(over="ignore", invalid="ignore"):
        abs_arr = np.abs(arr)
        near_half = (
            np.isfinite(arr)
            & (abs_arr < float(1 << 53))
            & ((abs_arr * scale) < 1e14)
            & (np.abs(((abs_arr * scale) % 1.0) - 0.5) < 1e-11)
        )
    hit_idxs = np.flatnonzero(near_half)
    if hit_idxs.size == 0:
        return base
    out = base.cast(pl.Float64, strict=False).to_numpy(writable=True).copy()
    quant = Decimal(f"1E{-digits}")
    with localcontext() as ctx:
        ctx.prec = 400
        for idx in hit_idxs:
            try:
                val = Decimal(str(float(arr[idx])))
                out[idx] = float(val.quantize(quant, rounding=ROUND_HALF_UP))
            except (InvalidOperation, ValueError, OverflowError):
                pass
    return pl.Series(s.name, out, dtype=pl.Float64)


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


def _parse_calc_float_local(val: Any) -> float | None:
    parsed = parse_number_scalar(val)
    if parsed is None:
        return None
    f = float(parsed)
    return f if math.isfinite(f) else None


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


def _is_fully_absolute_range(rnode: RangeRefNode) -> bool:
    if rnode.start_row is None and rnode.end_row is None:
        return True
    return rnode.abs_r1 and rnode.abs_r2


def _ast_has_relative_ref(ast_node: CalcNode) -> bool:
    if isinstance(ast_node, CellRefNode):
        return not ast_node.abs_row
    if isinstance(ast_node, RangeRefNode):
        return not _is_fully_absolute_range(ast_node)
    if isinstance(ast_node, UnaryOpNode):
        return _ast_has_relative_ref(ast_node.operand)
    if isinstance(ast_node, BinOpNode):
        return _ast_has_relative_ref(ast_node.left) or _ast_has_relative_ref(ast_node.right)
    if isinstance(ast_node, FuncCallNode):
        return any(_ast_has_relative_ref(a) for a in ast_node.args)
    return False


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


class _CompileSession:
    """Per-formula compilation state and domain-grouped AST->Polars compilers."""

    def __init__(
        self,
        snapshot: TableSnapshot,
        overlay: EditOverlay,
        temp_store: TempStore,
        *,
        source_row: int | None,
        allow_string_coercion: bool,
        cancel: CancelToken | None,
        max_cond_agg_ram_bytes: int | None,
        preview_pids: Sequence[int] | None,
        func_aliases: Mapping[str, str],
        range_ref_cls: type[Any],
        validate_range_ref_fn: Callable[..., tuple[tuple[ColumnRef, ...], int, int]],
        aggregate_range_fn: Callable[..., float | int],
        read_single_cell_fn: Callable[..., Any],
        build_cond_agg_lookup_fn: Callable[..., ConditionalAggLookup],
        eval_batch_series_fn: Callable[..., pl.Series | list[Any]],
    ) -> None:
        self._snapshot = snapshot
        self._overlay = overlay
        self._temp_store = temp_store
        self._source_row = source_row
        self._allow_string_coercion = allow_string_coercion
        self._cancel = cancel
        self._max_cond_agg_ram_bytes = max_cond_agg_ram_bytes
        self._preview_pids = preview_pids

        self._func_aliases = func_aliases
        self._range_ref_cls = range_ref_cls
        self._validate_range_ref = validate_range_ref_fn
        self._aggregate_range = aggregate_range_fn
        self._read_single_cell = read_single_cell_fn
        self._build_cond_agg_lookup = build_cond_agg_lookup_fn
        self._eval_batch_series = eval_batch_series_fn

        self.referenced: list[str] = []
        self._seen_cols: set[str] = set()
        self._col_dtypes = {c.col_id: c.dtype for c in snapshot.columns}

        # Precompute staging: each referenced string column is parsed at most once per batch
        self.precompute_exprs: list[pl.Expr] = []
        self._staged_aliases: dict[str, pl.Expr] = {}
        self._sid: str = uuid.uuid4().hex[:6]
        self._tmp_counter: int = 0
        self._ast_nodes_visited: int = 0
        self.date_precompute_specs: list[tuple[str, str, str]] = []
        self._staged_date_aliases: set[str] = set()
        self.cond_agg_lookups: list[ConditionalAggLookup] = []
        self._range_agg_cache: dict[
            tuple[str, int, int, int | None, int | None], tuple[float | None, str | None]
        ] = {}
        self._abs_cell_cache: dict[tuple[int, int], tuple[Any, str | None]] = {}

    # ------------------------------------------------------------------
    # Staging & Type Coercion Helpers
    # ------------------------------------------------------------------

    def _stage(self, alias: str, expr: pl.Expr) -> pl.Expr:
        existing = self._staged_aliases.get(alias)
        if existing is not None:
            return existing
        if len(self.precompute_exprs) >= _MAX_PRECOMPUTE_COLS:
            raise _ASTBudgetExceeded("precompute column budget exceeded")
        aliased = expr.alias(alias)
        self.precompute_exprs.append(aliased)
        with _RECENT_STAGED_LOCK:
            _RECENT_STAGED_EXPRS[alias] = aliased
            if len(_RECENT_STAGED_EXPRS) > _MAX_RECENT_STAGED:
                _RECENT_STAGED_EXPRS.pop(next(iter(_RECENT_STAGED_EXPRS)))
        ref = pl.col(alias)
        self._staged_aliases[alias] = ref
        return ref

    def _stage_tmp(self, expr: pl.Expr, prefix: str = "t") -> pl.Expr:
        """Stage any composite expression into a temporary precompute column (linear AST)."""
        if expr.meta.is_column():
            return expr
        if not expr.meta.root_names() and len(str(expr)) <= 64:
            return expr
        self._tmp_counter += 1
        return self._stage(f"__fpc_{prefix}_{self._sid}_{self._tmp_counter}", expr)

    def _stage_date_expr(self, cn: _CompiledNode) -> pl.Expr:
        if cn.source_col_id is not None:
            alias = f"__fpc_date_{cn.source_col_id}"
            if alias not in self._staged_date_aliases:
                self._staged_date_aliases.add(alias)
                self.date_precompute_specs.append((alias, cn.source_col_id, cn.kind))
                self._stage(
                    alias,
                    build_parse_calc_date_expr(
                        pl.col(cn.source_col_id), cn.kind, stage_fn=self._stage_tmp
                    ),
                )
            return pl.col(alias)
        staged_val = self._stage_tmp(cn.val, "dv")
        return self._stage_tmp(
            build_parse_calc_date_expr(staged_val, cn.kind, stage_fn=self._stage_tmp),
            "dt",
        )

    def _col_node(self, c_idx: int) -> _CompiledNode | None:
        if c_idx < 0 or c_idx >= len(self._snapshot.columns):
            return None
        col = self._snapshot.columns[c_idx]
        cid = col.col_id
        if cid not in self._seen_cols:
            self._seen_cols.add(cid)
            self.referenced.append(cid)
        dtype = self._col_dtypes[cid]
        col_ov = self._overlay.get(cid)
        if dtype.is_numeric():
            # Numeric Arrow columns may still contain string overlay edits (widened to String
            # in `_make_polars_series`), so keep `kind="any"` only if overlay has non-numeric
            # edits in this column; otherwise fast `kind="num"` with zero overhead!
            has_non_num_edit = col_ov is not None and any(
                isinstance(v, (str, bool)) for v in col_ov.values()
            )
            if not has_non_num_edit:
                return _CompiledNode(val=pl.col(cid), err=None, kind="num", source_col_id=cid)
        if dtype == pl.Boolean:
            has_non_bool_edit = col_ov is not None and any(
                not isinstance(v, bool) and v is not None for v in col_ov.values()
            )
            if not has_non_bool_edit:
                return _CompiledNode(val=pl.col(cid), err=None, kind="bool", source_col_id=cid)
        s = pl.col(cid).cast(pl.String, strict=False)
        cell_err = self._stage(
            f"__fpc_err_{cid}",
            pl.when(s.is_in(_CALC_ERROR_LIST)).then(s).otherwise(None),
        )
        return _CompiledNode(val=pl.col(cid), err=cell_err, kind="any", source_col_id=cid)

    def _is_empty_expr(self, cn: _CompiledNode) -> pl.Expr:
        v = self._stage_tmp(cn.val, "emp")
        if cn.kind in ("num", "bool"):
            return v.is_null()
        s = v.cast(pl.String, strict=False)
        return v.is_null() | (s == "")

    def _try_num_expr(self, cn: _CompiledNode) -> pl.Expr:
        if cn.kind == "num":
            return cn.val.cast(pl.Float64, strict=False)
        if cn.kind == "bool":
            return pl.lit(None, dtype=pl.Float64)
        if cn.source_col_id is not None:
            alias = f"__fpc_num_{cn.source_col_id}"
            if alias in self._staged_aliases:
                return self._staged_aliases[alias]
            return self._stage(
                alias,
                build_parse_float_expr(pl.col(cn.source_col_id), stage_fn=self._stage_tmp),
            )
        v = self._stage_tmp(cn.val, "nv")
        return self._stage_tmp(build_parse_float_expr(v, stage_fn=self._stage_tmp), "np")

    def _arith_num(self, cn: _CompiledNode) -> tuple[pl.Expr, pl.Expr | None]:
        if cn.kind == "num":
            return cn.val.cast(pl.Float64, strict=False).fill_null(0.0), cn.err
        if cn.kind == "bool":
            return cn.val.cast(pl.Float64, strict=False).fill_null(0.0), cn.err
        if cn.source_col_id is not None:
            cid = cn.source_col_id
            is_blank = self._stage(
                f"__fpc_blank_{cid}",
                pl.col(cid).is_null()
                | (
                    pl.col(cid)
                    .cast(pl.String, strict=False)
                    .str.strip_chars()
                    .str.len_chars()
                    == 0
                ),
            )
            num_alias = f"__fpc_num_{cid}"
            parsed = (
                self._staged_aliases[num_alias]
                if num_alias in self._staged_aliases
                else self._stage(
                    num_alias,
                    build_parse_float_expr(pl.col(cid), stage_fn=self._stage_tmp),
                )
            )
        else:
            v = self._stage_tmp(cn.val, "av")
            s = v.cast(pl.String, strict=False)
            is_blank = self._stage_tmp(
                v.is_null() | (s.str.strip_chars().str.len_chars() == 0), "ab"
            )
            parsed = self._stage_tmp(build_parse_float_expr(v, stage_fn=self._stage_tmp), "ap")
        num = pl.when(is_blank).then(0.0).otherwise(parsed)
        bad = pl.when((~is_blank) & parsed.is_null()).then(pl.lit(ERR_VALUE)).otherwise(None)
        return num, _coalesce_errs(cn.err, bad)

    def _bool_expr(self, cn: _CompiledNode) -> tuple[pl.Expr, pl.Expr | None]:
        if cn.kind == "bool":
            return cn.val.cast(pl.Boolean, strict=False).fill_null(False), cn.err
        if cn.kind == "num":
            f = cn.val.cast(pl.Float64, strict=False).fill_null(0.0)
            return f != 0.0, cn.err
        if cn.source_col_id is not None:
            cid = cn.source_col_id
            s = pl.col(cid).cast(pl.String, strict=False).str.strip_chars()
            is_blank = self._stage(
                f"__fpc_blank_{cid}",
                pl.col(cid).is_null() | (s.str.len_chars() == 0),
            )
            num_alias = f"__fpc_num_{cid}"
            parsed = (
                self._staged_aliases[num_alias]
                if num_alias in self._staged_aliases
                else self._stage(
                    num_alias,
                    build_parse_float_expr(pl.col(cid), stage_fn=self._stage_tmp),
                )
            )
        else:
            v = self._stage_tmp(cn.val, "bv")
            s = self._stage_tmp(v.cast(pl.String, strict=False).str.strip_chars(), "bs")
            is_blank = self._stage_tmp(v.is_null() | (s.str.len_chars() == 0), "bb")
            parsed = self._stage_tmp(build_parse_float_expr(v, stage_fn=self._stage_tmp), "bp")
        up = self._stage_tmp(s.str.to_uppercase(), "bu")
        is_true = self._stage_tmp(up.is_in(["TRUE", "WAHR"]), "bt")
        is_false = self._stage_tmp(up.is_in(["FALSE", "FALSCH"]), "bf")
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

    def _str_expr(self, cn: _CompiledNode) -> pl.Expr:
        if cn.kind == "str":
            return cn.val.cast(pl.String, strict=False).fill_null("")
        if cn.kind == "bool":
            b = self._stage_tmp(cn.val.cast(pl.Boolean, strict=False), "sb")
            return (
                pl.when(b.is_null())
                .then(pl.lit(""))
                .when(b)
                .then(pl.lit("TRUE"))
                .otherwise(pl.lit("FALSE"))
            )
        if cn.kind == "num":
            f = self._stage_tmp(cn.val.cast(pl.Float64, strict=False), "sn")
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

    def _branch_str_expr(self, cn: _CompiledNode) -> pl.Expr:
        """Format a branch value as nullable `pl.String` (preserving `None` as null)."""
        if cn.kind in ("str", "any"):
            return cn.val.cast(pl.String, strict=False)
        if cn.kind == "bool":
            b = self._stage_tmp(cn.val.cast(pl.Boolean, strict=False), "bsb")
            return (
                pl.when(b.is_null())
                .then(None)
                .when(b)
                .then(pl.lit("True"))
                .otherwise(pl.lit("False"))
            )
        f = self._stage_tmp(cn.val.cast(pl.Float64, strict=False), "bsn")
        is_int = (
            f.is_not_null()
            & f.is_finite()
            & (f == f.floor())
            & (f.abs() < _INT_SAFE_LIMIT)
        )
        return (
            pl.when(f.is_null())
            .then(None)
            .when(f == 0.0)
            .then(pl.lit("0"))
            .when(is_int)
            .then(f.cast(pl.Int64, strict=False).cast(pl.String))
            .otherwise(f.cast(pl.String, strict=False))
        )

    def _is_pure_string_col(self, col_id: str | None) -> bool:
        if col_id is None or self._col_dtypes.get(col_id) != pl.String:
            return False
        col_ov = self._overlay.get(col_id)
        if col_ov is not None and any(
            not isinstance(v, str) and v is not None for v in col_ov.values()
        ):
            return False
        return True

    def _unify_branch_kinds(self, nodes: Sequence[_CompiledNode]) -> _NodeKind | None:
        kinds = {n.kind for n in nodes}
        if len(kinds) == 1:
            return next(iter(kinds))
        if kinds == {"any", "str"} and all(
            self._is_pure_string_col(n.source_col_id) for n in nodes if n.kind == "any"
        ):
            return "str"
        if self._allow_string_coercion:
            return "str"
        return None

    def _expand_same_row_range(self, rnode: RangeRefNode) -> list[_CompiledNode] | None:
        if rnode.start_row is None or rnode.end_row is None:
            return None
        if rnode.abs_r1 or rnode.abs_r2:
            return None
        if rnode.start_row != rnode.end_row:
            return None
        if self._source_row is not None and rnode.start_row != self._source_row:
            return None
        lo = min(rnode.start_col, rnode.end_col)
        hi = max(rnode.start_col, rnode.end_col)
        if lo < 0 or hi >= len(self._snapshot.columns) or (hi - lo) > 64:
            return None
        nodes: list[_CompiledNode] = []
        for ci in range(lo, hi + 1):
            cn = self._col_node(ci)
            if cn is None:
                return None
            nodes.append(cn)
        return nodes

    # ------------------------------------------------------------------
    # Core AST Dispatch
    # ------------------------------------------------------------------

    def compile_node(self, node: CalcNode) -> _CompiledNode | None:
        self._ast_nodes_visited += 1
        if self._ast_nodes_visited > _MAX_AST_NODES:
            raise _ASTBudgetExceeded("AST node budget exceeded")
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
            return self._compile_cell_ref(node)
        if isinstance(node, RangeRefNode):
            return None
        if isinstance(node, UnaryOpNode):
            return self._compile_unary_op(node)
        if isinstance(node, BinOpNode):
            return self._compile_bin_op(node)
        if isinstance(node, FuncCallNode):
            return self._compile_func_call(node)
        return None

    def _compile_cell_ref(self, node: CellRefNode) -> _CompiledNode | None:
        if (
            node.col_idx < 0
            or node.col_idx >= len(self._snapshot.columns)
            or node.row_idx < 0
        ):
            return _err_node(ERR_REF, "num")
        if node.abs_row:
            key_cell = (node.col_idx, node.row_idx)
            cached_cell = self._abs_cell_cache.get(key_cell)
            if cached_cell is None:
                try:
                    scalar = self._read_single_cell(
                        node.col_idx,
                        node.row_idx,
                        self._snapshot,
                        self._overlay,
                        self._temp_store,
                    )
                    cached_cell = (scalar, None)
                except CalcError as exc:
                    cached_cell = (None, exc.code)
                self._abs_cell_cache[key_cell] = cached_cell
            if cached_cell[1] is not None:
                return _err_node(cached_cell[1], "num")
            return _compile_scalar_lit(cached_cell[0])
        if self._source_row is not None and node.row_idx != self._source_row:
            return None
        return self._col_node(node.col_idx)

    def _compile_unary_op(self, node: UnaryOpNode) -> _CompiledNode | None:
        inner = self.compile_node(node.operand)
        if inner is None:
            return None
        num, err = self._arith_num(inner)
        if node.op == "+":
            return _CompiledNode(val=num, err=err, kind="num")
        if node.op == "-":
            return _CompiledNode(val=-num, err=err, kind="num")
        if node.op == "%":
            return _CompiledNode(val=num / 100.0, err=err, kind="num")
        return None

    def _compile_bin_op(self, node: BinOpNode) -> _CompiledNode | None:
        left = self.compile_node(node.left)
        right = self.compile_node(node.right)
        if left is None or right is None:
            return None
        if node.op == "&":
            return _CompiledNode(
                val=pl.concat_str([self._str_expr(left), self._str_expr(right)]),
                err=_coalesce_errs(left.err, right.err),
                kind="str",
            )
        if node.op in ("=", "<>", "<", "<=", ">", ">="):
            err = _coalesce_errs(left.err, right.err)
            if left.kind == "bool" and right.kind == "bool":
                lb = self._stage_tmp(left.val.cast(pl.Boolean, strict=False), "clb")
                rb = self._stage_tmp(right.val.cast(pl.Boolean, strict=False), "crb")
                both_bool = lb.is_not_null() & rb.is_not_null()
                cmp_b = (
                    pl.when(both_bool)
                    .then(_apply_cmp(node.op, lb, rb))
                    .otherwise(_apply_cmp(node.op, self._str_expr(left), self._str_expr(right)))
                )
                return _CompiledNode(val=cmp_b, err=err, kind="bool")
            if left.kind == "num" and right.kind == "num":
                ln = left.val.cast(pl.Float64, strict=False).fill_null(0.0)
                rn = right.val.cast(pl.Float64, strict=False).fill_null(0.0)
                return _CompiledNode(val=_apply_cmp(node.op, ln, rn), err=err, kind="bool")
            if left.kind == "str" and right.kind == "str":
                return _CompiledNode(
                    val=_apply_cmp(node.op, self._str_expr(left), self._str_expr(right)),
                    err=err,
                    kind="bool",
                )
            if (left.kind == "str" and right.kind == "num") or (
                left.kind == "num" and right.kind == "str"
            ):
                # Calc/Excel: text and numbers are never equal; ordering is number < text.
                if node.op == "=":
                    cmp_lit = False
                elif node.op == "<>":
                    cmp_lit = True
                elif node.op in ("<", "<="):
                    cmp_lit = left.kind == "num"
                else:
                    cmp_lit = left.kind == "str"
                return _CompiledNode(val=pl.lit(cmp_lit), err=err, kind="bool")
            ln_raw = self._stage_tmp(self._try_num_expr(left), "cln")
            rn_raw = self._stage_tmp(self._try_num_expr(right), "crn")
            l_blank = self._is_empty_expr(left)
            r_blank = self._is_empty_expr(right)
            l_eff = self._stage_tmp(
                pl.when(l_blank & rn_raw.is_not_null()).then(0.0).otherwise(ln_raw), "cle"
            )
            r_eff = self._stage_tmp(
                pl.when(r_blank & ln_raw.is_not_null()).then(0.0).otherwise(rn_raw), "cre"
            )
            both_num = l_eff.is_not_null() & r_eff.is_not_null()
            cmp_val = (
                pl.when(both_num)
                .then(_apply_cmp(node.op, l_eff, r_eff))
                .otherwise(_apply_cmp(node.op, self._str_expr(left), self._str_expr(right)))
            )
            return _CompiledNode(val=cmp_val, err=err, kind="bool")

        ln, lerr = self._arith_num(left)
        rn, rerr = self._arith_num(right)
        base_err = _coalesce_errs(lerr, rerr)
        if node.op == "+":
            res = self._stage_tmp(ln + rn, "add")
            return _CompiledNode(
                val=res, err=_coalesce_errs(base_err, _overflow_err(res)), kind="num"
            )
        if node.op == "-":
            res = self._stage_tmp(ln - rn, "sub")
            return _CompiledNode(
                val=res, err=_coalesce_errs(base_err, _overflow_err(res)), kind="num"
            )
        if node.op == "*":
            res = self._stage_tmp(ln * rn, "mul")
            return _CompiledNode(
                val=res, err=_coalesce_errs(base_err, _overflow_err(res)), kind="num"
            )
        if node.op == "/":
            ln_s = self._stage_tmp(ln, "dln")
            rn_s = self._stage_tmp(rn, "drn")
            div_err = pl.when(rn_s == 0.0).then(pl.lit(ERR_DIV0)).otherwise(None)
            res = self._stage_tmp(pl.when(rn_s != 0.0).then(ln_s / rn_s).otherwise(None), "div")
            return _CompiledNode(
                val=res,
                err=_coalesce_errs(base_err, div_err, _overflow_err(res)),
                kind="num",
            )
        if node.op == "^":
            ln_s = self._stage_tmp(ln, "pln")
            rn_s = self._stage_tmp(rn, "prn")
            neg_non_int = self._stage_tmp((ln_s < 0.0) & (rn_s != rn_s.floor()), "pni")
            zero_neg = self._stage_tmp((ln_s == 0.0) & (rn_s < 0.0), "pzn")
            p_err = (
                pl.when(neg_non_int)
                .then(pl.lit(ERR_NUM))
                .when(zero_neg)
                .then(pl.lit(ERR_DIV0))
                .otherwise(None)
            )
            res = self._stage_tmp(
                pl.when(neg_non_int | zero_neg).then(None).otherwise(ln_s.pow(rn_s)), "pow"
            )
            return _CompiledNode(
                val=res,
                err=_coalesce_errs(base_err, p_err, _overflow_err(res)),
                kind="num",
            )
        return None

    def _compile_func_call(self, node: FuncCallNode) -> _CompiledNode | None:
        canon = self._func_aliases.get(node.name.upper())
        if canon is None:
            return _err_node(ERR_NAME, "num")
        if canon in _LOGIC_FUNCS:
            return self._compile_logic_func(canon, node)
        if canon in _AGG_FUNCS:
            return self._compile_aggregate_func(canon, node)
        if canon in _MATH_FUNCS:
            return self._compile_math_func(canon, node)
        if canon in _TEXT_FUNCS:
            return self._compile_text_func(canon, node)
        if canon in _DATE_COMPILE_FUNCS:
            return self._compile_date_func(canon, node)
        if canon in _COND_AGG_FUNCS:
            return self._compile_cond_agg_func(canon, node)
        return None

    # ------------------------------------------------------------------
    # Group 1: Logic & Inspection Functions
    # ------------------------------------------------------------------

    def _compile_logic_func(self, canon: str, node: FuncCallNode) -> _CompiledNode | None:
        if canon == "IF":
            if not (1 <= len(node.args) <= 3):
                return _err_node(ERR_VALUE, "num")
            c_node = self.compile_node(node.args[0])
            if c_node is None:
                return None
            t_node = (
                self.compile_node(node.args[1])
                if len(node.args) > 1
                else _CompiledNode(val=pl.lit(True), err=None, kind="bool")
            )
            f_node = (
                self.compile_node(node.args[2])
                if len(node.args) > 2
                else _CompiledNode(val=pl.lit(False), err=None, kind="bool")
            )
            if t_node is None or f_node is None:
                return None
            res_kind = self._unify_branch_kinds((t_node, f_node))
            if res_kind is None:
                return None
            c_bool, c_err = self._bool_expr(c_node)
            if t_node.err is not None or f_node.err is not None:
                c_bool = self._stage_tmp(c_bool, "ifc")
            t_val = (
                self._arith_num(t_node)[0]
                if res_kind == "num"
                else (self._branch_str_expr(t_node) if res_kind == "str" else t_node.val)
            )
            f_val = (
                self._arith_num(f_node)[0]
                if res_kind == "num"
                else (self._branch_str_expr(f_node) if res_kind == "str" else f_node.val)
            )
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

        if canon == "IFERROR":
            if len(node.args) != 2:
                return _err_node(ERR_VALUE, "num")
            p_node = self.compile_node(node.args[0])
            fb_node = self.compile_node(node.args[1])
            if p_node is None or fb_node is None:
                return None
            if p_node.err is None:
                return p_node
            res_kind = self._unify_branch_kinds((p_node, fb_node))
            if res_kind is None:
                return None
            has_err = self._stage_tmp(p_node.err.is_not_null(), "ife")
            p_val = (
                self._arith_num(p_node)[0]
                if res_kind == "num"
                else (self._branch_str_expr(p_node) if res_kind == "str" else p_node.val)
            )
            fb_val = (
                self._arith_num(fb_node)[0]
                if res_kind == "num"
                else (self._branch_str_expr(fb_node) if res_kind == "str" else fb_node.val)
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

        if canon in ("AND", "OR"):
            if not node.args:
                return _err_node(ERR_VALUE, "bool")
            has_range_arg = any(isinstance(a, RangeRefNode) for a in node.args)
            b_exprs: list[pl.Expr] = []
            errs: list[pl.Expr | None] = []
            if not has_range_arg:
                for arg in node.args:
                    comp_bool = self.compile_node(arg)
                    if comp_bool is None:
                        return None
                    be, berr = self._bool_expr(comp_bool)
                    b_exprs.append(be)
                    errs.append(berr)
                res = (
                    pl.all_horizontal(b_exprs)
                    if canon == "AND"
                    else pl.any_horizontal(b_exprs)
                )
                return _CompiledNode(val=res, err=_coalesce_errs(*errs), kind="bool")

            neutral = True if canon == "AND" else False
            valid_flags: list[pl.Expr] = []
            for arg in node.args:
                if isinstance(arg, RangeRefNode):
                    expanded = self._expand_same_row_range(arg)
                    if expanded is None:
                        return None
                    for cn in expanded:
                        errs.append(cn.err)
                        if cn.kind == "bool":
                            is_val = cn.val.is_not_null()
                            bv = cn.val.cast(pl.Boolean, strict=False).fill_null(neutral)
                        elif cn.kind == "num":
                            f = cn.val.cast(pl.Float64, strict=False)
                            is_val = f.is_not_null()
                            bv = (f != 0.0).fill_null(neutral)
                        else:
                            f = self._try_num_expr(cn)
                            is_val = f.is_not_null()
                            bv = (f != 0.0).fill_null(neutral)
                        valid_flags.append(is_val)
                        b_exprs.append(pl.when(is_val).then(bv).otherwise(neutral))
                else:
                    comp_bool = self.compile_node(arg)
                    if comp_bool is None:
                        return None
                    be, berr = self._bool_expr(comp_bool)
                    errs.append(berr)
                    valid_flags.append(pl.lit(True))
                    b_exprs.append(be)
            if not b_exprs:
                return _err_node(ERR_VALUE, "bool")
            any_valid = pl.any_horizontal(valid_flags)
            res = pl.all_horizontal(b_exprs) if canon == "AND" else pl.any_horizontal(b_exprs)
            no_val_err = pl.when(~any_valid).then(pl.lit(ERR_VALUE)).otherwise(None)
            return _CompiledNode(val=res, err=_coalesce_errs(*errs, no_val_err), kind="bool")

        if canon == "NOT":
            if len(node.args) != 1:
                return _err_node(ERR_VALUE, "bool")
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            be, berr = self._bool_expr(a0)
            return _CompiledNode(val=~be, err=berr, kind="bool")

        if canon == "ISBLANK":
            if len(node.args) != 1:
                return _err_node(ERR_VALUE, "bool")
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            blank = self._is_empty_expr(a0)
            val_b = (
                pl.when(a0.err.is_not_null()).then(False).otherwise(blank)
                if a0.err is not None
                else blank
            )
            return _CompiledNode(val=val_b, err=None, kind="bool")

        if canon == "ISNUMBER":
            if len(node.args) != 1:
                return _err_node(ERR_VALUE, "bool")
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            if a0.kind == "bool":
                return _CompiledNode(val=pl.lit(False), err=None, kind="bool")
            num_ok = self._try_num_expr(a0).is_not_null()
            val_b = (
                pl.when(a0.err.is_not_null()).then(False).otherwise(num_ok)
                if a0.err is not None
                else num_ok
            )
            return _CompiledNode(val=val_b, err=None, kind="bool")

        if canon == "ISERROR":
            if len(node.args) != 1:
                return _err_node(ERR_VALUE, "bool")
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            val_b = a0.err.is_not_null() if a0.err is not None else pl.lit(False)
            return _CompiledNode(val=val_b, err=None, kind="bool")

        if canon == "IFS":
            if len(node.args) < 2 or (len(node.args) % 2) != 0:
                return _err_node(ERR_VALUE, "num")
            pairs_compiled: list[tuple[pl.Expr, pl.Expr | None, _CompiledNode]] = []
            for idx_p in range(0, len(node.args), 2):
                cn_c = self.compile_node(node.args[idx_p])
                cn_v = self.compile_node(node.args[idx_p + 1])
                if cn_c is None or cn_v is None:
                    return None
                cb, cerr = self._bool_expr(cn_c)
                pairs_compiled.append((cb, cerr, cn_v))
            res_k = self._unify_branch_kinds([p[2] for p in pairs_compiled])
            if res_k is None:
                return None
            val_out: pl.Expr = (
                pl.lit(None)
                if res_k == "any"
                else pl.lit(
                    None,
                    dtype=(
                        pl.String
                        if res_k == "str"
                        else (pl.Boolean if res_k == "bool" else pl.Float64)
                    ),
                )
            )
            err_out: pl.Expr = pl.lit(ERR_NA, dtype=pl.String)
            for cb, cerr, cn_v in reversed(pairs_compiled):
                cb_s = self._stage_tmp(cb, "ifsc")
                v_e = (
                    self._arith_num(cn_v)[0]
                    if res_k == "num"
                    else (self._branch_str_expr(cn_v) if res_k == "str" else cn_v.val)
                )
                v_err = cn_v.err if cn_v.err is not None else pl.lit(None, dtype=pl.String)
                val_out = pl.when(cb_s).then(v_e).otherwise(val_out)
                next_err = pl.when(cb_s).then(v_err).otherwise(err_out)
                if cerr is not None:
                    err_out = pl.when(cerr.is_not_null()).then(cerr).otherwise(next_err)
                else:
                    err_out = next_err
            return _CompiledNode(val=val_out, err=err_out, kind=res_k)

        return None

    # ------------------------------------------------------------------
    # Group 2: Math & Commercial Rounding Functions
    # ------------------------------------------------------------------

    def _compile_math_func(self, canon: str, node: FuncCallNode) -> _CompiledNode | None:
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
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            num, err = self._arith_num(a0)
            num = self._stage_tmp(num, "rnd")
            if digits == 0:
                rounded = num.round(0, mode="half_away_from_zero")
            elif digits > 0:
                _d = digits

                def _round_batch(ser: pl.Series, _digits: int = _d) -> pl.Series:
                    return _round_decimal_half_up_series(ser, _digits)

                rounded = (
                    pl.when(num.abs() >= float(1 << 53))
                    .then(num)
                    .otherwise(num.map_batches(_round_batch, return_dtype=pl.Float64))
                )
            else:
                inv = 10.0 ** (-digits)
                rounded = (num / inv).round(0, mode="half_away_from_zero") * inv
            rounded = self._stage_tmp(rounded, "rndr")
            rounded = self._stage_tmp(pl.when(rounded == 0.0).then(0.0).otherwise(rounded), "rndz")
            return _CompiledNode(
                val=rounded, err=_coalesce_errs(err, _overflow_err(rounded)), kind="num"
            )

        if canon == "ABS":
            if len(node.args) != 1:
                return _err_node(ERR_VALUE, "num")
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            num, err = self._arith_num(a0)
            return _CompiledNode(val=num.abs(), err=err, kind="num")

        if canon in ("ROUNDUP", "ROUNDDOWN"):
            if not (1 <= len(node.args) <= 2):
                return _err_node(ERR_VALUE, "num")
            digits = 0
            if len(node.args) == 2 and not isinstance(node.args[1], OmittedArgNode):
                c_dig = _const_int_arg(node.args[1])
                if c_dig is None or not (-15 <= c_dig <= 15):
                    return None
                digits = c_dig
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            num, err = self._arith_num(a0)
            num = self._stage_tmp(num, "run")
            ax = self._stage_tmp(num.abs(), "rua")
            if digits == 0:
                mag = ax.ceil() if canon == "ROUNDUP" else ax.floor()
            elif digits > 0:
                step = 10.0 ** (-digits)
                r = self._stage_tmp(ax.round(digits), "rur")
                if canon == "ROUNDUP":
                    raw_mag = pl.when(r >= ax).then(r).otherwise((r + step).round(digits))
                else:
                    raw_mag = pl.when(r <= ax).then(r).otherwise((r - step).round(digits))
                mag = pl.when(ax >= float(1 << 53)).then(ax).otherwise(raw_mag)
            else:
                inv = 10.0 ** (-digits)
                q = self._stage_tmp((ax / inv).round(0) * inv, "ruq")
                if canon == "ROUNDUP":
                    raw_mag = pl.when(q >= ax).then(q).otherwise(q + inv)
                else:
                    raw_mag = pl.when(q <= ax).then(q).otherwise(q - inv)
                mag = pl.when(ax >= inv * float(1 << 53)).then(ax).otherwise(raw_mag)
            mag = self._stage_tmp(mag, "rum")
            signed = self._stage_tmp(
                pl.when(num == 0.0).then(0.0).when(num < 0.0).then(-mag).otherwise(mag), "rus"
            )
            return _CompiledNode(
                val=signed,
                err=_coalesce_errs(err, _overflow_err(signed)),
                kind="num",
            )

        if canon == "INT":
            if len(node.args) != 1:
                return _err_node(ERR_VALUE, "num")
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            num, err = self._arith_num(a0)
            return _CompiledNode(val=num.floor(), err=err, kind="num")

        if canon == "MOD":
            if len(node.args) != 2:
                return _err_node(ERR_VALUE, "num")
            a0 = self.compile_node(node.args[0])
            a1 = self.compile_node(node.args[1])
            if a0 is None or a1 is None:
                return None
            ln, lerr = self._arith_num(a0)
            rn, rerr = self._arith_num(a1)
            ln = self._stage_tmp(ln, "mln")
            rn = self._stage_tmp(rn, "mrn")
            div0 = pl.when(rn == 0.0).then(pl.lit(ERR_DIV0)).otherwise(None)
            raw_mod = self._stage_tmp(ln - rn * (ln / rn).floor(), "mrm")
            mod_val = self._stage_tmp(
                pl.when(rn != 0.0)
                .then(pl.when(raw_mod == 0.0).then(0.0).otherwise(raw_mod))
                .otherwise(None),
                "mv",
            )
            return _CompiledNode(
                val=mod_val,
                err=_coalesce_errs(lerr, rerr, div0, _overflow_err(mod_val)),
                kind="num",
            )

        return None

    # ------------------------------------------------------------------
    # Group 3: Text Functions
    # ------------------------------------------------------------------

    def _compile_text_func(self, canon: str, node: FuncCallNode) -> _CompiledNode | None:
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
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            return _CompiledNode(
                val=self._str_expr(a0).str.slice(0, n_val),
                err=a0.err,
                kind="str",
            )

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
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            out_s = pl.lit("") if n_val == 0 else self._str_expr(a0).str.tail(n_val)
            return _CompiledNode(val=out_s, err=a0.err, kind="str")

        if canon == "MID":
            if len(node.args) != 3:
                return _err_node(ERR_VALUE, "str")
            s_pos = _const_int_arg(node.args[1])
            length = _const_int_arg(node.args[2])
            if s_pos is None or length is None:
                return None
            if s_pos < 1 or length < 0:
                return _err_node(ERR_VALUE, "str")
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            return _CompiledNode(
                val=self._str_expr(a0).str.slice(s_pos - 1, length),
                err=a0.err,
                kind="str",
            )

        if canon == "LEN":
            if len(node.args) != 1:
                return _err_node(ERR_VALUE, "num")
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            return _CompiledNode(
                val=self._str_expr(a0).str.len_chars().cast(pl.Int64),
                err=a0.err,
                kind="num",
            )

        if canon == "TRIM":
            if len(node.args) != 1:
                return _err_node(ERR_VALUE, "str")
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            return _CompiledNode(
                val=self._str_expr(a0).str.strip_chars(" ").str.replace_all(r" +", " "),
                err=a0.err,
                kind="str",
            )

        if canon == "UPPER":
            if len(node.args) != 1:
                return _err_node(ERR_VALUE, "str")
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            return _CompiledNode(
                val=self._str_expr(a0).str.to_uppercase(),
                err=a0.err,
                kind="str",
            )

        if canon == "LOWER":
            if len(node.args) != 1:
                return _err_node(ERR_VALUE, "str")
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            return _CompiledNode(
                val=self._str_expr(a0).str.to_lowercase(),
                err=a0.err,
                kind="str",
            )

        if canon == "CONCAT":
            if not node.args:
                return _err_node(ERR_VALUE, "str")
            str_parts: list[pl.Expr] = []
            errs: list[pl.Expr | None] = []
            for arg in node.args:
                if isinstance(arg, RangeRefNode):
                    expanded = self._expand_same_row_range(arg)
                    if expanded is None:
                        return None
                    for cn in expanded:
                        str_parts.append(self._str_expr(cn))
                        errs.append(cn.err)
                else:
                    comp_part = self.compile_node(arg)
                    if comp_part is None:
                        return None
                    str_parts.append(self._str_expr(comp_part))
                    errs.append(comp_part.err)
            return _CompiledNode(
                val=pl.concat_str(str_parts),
                err=_coalesce_errs(*errs),
                kind="str",
            )

        if canon == "REPLACE":
            if len(node.args) != 4:
                return _err_node(ERR_VALUE, "str")
            pos_1 = _const_int_arg(node.args[1])
            length = _const_int_arg(node.args[2])
            if pos_1 is None or length is None:
                return None
            if pos_1 < 1 or length < 0:
                return _err_node(ERR_VALUE, "str")
            a0 = self.compile_node(node.args[0])
            a3 = self.compile_node(node.args[3])
            if a0 is None or a3 is None:
                return None
            s_e = self._stage_tmp(self._str_expr(a0), "reps")
            new_e = self._str_expr(a3)
            pos0 = pos_1 - 1
            prefix = s_e.str.slice(0, pos0)
            suffix = s_e.str.slice(pos0 + length)
            return _CompiledNode(
                val=pl.concat_str([prefix, new_e, suffix]),
                err=_coalesce_errs(a0.err, a3.err),
                kind="str",
            )

        if canon == "SUBSTITUTE":
            if not (3 <= len(node.args) <= 4):
                return _err_node(ERR_VALUE, "str")
            if len(node.args) == 4:
                return None
            if not (
                isinstance(node.args[1], StringNode) and isinstance(node.args[2], StringNode)
            ):
                return None
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            s_e = self._str_expr(a0)
            old_s = node.args[1].value
            new_s = node.args[2].value
            if old_s == "":
                return _CompiledNode(val=s_e, err=a0.err, kind="str")
            return _CompiledNode(
                val=s_e.str.replace_all(old_s, new_s, literal=True),
                err=a0.err,
                kind="str",
            )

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
            a1 = self.compile_node(node.args[1])
            if a1 is None:
                return None
            s_e = self._stage_tmp(self._str_expr(a1), "fnds")
            needle = node.args[0].value
            valid_start = self._stage_tmp(
                (s_e.str.len_chars().cast(pl.Int64) + 1) >= start_1, "fndv"
            )
            sub = s_e if start_1 == 1 else s_e.str.slice(start_1 - 1)
            if canon == "FIND":
                if needle == "":
                    pos_e = pl.when(valid_start).then(float(start_1)).otherwise(None)
                    nf_err = pl.when(~valid_start).then(pl.lit(ERR_VALUE)).otherwise(None)
                    return _CompiledNode(
                        val=pos_e, err=_coalesce_errs(a1.err, nf_err), kind="num"
                    )
                found_0 = self._stage_tmp(sub.str.find(needle, literal=True), "fnd0")
            else:
                if has_unescaped_wildcards(needle):
                    pat = wildcard_to_regex(needle, anchor=False)
                    found_0 = self._stage_tmp(sub.str.find(pat, literal=False), "fnd0")
                else:
                    lit_low = unescape_calc_wildcards(needle).lower()
                    if lit_low == "":
                        pos_e = pl.when(valid_start).then(float(start_1)).otherwise(None)
                        nf_err = pl.when(~valid_start).then(pl.lit(ERR_VALUE)).otherwise(None)
                        return _CompiledNode(
                            val=pos_e, err=_coalesce_errs(a1.err, nf_err), kind="num"
                        )
                    found_0 = self._stage_tmp(
                        sub.str.to_lowercase().str.find(lit_low, literal=True), "fnd0"
                    )
            ok = self._stage_tmp(valid_start & found_0.is_not_null(), "fndo")
            pos_e = pl.when(ok).then(found_0.cast(pl.Float64) + float(start_1)).otherwise(None)
            nf_err = pl.when(~ok).then(pl.lit(ERR_VALUE)).otherwise(None)
            return _CompiledNode(val=pos_e, err=_coalesce_errs(a1.err, nf_err), kind="num")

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
                    expanded = self._expand_same_row_range(arg)
                    if expanded is None:
                        return None
                    for cn in expanded:
                        se = self._str_expr(cn)
                        if ignore_empty:
                            se = self._stage_tmp(se, "tjs")
                            tj_parts.append(pl.when(se == "").then(None).otherwise(se))
                        else:
                            tj_parts.append(se)
                        tj_errs.append(cn.err)
                else:
                    comp_p = self.compile_node(arg)
                    if comp_p is None:
                        return None
                    se = self._str_expr(comp_p)
                    if ignore_empty:
                        se = self._stage_tmp(se, "tjs")
                        tj_parts.append(pl.when(se == "").then(None).otherwise(se))
                    else:
                        tj_parts.append(se)
                    tj_errs.append(comp_p.err)
            return _CompiledNode(
                val=pl.concat_str(
                    tj_parts, separator=delim_str, ignore_nulls=ignore_empty
                ).fill_null(""),
                err=_coalesce_errs(*tj_errs),
                kind="str",
            )

        return None

    # ------------------------------------------------------------------
    # Group 4: Date Functions
    # ------------------------------------------------------------------

    def _compile_date_func(self, canon: str, node: FuncCallNode) -> _CompiledNode | None:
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
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            d_e = self._stage_date_expr(a0)
            bad_d = pl.when(d_e.is_null()).then(pl.lit(ERR_VALUE)).otherwise(None)
            if canon == "YEAR":
                out_e = d_e.dt.year().cast(pl.Float64)
            elif canon == "MONTH":
                out_e = d_e.dt.month().cast(pl.Float64)
            elif canon == "DAY":
                out_e = d_e.dt.day().cast(pl.Float64)
            else:
                out_e = d_e.dt.week().cast(pl.Float64)
            return _CompiledNode(val=out_e, err=_coalesce_errs(a0.err, bad_d), kind="num")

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
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            d_e = self._stage_date_expr(a0)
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
            a0 = self.compile_node(node.args[0])
            if a0 is None:
                return None
            d_e = self._stage_date_expr(a0)
            bad_d = pl.when(d_e.is_null()).then(pl.lit(ERR_VALUE)).otherwise(None)
            return _CompiledNode(
                val=compute_weekday_expr(d_e, rt).cast(pl.Float64),
                err=_coalesce_errs(a0.err, bad_d),
                kind="num",
            )

        if canon == "DATE":
            if len(node.args) != 3:
                return _err_node(ERR_VALUE, "str")
            ay = self.compile_node(node.args[0])
            am = self.compile_node(node.args[1])
            ad = self.compile_node(node.args[2])
            if ay is None or am is None or ad is None:
                return None
            yn, yerr = self._arith_num(ay)
            mn, merr = self._arith_num(am)
            dn, derr = self._arith_num(ad)
            iso_e, num_err = build_date_from_ymd_expr(yn, mn, dn, stage_fn=self._stage_tmp)
            iso_e = self._stage_tmp(iso_e, "diso")
            return _CompiledNode(
                val=iso_e,
                err=_coalesce_errs(yerr, merr, derr, num_err),
                kind="str",
            )

        if canon == "DAYS":
            if len(node.args) != 2:
                return _err_node(ERR_VALUE, "num")
            a0 = self.compile_node(node.args[0])
            a1 = self.compile_node(node.args[1])
            if a0 is None or a1 is None:
                return None
            d_end = self._stage_date_expr(a0)
            d_start = self._stage_date_expr(a1)
            bad_d = (
                pl.when(d_end.is_null() | d_start.is_null())
                .then(pl.lit(ERR_VALUE))
                .otherwise(None)
            )
            diff_e = (
                d_end.cast(pl.Int32).cast(pl.Int64) - d_start.cast(pl.Int32).cast(pl.Int64)
            ).cast(pl.Float64)
            return _CompiledNode(
                val=diff_e, err=_coalesce_errs(a0.err, a1.err, bad_d), kind="num"
            )

        return None

    # ------------------------------------------------------------------
    # Group 5: Aggregates & Conditional Lookups
    # ------------------------------------------------------------------

    def _compile_aggregate_func(self, canon: str, node: FuncCallNode) -> _CompiledNode | None:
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
            sc1 = min(range_node.start_col, range_node.end_col)
            sc2 = max(range_node.start_col, range_node.end_col)
            cache_key = (canon, sc1, sc2, sr1, sr2)
            cached_agg = self._range_agg_cache.get(cache_key)
            if cached_agg is None:
                ref = self._range_ref_cls(
                    start_col=sc1,
                    end_col=sc2,
                    start_row=sr1,
                    end_row=sr2,
                )
                try:
                    agg_val = self._aggregate_range(
                        canon,
                        ref,
                        self._snapshot,
                        self._overlay,
                        self._temp_store,
                        cancel=self._cancel,
                    )
                    if is_calc_error_value(agg_val):
                        cached_agg = (None, str(agg_val))
                    else:
                        f_agg = float(agg_val)
                        if not math.isfinite(f_agg):
                            cached_agg = (None, ERR_NUM)
                        else:
                            cached_agg = (f_agg, None)
                except CalcError as exc:
                    cached_agg = (None, exc.code)
                self._range_agg_cache[cache_key] = cached_agg
            if cached_agg[1] is not None:
                return _CompiledNode(
                    val=pl.lit(None, dtype=pl.Float64),
                    err=pl.lit(cached_agg[1]),
                    kind="num",
                )
            assert cached_agg[0] is not None
            return _CompiledNode(val=pl.lit(cached_agg[0]), err=None, kind="num")

        if canon == "COUNTA":
            ne_exprs: list[pl.Expr] = []
            for arg in node.args:
                if isinstance(arg, RangeRefNode):
                    expanded = self._expand_same_row_range(arg)
                    if expanded is None:
                        return None
                    for cn in expanded:
                        is_ne = ~self._is_empty_expr(cn)
                        if cn.err is not None:
                            is_ne = is_ne | cn.err.is_not_null()
                        ne_exprs.append(is_ne.cast(pl.Int64))
                else:
                    comp_arg = self.compile_node(arg)
                    if comp_arg is None:
                        return None
                    is_ne = ~self._is_empty_expr(comp_arg)
                    if comp_arg.err is not None:
                        is_ne = is_ne | comp_arg.err.is_not_null()
                    ne_exprs.append(is_ne.cast(pl.Int64))
            if not ne_exprs:
                return None
            return _CompiledNode(
                val=pl.sum_horizontal(ne_exprs).cast(pl.Float64),
                err=None,
                kind="num",
            )

        # Horizontal same-row args / range
        item_nodes: list[tuple[_CompiledNode, bool]] = []
        for arg in node.args:
            if isinstance(arg, RangeRefNode):
                expanded = self._expand_same_row_range(arg)
                if expanded is None:
                    return None
                for cn in expanded:
                    item_nodes.append((cn, False))
            else:
                comp_arg = self.compile_node(arg)
                if comp_arg is None:
                    return None
                is_lit = isinstance(arg, (StringNode, NumberNode, BoolNode))
                if is_lit and isinstance(arg, StringNode) and canon != "COUNT":
                    if _parse_calc_float_local(arg.value) is None:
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
                num_exprs.append(self._try_num_expr(cn))

        agg_err = _coalesce_errs(*item_errs) if canon != "COUNT" else None
        cnt_e = pl.sum_horizontal([e.is_not_null().cast(pl.Int64) for e in num_exprs])
        if canon == "COUNT":
            return _CompiledNode(val=cnt_e.cast(pl.Float64), err=None, kind="num")
        if canon == "SUM":
            sum_e = self._stage_tmp(
                pl.sum_horizontal([e.fill_null(0.0) for e in num_exprs]), "sum"
            )
            return _CompiledNode(
                val=sum_e, err=_coalesce_errs(agg_err, _overflow_err(sum_e)), kind="num"
            )
        if canon == "AVG":
            cnt_s = self._stage_tmp(cnt_e, "avgc")
            sum_e = pl.sum_horizontal([e.fill_null(0.0) for e in num_exprs])
            div0 = pl.when(cnt_s == 0).then(pl.lit(ERR_DIV0)).otherwise(None)
            val_e = self._stage_tmp(
                pl.when(cnt_s > 0).then(sum_e / cnt_s.cast(pl.Float64)).otherwise(None),
                "avg",
            )
            return _CompiledNode(
                val=val_e,
                err=_coalesce_errs(agg_err, div0, _overflow_err(val_e)),
                kind="num",
            )
        if canon == "MIN":
            min_e = pl.min_horizontal(num_exprs).fill_null(0.0)
            return _CompiledNode(val=min_e, err=agg_err, kind="num")
        if canon == "MAX":
            max_e = pl.max_horizontal(num_exprs).fill_null(0.0)
            return _CompiledNode(val=max_e, err=agg_err, kind="num")
        return None

    def _compile_cond_agg_func(self, canon: str, node: FuncCallNode) -> _CompiledNode | None:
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
        crit_ref = self._range_ref_cls(
            start_col=min(crit_rnode.start_col, crit_rnode.end_col),
            end_col=max(crit_rnode.start_col, crit_rnode.end_col),
            start_row=sr1,
            end_row=sr2,
        )
        try:
            crit_cols, c_start, c_end = self._validate_range_ref(crit_ref, self._snapshot)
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
            sum_ref = self._range_ref_cls(
                start_col=min(sum_rnode.start_col, sum_rnode.end_col),
                end_col=max(sum_rnode.start_col, sum_rnode.end_col),
                start_row=ssr1,
                end_row=ssr2,
            )
            try:
                sum_cols, s_start, _s_end = self._validate_range_ref(sum_ref, self._snapshot)
            except CalcError as exc:
                return _err_node(exc.code, "num")

        cond_kind: CondAggKind = (
            "COUNTIF"
            if canon == "COUNTIF"
            else ("SUMIF" if canon == "SUMIF" else "AVERAGEIF")
        )

        # Case 1: Constant criteria (literal, absolute cell ref, or constant expr)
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
                const_crit_val = self._read_single_cell(
                    crit_arg.col_idx,
                    crit_arg.row_idx,
                    self._snapshot,
                    self._overlay,
                    self._temp_store,
                )
                const_crit_found = True
            except CalcError as exc:
                return _err_node(exc.code, "num")
        elif not _ast_has_relative_ref(crit_arg):
            pre_start = len(self.precompute_exprs)
            const_comp = self.compile_node(crit_arg)
            if const_comp is not None:
                const_pre = self.precompute_exprs[pre_start:]
                del self.precompute_exprs[pre_start:]
                for pe in const_pre:
                    self._staged_aliases.pop(pe.meta.output_name(), None)
                dummy_lf = pl.DataFrame({"__d__": [0]}).lazy()
                stage: list[pl.Expr] = []
                stage_names: set[str] = set()
                for pe in const_pre:
                    if stage and (set(pe.meta.root_names()) & stage_names):
                        dummy_lf = dummy_lf.with_columns(stage)
                        stage = []
                        stage_names = set()
                    stage.append(pe)
                    stage_names.add(pe.meta.output_name())
                if stage:
                    dummy_lf = dummy_lf.with_columns(stage)
                sel = [const_comp.val.alias("__v")]
                if const_comp.err is not None:
                    sel.append(const_comp.err.alias("__e"))
                row0 = dummy_lf.select(sel).collect().row(0)
                if len(row0) == 2 and row0[1] is not None:
                    return _err_node(str(row0[1]), "num")
                const_crit_val = row0[0]
                const_crit_found = True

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
                    cancel=self._cancel,
                )
            except CalcError as exc:
                return _err_node(exc.code, "num")
            f_cagg = float(agg_val)
            if not math.isfinite(f_cagg):
                return _err_node(ERR_NUM, "num")
            return _CompiledNode(val=pl.lit(f_cagg), err=None, kind="num")

        # Case 2: Row-wise relative criteria -> Bounded-RAM / OOC streaming left-join
        if len(crit_cols) != 1 or (sum_cols is not None and len(sum_cols) != 1):
            return None
        crit_compiled = self.compile_node(crit_arg)
        if crit_compiled is None:
            return None
        lk_uid = uuid.uuid4().hex[:10]
        val_alias = f"__fpc_cagg_val_{lk_uid}"
        err_alias = f"__fpc_cagg_err_{lk_uid}"
        sample_filter_keys: frozenset[str] | None = None
        if self._preview_pids is not None and len(self._preview_pids) <= 64:
            if not self._preview_pids:
                sample_filter_keys = frozenset()
            else:
                col_map_local = {c.col_id: c for c in self._snapshot.columns}
                sample_ref_cols = tuple(
                    col_map_local[cid] for cid in self.referenced if cid in col_map_local
                )
                key_expr = build_canonical_match_key_expr(
                    crit_compiled.val, crit_compiled.kind
                )
                sample_keys_s = self._eval_batch_series(
                    key_expr,
                    sample_ref_cols,
                    self._preview_pids,
                    self._overlay,
                    self._temp_store,
                    precompute=tuple(self.precompute_exprs),
                    date_precompute=tuple(self.date_precompute_specs),
                    cond_agg_lookups=tuple(self.cond_agg_lookups),
                    cancel=self._cancel,
                )
                key_list = (
                    sample_keys_s.to_list()
                    if isinstance(sample_keys_s, pl.Series)
                    else list(sample_keys_s)
                )
                sample_filter_keys = frozenset(str(k) for k in key_list if k is not None)
        lookup = self._build_cond_agg_lookup(
            val_alias=val_alias,
            err_alias=err_alias,
            func_name=cond_kind,
            crit_col=crit_cols[0],
            crit_start=c_start,
            crit_end=c_end,
            sum_col=sum_cols[0] if sum_cols is not None else None,
            sum_start=s_start,
            crit_expr=crit_compiled.val,
            crit_kind=crit_compiled.kind,
            snapshot=self._snapshot,
            overlay=self._overlay,
            temp_store=self._temp_store,
            cancel=self._cancel,
            max_ram_bytes=self._max_cond_agg_ram_bytes,
            filter_keys=sample_filter_keys,
        )
        self.cond_agg_lookups.append(lookup)
        return _CompiledNode(
            val=pl.col(val_alias),
            err=_coalesce_errs(crit_compiled.err, pl.col(err_alias)),
            kind="num",
        )


class FormulaCompiler:
    """Compiles row-wise Calc formulas into native vectorized Polars `pl.Expr`."""

    def __init__(
        self,
        snapshot: TableSnapshot,
        overlay: EditOverlay,
        temp_store: TempStore,
        *,
        func_aliases: Mapping[str, str] | None = None,
        range_ref_cls: type[Any] | None = None,
        validate_range_ref_fn: Callable[..., tuple[tuple[ColumnRef, ...], int, int]] | None = None,
        aggregate_range_fn: Callable[..., float | int] | None = None,
        read_single_cell_fn: Callable[..., Any] | None = None,
        build_cond_agg_lookup_fn: Callable[..., ConditionalAggLookup] | None = None,
        eval_batch_series_fn: Callable[..., pl.Series | list[Any]] | None = None,
    ) -> None:
        self._snapshot = snapshot
        self._overlay = overlay
        self._temp_store = temp_store
        self._func_aliases = func_aliases
        self._range_ref_cls = range_ref_cls
        self._validate_range_ref_fn = validate_range_ref_fn
        self._aggregate_range_fn = aggregate_range_fn
        self._read_single_cell_fn = read_single_cell_fn
        self._build_cond_agg_lookup_fn = build_cond_agg_lookup_fn
        self._eval_batch_series_fn = eval_batch_series_fn

    def try_compile(
        self,
        formula: str,
        source_row: int | None = None,
        *,
        allow_string_coercion: bool = False,
        cancel: CancelToken | None = None,
        max_cond_agg_ram_bytes: int | None = None,
        preview_pids: Sequence[int] | None = None,
    ) -> CompiledFormula | None:
        """Compile `formula` into a Polars `pl.Expr`, or return `None` if not vectorizable.

        If `source_row` is provided (e.g. from `auto_fill`), relative cell references must
        match `source_row` (same-row relative formula); if `source_row is None` (column
        expression mode), any relative cell reference maps to its column in the current row.

        When `allow_string_coercion=True` (bulk sidecar ops / large auto-fill), mixed
        `IF`/`IFERROR`/`IFS` branches (e.g. `"num"` + `"str"` in `=IFERROR(A1/B1; "")`)
        compile cleanly as `pl.String`; when `False` (small EditOverlay fills), only
        `"any"` + `"str"` coerces to `pl.String` so mixed Python cell types stay exact.
        """
        try:
            tree = parse_calc_formula(formula)
        except CalcError:
            return None

        if (
            self._func_aliases is None
            or self._range_ref_cls is None
            or self._validate_range_ref_fn is None
            or self._aggregate_range_fn is None
            or self._read_single_cell_fn is None
            or self._eval_batch_series_fn is None
        ):
            from csv_editor.engine.formulas import (
                FUNC_ALIASES,
                RangeRef,
                aggregate_range,
                eval_batch_polars_series,
                read_single_cell,
                validate_range_ref,
            )

            func_aliases = self._func_aliases or FUNC_ALIASES
            range_ref_cls = self._range_ref_cls or RangeRef
            validate_fn = self._validate_range_ref_fn or validate_range_ref
            agg_fn = self._aggregate_range_fn or aggregate_range
            read_cell_fn = self._read_single_cell_fn or read_single_cell
            eval_series_fn = self._eval_batch_series_fn or eval_batch_polars_series
        else:
            func_aliases = self._func_aliases
            range_ref_cls = self._range_ref_cls
            validate_fn = self._validate_range_ref_fn
            agg_fn = self._aggregate_range_fn
            read_cell_fn = self._read_single_cell_fn
            eval_series_fn = self._eval_batch_series_fn

        build_lk_fn = self._build_cond_agg_lookup_fn or build_conditional_agg_lookup

        session = _CompileSession(
            self._snapshot,
            self._overlay,
            self._temp_store,
            source_row=source_row,
            allow_string_coercion=allow_string_coercion,
            cancel=cancel,
            max_cond_agg_ram_bytes=max_cond_agg_ram_bytes,
            preview_pids=preview_pids,
            func_aliases=func_aliases,
            range_ref_cls=range_ref_cls,
            validate_range_ref_fn=validate_fn,
            aggregate_range_fn=agg_fn,
            read_single_cell_fn=read_cell_fn,
            build_cond_agg_lookup_fn=build_lk_fn,
            eval_batch_series_fn=eval_series_fn,
        )

        try:
            compiled = session.compile_node(tree)
        except (_ASTBudgetExceeded, RecursionError):
            for lk in session.cond_agg_lookups:
                lk.close()
            return None
        except BaseException:
            for lk in session.cond_agg_lookups:
                lk.close()
            raise
        if compiled is None:
            for lk in session.cond_agg_lookups:
                lk.close()
            return None

        # Final AST size guard: fall back to scalar evaluation if total serialized AST exceeds cap
        total_ast_bytes = len(str(compiled.val)) + (
            len(str(compiled.err)) if compiled.err is not None else 0
        )
        for pe in session.precompute_exprs:
            total_ast_bytes += len(str(pe))
            if total_ast_bytes > _MAX_EXPR_STR_BYTES:
                for lk in session.cond_agg_lookups:
                    lk.close()
                return None

        is_int_expr = compiled.kind == "num" and _ast_is_guaranteed_int_expr(
            tree, self._snapshot.columns, func_aliases
        )
        return CompiledFormula(
            expr=compiled.val,
            referenced_col_ids=tuple(session.referenced),
            err_expr=compiled.err,
            normalize_int=compiled.kind == "num",
            precompute=tuple(session.precompute_exprs),
            date_precompute=tuple(session.date_precompute_specs),
            cond_agg_lookups=tuple(session.cond_agg_lookups),
            result_kind=compiled.kind,
            is_integer_expr=is_int_expr,
        )
