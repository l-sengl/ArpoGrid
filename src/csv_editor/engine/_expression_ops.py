"""Polars & Python column expression evaluators (preview + 65k-batch streaming apply).

Extracted from `formulas.py` in Phase 48b. Contains:
- Defense-in-depth AST allowlist & frozen safe namespaces (`SAFE_PYTHON_BUILTINS`,
  `SAFE_MATH_NAMESPACE`, `SAFE_RE_NAMESPACE`, `SAFE_DATETIME_NAMESPACE`)
- Polars expression parsing (`build_polars_expr_from_text`)
- Static AST projection pushdown & batch evaluation for Python expressions
  (`analyze_python_expr_columns`, `eval_python_batch`)
- Vectorized batch evaluation (`eval_batch_polars_series`, `eval_batch_polars_expr`)
- Preview & streaming apply (`preview_expression_op`, `apply_expression_column_op`)

No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

import ast
import copy
import datetime
import math
import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa

from csv_editor.engine._arrow_utils import (
    MAX_SAFE_FLOAT_INT,
    arrow_to_polars_type,
    build_pid_membership,
    infer_arrow_type_from_sample,
    iter_row_id_chunks,
    to_sidecar_arrow_type,
)
from csv_editor.engine._calc_compiler import CompiledFormula, FormulaCompiler
from csv_editor.engine._formula_agg import (
    ConditionalAggLookup,
    lookup_active_cond_agg,
)
from csv_editor.engine._formula_dates import parse_calc_date_series_adaptive
from csv_editor.engine.calc_parser import (
    CALC_ERROR_CODES,
    ERR_NUM,
    ERR_REF,
    BinOpNode,
    CalcError,
    CalcNode,
    CellRefNode,
    FuncCallNode,
    UnaryOpNode,
    parse_calc_formula,
)
from csv_editor.engine.exporter import (
    read_columns_as_polars_frame,
    read_columns_for_physical_ids,
    read_row_ids_slice,
)
from csv_editor.engine.numbers import (
    build_parse_float_expr,
    infer_arrow_type_from_series,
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

_CALC_ERROR_LIST: tuple[str, ...] = tuple(sorted(CALC_ERROR_CODES))
_INT_SAFE_LIMIT: float = float(1 << 53)

MAX_SAFE_FACTORIAL: int = 1_000
MAX_SAFE_COMB_N: int = 10_000
MAX_SAFE_POW_EXP: int = 10_000
MAX_SAFE_POW_BITS: int = 65_536
MAX_SAFE_LSHIFT: int = 1_024
MAX_SAFE_FORMAT_WIDTH: int = 1_000
MAX_SAFE_REGEX_LEN: int = 1_024
MAX_SAFE_REGEX_QUANTIFIER: int = 1_000
MAX_SAFE_POLARS_PAD_WIDTH: int = 1_000


def _safe_pow(base: Any, exp: Any, mod: Any = None) -> Any:
    """Bounded exponentiation preventing arbitrary-precision CPU/RAM DoS."""
    if mod is not None:
        return pow(base, exp, mod)
    if (
        isinstance(base, int)
        and not isinstance(base, bool)
        and isinstance(exp, int)
        and not isinstance(exp, bool)
        and exp > 0
        and abs(base) > 1
    ):
        if exp > MAX_SAFE_POW_EXP or base.bit_length() * exp > MAX_SAFE_POW_BITS:
            raise ValueError("Exponent exceeds safe limit")
    return base**exp


def _safe_lshift(left: Any, right: Any) -> Any:
    """Bounded left-shift preventing bignum RAM DoS."""
    if (
        isinstance(left, int)
        and not isinstance(left, bool)
        and isinstance(right, int)
        and not isinstance(right, bool)
    ):
        if right > MAX_SAFE_LSHIFT or (
            right > 0 and left != 0 and left.bit_length() + right > MAX_SAFE_POW_BITS
        ):
            raise ValueError("Shift count exceeds safe limit")
    return left << right


def _safe_factorial(n: Any) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0 or n > MAX_SAFE_FACTORIAL:
        raise ValueError(f"factorial argument must be an int in 0..{MAX_SAFE_FACTORIAL}")
    return math.factorial(n)


def _safe_comb(n: Any, k: Any) -> int:
    if isinstance(n, int) and n > MAX_SAFE_COMB_N:
        raise ValueError(f"comb argument exceeds safe limit {MAX_SAFE_COMB_N}")
    return math.comb(n, k)


def _safe_perm(n: Any, k: Any = None) -> int:
    if isinstance(n, int) and n > MAX_SAFE_FACTORIAL:
        raise ValueError(f"perm argument exceeds safe limit {MAX_SAFE_FACTORIAL}")
    return math.perm(n) if k is None else math.perm(n, k)


def _parse_brace_quantifier(pattern: str, pos: int) -> tuple[int, bool, bool] | None:
    """Parse `{m}`, `{m,}`, `{m,n}` at `pos` -> `(end_pos, is_variable, exceeds_max)`."""
    n = len(pattern)
    j = pos + 1
    m_start = j
    while j < n and pattern[j].isdigit():
        j += 1
    if j == m_start or j >= n:
        return None
    m_val = int(pattern[m_start:j])
    if pattern[j] == "}":
        return j + 1, False, m_val > MAX_SAFE_REGEX_QUANTIFIER
    if pattern[j] != ",":
        return None
    j += 1
    n_start = j
    while j < n and pattern[j].isdigit():
        j += 1
    if j >= n or pattern[j] != "}":
        return None
    if j == n_start:
        return j + 1, True, m_val > MAX_SAFE_REGEX_QUANTIFIER
    n_val = int(pattern[n_start:j])
    return (
        j + 1,
        n_val != m_val,
        (m_val > MAX_SAFE_REGEX_QUANTIFIER or n_val > MAX_SAFE_REGEX_QUANTIFIER),
    )


def _validate_safe_regex_pattern(pattern: Any) -> str:
    """Reject ReDoS-prone nested variable quantifiers and oversized regex patterns."""
    if not isinstance(pattern, str):
        raise TypeError("Regex pattern must be a string")
    if len(pattern) > MAX_SAFE_REGEX_LEN:
        raise ValueError(f"Regex pattern length exceeds safe limit ({MAX_SAFE_REGEX_LEN})")

    # group_stack tracks whether each open `(...)` contains a variable/unbounded quantifier
    group_stack: list[bool] = [False]
    in_charclass = False
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "\\":
            i += 2
            continue
        if in_charclass:
            if ch == "]":
                in_charclass = False
            i += 1
            continue
        if ch == "[":
            in_charclass = True
            i += 1
            if i < n and pattern[i] == "^":
                i += 1
            if i < n and pattern[i] == "]":
                i += 1
            continue
        if ch == "(":
            group_stack.append(False)
            # Non-capturing / lookaround prefix `(?` is group syntax, not a `?` quantifier
            if i + 1 < n and pattern[i + 1] == "?":
                i += 2
                continue
            i += 1
            continue
        if ch == ")":
            inner_var = group_stack.pop() if len(group_stack) > 1 else False
            i += 1
            outer_repeat = False
            outer_var = False
            if i < n and pattern[i] in ("*", "+"):
                outer_repeat = True
                outer_var = True
                i += 1
            elif i < n and pattern[i] == "{":
                parsed_q = _parse_brace_quantifier(pattern, i)
                if parsed_q is not None:
                    q_end, is_var, too_big = parsed_q
                    if too_big:
                        raise ValueError("Regex quantifier exceeds safe limit")
                    inner_q = pattern[i + 1 : q_end - 1]
                    if "," in inner_q:
                        lo_s, hi_s = inner_q.split(",", 1)
                        lo_v = int(lo_s) if lo_s.isdigit() else 0
                        hi_v = int(hi_s) if hi_s.isdigit() else 2
                        outer_repeat = is_var or hi_v > 1 or lo_v > 1
                    else:
                        outer_repeat = is_var or (inner_q.isdigit() and int(inner_q) > 1)
                    outer_var = is_var
                    i = q_end
            if inner_var and outer_repeat:
                raise ValueError("Nested regex quantifiers are blocked to prevent backtracking DoS")
            if inner_var or outer_var:
                group_stack[-1] = True
            continue
        if ch in ("*", "+", "?"):
            group_stack[-1] = True
            i += 1
            continue
        if ch == "{":
            parsed_q = _parse_brace_quantifier(pattern, i)
            if parsed_q is not None:
                q_end, is_var, too_big = parsed_q
                if too_big:
                    raise ValueError("Regex quantifier exceeds safe limit")
                if is_var:
                    group_stack[-1] = True
                i = q_end
                continue
        i += 1
    return pattern


def _make_safe_re_fn(fn: Callable[..., Any]) -> Callable[..., Any]:
    def _wrapped(pattern: Any, *args: Any, **kwargs: Any) -> Any:
        _validate_safe_regex_pattern(pattern)
        return fn(pattern, *args, **kwargs)

    return _wrapped


def normalize_scalar(val: Any) -> Any:
    """Normalize integer-valued finite floats (within IEEE-754 safe range) to Python `int`."""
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


# ---------------------------------------------------------------------------
# Safe Builtins, AST Validation & Frozen Namespaces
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
        "pow": _safe_pow,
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
        # Polars callback / serialization / meta / I/O / module-leak attributes
        "deserialize",
        "serialize",
        "meta",
        "show_graph",
        "tree_format",
        "as_selector",
        "rolling_map",
        "map",
        "map_elements",
        "map_batches",
        "map_groups",
        "map_dict",
        "map_fields",
        "pipe",
        "pipe_with_dtype",
        "inspect",
        "ext",
        "register_plugin",
        "register_expr_namespace",
        "register_series_namespace",
        "register_dataframe_namespace",
        "register_lazyframe_namespace",
        "from_file",
        "to_file",
        "selectors",
        "read_csv",
        "read_parquet",
        "read_ipc",
        "read_json",
        "read_ndjson",
        "read_avro",
        "read_delta",
        "read_iceberg",
        "read_database",
        "read_excel",
        "read_clipboard",
        "scan_csv",
        "scan_parquet",
        "scan_ipc",
        "scan_ndjson",
        "scan_delta",
        "scan_iceberg",
        "write_csv",
        "write_parquet",
        "write_ipc",
        "write_json",
        "write_ndjson",
        "write_avro",
        "write_delta",
        "write_database",
        "write_excel",
        "write_clipboard",
        "sink_csv",
        "sink_parquet",
        "sink_ipc",
        "sink_ndjson",
        "sql",
        "SQLContext",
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


class FrozenNamespace:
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


SAFE_MATH_NAMESPACE = FrozenNamespace(
    "math",
    {
        "ceil": math.ceil,
        "comb": _safe_comb,
        "copysign": math.copysign,
        "degrees": math.degrees,
        "e": math.e,
        "exp": math.exp,
        "fabs": math.fabs,
        "factorial": _safe_factorial,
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
        "perm": _safe_perm,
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

SAFE_RE_NAMESPACE = FrozenNamespace(
    "re",
    {
        "match": _make_safe_re_fn(re.match),
        "fullmatch": _make_safe_re_fn(re.fullmatch),
        "search": _make_safe_re_fn(re.search),
        "sub": _make_safe_re_fn(re.sub),
        "subn": _make_safe_re_fn(re.subn),
        "split": _make_safe_re_fn(re.split),
        "findall": _make_safe_re_fn(re.findall),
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

SAFE_DATETIME_NAMESPACE = FrozenNamespace(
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


_BLOCKED_POLARS_STATEFUL_ATTRS: frozenset[str] = frozenset(
    {
        "cum_sum",
        "cum_prod",
        "cum_min",
        "cum_max",
        "cum_count",
        "shift",
        "diff",
        "pct_change",
        "rolling_sum",
        "rolling_mean",
        "rolling_min",
        "rolling_max",
        "rolling_std",
        "rolling_var",
        "rolling_median",
        "rolling_quantile",
        "rolling_skew",
        "rolling_kurtosis",
        "ewm_mean",
        "ewm_std",
        "ewm_var",
        "forward_fill",
        "backward_fill",
        "interpolate",
        "interpolate_by",
        "sort",
        "reverse",
        "int_range",
        "rank",
        "over",
    }
)
_BLOCKED_POLARS_DOS_ATTRS: frozenset[str] = frozenset({"repeat_by"})
_BOUNDED_POLARS_PAD_ATTRS: frozenset[str] = frozenset({"pad_start", "pad_end", "zfill", "repeat"})


def make_safe_polars_namespace(col_resolver: Any) -> FrozenNamespace:
    """Build a frozen `SafePolarsNamespace` binding `pl.col(...)` to tracked column lookup."""
    members = dict(_SAFE_POLARS_BASE_MEMBERS)
    members["col"] = col_resolver
    return FrozenNamespace("polars", members)


def _validate_fstring_format_spec(node: ast.FormattedValue) -> None:
    """Reject dynamic or oversized f-string width/precision padding specifiers."""
    spec = node.format_spec
    if spec is None:
        return
    if not isinstance(spec, ast.JoinedStr):
        raise ValueError("Dynamic f-string format specifiers are not allowed")
    parts: list[str] = []
    for part in spec.values:
        if not isinstance(part, ast.Constant) or not isinstance(part.value, str):
            raise ValueError("Dynamic f-string format specifiers are not allowed")
        parts.append(part.value)
    spec_str = "".join(parts)
    for num_tok in re.findall(r"\d+", spec_str):
        if int(num_tok) > MAX_SAFE_FORMAT_WIDTH:
            raise ValueError(
                f"f-string format width/precision exceeds safe limit ({MAX_SAFE_FORMAT_WIDTH})"
            )


def validate_safe_expr_ast(expr_text: str) -> ast.Expression:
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
        elif isinstance(node, ast.FormattedValue):
            _validate_fstring_format_spec(node)
    return tree


class _SafePythonOpRewriter(ast.NodeTransformer):
    """Rewrite `**` and `<<` in validated Python expressions to bounded safe helpers."""

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:  # noqa: N802
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="__safe_pow__", ctx=ast.Load()),
                    args=[node.left, node.right],
                    keywords=[],
                ),
                node,
            )
        if isinstance(node.op, ast.LShift):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="__safe_lshift__", ctx=ast.Load()),
                    args=[node.left, node.right],
                    keywords=[],
                ),
                node,
            )
        return node


def _compile_validated_python_ast(tree: ast.Expression) -> Any:
    rewritten = _SafePythonOpRewriter().visit(copy.deepcopy(tree))
    ast.fix_missing_locations(rewritten)
    return compile(rewritten, "<python_expr>", "eval")


def compile_safe_python_expr(expr_text: str) -> Any:
    """Validate and compile a row-wise Python expression with restricted builtins."""
    tree = validate_safe_expr_ast(expr_text)
    return _compile_validated_python_ast(tree)


def _validate_polars_expr_ast(tree: ast.Expression) -> None:
    """Reject batch-resetting stateful Polars ops and unbounded memory-expansion calls."""
    validated_direct_pad_funcs: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in _BOUNDED_POLARS_PAD_ATTRS:
                width_node: ast.expr | None = node.args[0] if node.args else None
                if width_node is None:
                    for kw in node.keywords:
                        if kw.arg in ("length", "width", "n"):
                            width_node = kw.value
                            break
                if (
                    not isinstance(width_node, ast.Constant)
                    or isinstance(width_node.value, bool)
                    or not isinstance(width_node.value, int)
                    or width_node.value < 0
                    or width_node.value > MAX_SAFE_POLARS_PAD_WIDTH
                ):
                    raise ValueError(
                        f"Polars {node.func.attr!r} requires a constant int width in "
                        f"0..{MAX_SAFE_POLARS_PAD_WIDTH}"
                    )
                validated_direct_pad_funcs.add(id(node.func))
            elif node.func.attr == "fill_null":
                strat_node: ast.expr | None = node.args[1] if len(node.args) >= 2 else None
                if strat_node is None:
                    for kw in node.keywords:
                        if kw.arg == "strategy":
                            strat_node = kw.value
                            break
                if strat_node is not None:
                    if not isinstance(strat_node, ast.Constant) or strat_node.value in (
                        "forward",
                        "backward",
                    ):
                        raise ValueError(
                            "Stateful cross-row Polars fill_null strategy is not allowed in "
                            "65k-batch row expressions (resets at batch boundaries)"
                        )
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in _BLOCKED_POLARS_STATEFUL_ATTRS:
                raise ValueError(
                    f"Stateful cross-row Polars operation {node.attr!r} is not allowed in "
                    "65k-batch row expressions (resets at batch boundaries)"
                )
            if node.attr in _BLOCKED_POLARS_DOS_ATTRS:
                raise ValueError(t("engine.formulas.blocked_python_symbol", symbol=node.attr))
            if (
                node.attr in _BOUNDED_POLARS_PAD_ATTRS
                and id(node) not in validated_direct_pad_funcs
            ):
                raise ValueError(
                    f"Polars {node.attr!r} must be called directly with a constant int width in "
                    f"0..{MAX_SAFE_POLARS_PAD_WIDTH}"
                )


# ---------------------------------------------------------------------------
# Polars & Python Expression Evaluation
# ---------------------------------------------------------------------------


def build_polars_expr_from_text(
    expr_text: str,
    columns: Sequence[ColumnRef],
) -> tuple[pl.Expr, tuple[str, ...]]:
    """Evaluate a user Polars expression string with `c("Name")` & `col_A` helpers."""
    tree = validate_safe_expr_ast(expr_text)
    _validate_polars_expr_ast(tree)
    code_obj = _compile_validated_python_ast(tree)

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

    safe_pl = make_safe_polars_namespace(c)
    eval_env: dict[str, Any] = {
        "__builtins__": {},
        "pl": safe_pl,
        "c": c,
        "math": SAFE_MATH_NAMESPACE,
    }
    for idx, col in enumerate(columns):
        letter = excel_col_name(idx)
        key = f"col_{letter}"
        eval_env[key] = _track(col.col_id) if key in referenced_names else pl.col(col.col_id)

    result = eval(code_obj, eval_env)  # noqa: S307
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


def analyze_python_expr_columns(
    tree: ast.Expression,
    columns: Sequence[ColumnRef],
    source_col_id: str | None,
) -> tuple[tuple[ColumnRef, ...], list[tuple[str, str]], bool, bool]:
    """Static AST projection pushdown for `mode="python"` expressions.

    Returns `(needed_cols, letter_bindings, needs_row_dict, row_escapes)`:
    - `needed_cols`: minimal subset of `columns` actually referenced by the expression.
    - `letter_bindings`: `(excel_letter, col_id)` pairs referenced as bare identifiers (`A`, `B`).
    - `needs_row_dict`: True if `row` is referenced at all.
    - `row_escapes`: True if `row` is used outside static `row["Col"]` / `row.get("Col", ...)`.
    """
    by_name = {col.name: col for col in columns}
    by_id = {col.col_id: col for col in columns}
    by_letter = {excel_col_name(i): col for i, col in enumerate(columns)}

    safe_row_name_ids: set[int] = set()
    row_static_keys: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "row"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            safe_row_name_ids.add(id(node.value))
            row_static_keys.add(node.slice.value)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "row"
            and len(node.args) >= 1
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            safe_row_name_ids.add(id(node.func.value))
            row_static_keys.add(node.args[0].value)

    uses_row = False
    row_escapes = False
    uses_val = False
    letter_bindings: list[tuple[str, str]] = []
    seen_letters: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id == "row":
                uses_row = True
                if id(node) not in safe_row_name_ids:
                    row_escapes = True
            elif node.id == "val":
                uses_val = True
            elif node.id in by_letter and node.id not in seen_letters:
                seen_letters.add(node.id)
                letter_bindings.append((node.id, by_letter[node.id].col_id))

    if row_escapes:
        all_letters = [(excel_col_name(i), c.col_id) for i, c in enumerate(columns)]
        return tuple(columns), all_letters, True, True

    needed: list[ColumnRef] = []
    seen_cids: set[str] = set()

    def _add(col: ColumnRef | None) -> None:
        if col is not None and col.col_id not in seen_cids:
            seen_cids.add(col.col_id)
            needed.append(col)

    for _let, cid in letter_bindings:
        _add(by_id.get(cid))
    for k in row_static_keys:
        _add(by_name.get(k))
    if uses_val:
        if source_col_id is not None:
            _add(by_id.get(source_col_id))
        elif columns:
            _add(columns[0])

    return tuple(needed), letter_bindings, uses_row, False


def eval_python_batch(
    code_obj: Any,
    columns: Sequence[ColumnRef],
    col_data: dict[str, list[Any]],
    source_col_id: str | None,
    row_count: int,
    error_value: Any = "#FEHLER",
    *,
    letter_bindings: Sequence[tuple[str, str]] | None = None,
    needs_row_dict: bool = True,
    row_escapes: bool = True,
    cancel: CancelToken | None = None,
) -> list[Any]:
    """Evaluate a compiled Python row expression across a 65k batch with restricted builtins."""
    active_cols = [col for col in columns if col.col_id in col_data]
    col_names = [col.name for col in active_cols]
    col_lists = [col_data[col.col_id] for col in active_cols]
    if letter_bindings is not None:
        bound_letters = [
            (let, col_data[cid]) for let, cid in letter_bindings if cid in col_data
        ]
    else:
        bound_letters = [
            (excel_col_name(i), col_data[col.col_id])
            for i, col in enumerate(columns)
            if col.col_id in col_data
        ]
    src_vals = col_data.get(source_col_id) if source_col_id is not None else None
    default_list = col_lists[0] if col_lists else None

    # Single unified namespace so Python 3.11 comprehensions (which resolve outer names via
    # globals rather than locals) can access `row`, `val`, and column letters seamlessly.
    eval_ns: dict[str, Any] = {
        "__builtins__": SAFE_PYTHON_BUILTINS,
        "math": SAFE_MATH_NAMESPACE,
        "re": SAFE_RE_NAMESPACE,
        "datetime": SAFE_DATETIME_NAMESPACE,
        "__safe_pow__": _safe_pow,
        "__safe_lshift__": _safe_lshift,
    }
    out: list[Any] = [None] * row_count
    shared_row_dict: dict[str, Any] = {}
    if needs_row_dict:
        eval_ns["row"] = shared_row_dict

    for r in range(row_count):
        if (r & 4095) == 0 and cancel is not None:
            cancel.raise_if_cancelled()
        if needs_row_dict:
            if row_escapes:
                row_dict: dict[str, Any] = {}
                eval_ns["row"] = row_dict
            else:
                row_dict = shared_row_dict
            for i, cname in enumerate(col_names):
                row_dict[cname] = col_lists[i][r]
        for let, clist in bound_letters:
            eval_ns[let] = clist[r]
        if src_vals is not None:
            eval_ns["val"] = src_vals[r]
        elif default_list is not None:
            eval_ns["val"] = default_list[r]
        else:
            eval_ns["val"] = None
        try:
            out[r] = eval(code_obj, eval_ns)  # noqa: S307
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
    precompute: tuple[pl.Expr, ...] = (),
    date_precompute: tuple[tuple[str, str, str], ...] = (),
    cond_agg_lookups: tuple[ConditionalAggLookup, ...] = (),
    date_format_hints: dict[str, list[str]] | None = None,
    cancel: CancelToken | None = None,
) -> pl.Series | list[Any]:
    """Evaluate a compiled Polars expression via `.lazy()` (Polars CSE) + precompute staging.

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

    if not precompute and not date_precompute and not cond_agg_lookups:
        # Backwards-compatibility: auto-resolve `__fpc_*` aliases when legacy callers pass
        # `compiled.expr` / `compiled.err_expr` without forwarding `precompute` / lookups.
        root_names: set[str] = set(expr.meta.root_names())
        if err_expr is not None:
            root_names.update(err_expr.meta.root_names())
        missing_fpc = [r for r in root_names if r.startswith("__fpc_") and r not in df.columns]
        if missing_fpc:
            auto_pre: list[pl.Expr] = []
            auto_dates: list[tuple[str, str, str]] = []
            auto_lookups: list[ConditionalAggLookup] = []
            seen_aliases: set[str] = set()
            seen_lk_ids: set[int] = set()

            def _add_fpc_alias(alias: str) -> None:
                if alias in seen_aliases:
                    return
                seen_aliases.add(alias)
                if alias.startswith("__fpc_err_"):
                    cid = alias[len("__fpc_err_") :]
                    if cid in df.columns:
                        s = pl.col(cid).cast(pl.String, strict=False)
                        auto_pre.append(
                            pl.when(s.is_in(_CALC_ERROR_LIST)).then(s).otherwise(None).alias(alias)
                        )
                elif alias.startswith("__fpc_num_"):
                    cid = alias[len("__fpc_num_") :]
                    if cid in df.columns:
                        auto_pre.append(build_parse_float_expr(pl.col(cid)).alias(alias))
                elif alias.startswith("__fpc_blank_"):
                    cid = alias[len("__fpc_blank_") :]
                    if cid in df.columns:
                        s = pl.col(cid).cast(pl.String, strict=False).str.strip_chars()
                        auto_pre.append(
                            (pl.col(cid).is_null() | (s.str.len_chars() == 0)).alias(alias)
                        )
                elif alias.startswith("__fpc_date_"):
                    cid = alias[len("__fpc_date_") :]
                    if cid in df.columns:
                        dt = df.schema[cid]
                        kind = "num" if dt.is_numeric() else ("bool" if dt == pl.Boolean else "any")
                        auto_dates.append((alias, cid, kind))
                elif alias.startswith(("__fpc_cagg_val_", "__fpc_cagg_err_")):
                    lk = lookup_active_cond_agg(alias)
                    if lk is not None and id(lk) not in seen_lk_ids:
                        seen_lk_ids.add(id(lk))
                        # Topological post-order: resolve inner lookup dependencies before outer
                        for sub_r in lk.crit_expr.meta.root_names():
                            if sub_r.startswith("__fpc_") and sub_r not in df.columns:
                                _add_fpc_alias(sub_r)
                        auto_lookups.append(lk)

            for m_alias in missing_fpc:
                _add_fpc_alias(m_alias)
            if auto_pre:
                precompute = tuple(auto_pre)
            if auto_dates:
                date_precompute = tuple(auto_dates)
            if auto_lookups:
                cond_agg_lookups = tuple(auto_lookups)

    computed_aliases: set[str] = set()
    if date_precompute:
        date_series: list[pl.Series] = []
        for alias, col_id, kind in date_precompute:
            if col_id in df.columns:
                hint = (
                    date_format_hints.setdefault(col_id, [])
                    if date_format_hints is not None
                    else None
                )
                d_s = parse_calc_date_series_adaptive(df[col_id], kind, format_hint=hint).alias(
                    alias
                )
                date_series.append(d_s)
                computed_aliases.add(alias)
        if date_series:
            df = df.with_columns(date_series)

    rem_precompute = (
        [e for e in precompute if e.meta.output_name() not in computed_aliases]
        if computed_aliases
        else list(precompute)
    )

    if cond_agg_lookups:
        if rem_precompute:
            df = df.lazy().with_columns(rem_precompute).collect()
            rem_precompute = []
        for lk in cond_agg_lookups:
            v_s, e_s = lk.apply_to_batch(df, cancel=cancel)
            df = df.with_columns([v_s, e_s])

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

    lf = df.lazy()
    if rem_precompute:
        lf = lf.with_columns(rem_precompute)

    if err_expr is None:
        res_series = _maybe_norm_series(lf.select(expr.alias("__out__")).collect()["__out__"])
        return _ensure_len(res_series)

    res_df = lf.select([expr.alias("__out__"), err_expr.alias("__err__")]).collect()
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
        err_v if err_v is not None else (normalize_scalar(out_v) if normalize_int else out_v)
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
    precompute: tuple[pl.Expr, ...] = (),
    date_precompute: tuple[tuple[str, str, str], ...] = (),
    cond_agg_lookups: tuple[ConditionalAggLookup, ...] = (),
    date_format_hints: dict[str, list[str]] | None = None,
    cancel: CancelToken | None = None,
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
        precompute=precompute,
        date_precompute=date_precompute,
        cond_agg_lookups=cond_agg_lookups,
        date_format_hints=date_format_hints,
        cancel=cancel,
    )
    return res.to_list() if isinstance(res, pl.Series) else res


# ---------------------------------------------------------------------------
# Preview & Streaming Apply Helpers
# ---------------------------------------------------------------------------


def values_to_arrow_array(values: Sequence[Any], arrow_type: pa.DataType) -> pa.Array:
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


def _series_to_str_for_mix(s: pl.Series) -> pl.Series:
    if s.dtype == pl.String:
        return s
    if s.dtype == pl.Boolean:
        return (
            pl.DataFrame({"_v": s})
            .lazy()
            .select(
                pl.when(pl.col("_v"))
                .then(pl.lit("True"))
                .when(~pl.col("_v"))
                .then(pl.lit("False"))
                .otherwise(None)
                .alias("_v")
            )
            .collect()["_v"]
        )
    return s.cast(pl.String, strict=False)


def mix_visible_series_polars(
    comp_s: pl.Series,
    orig_s: pl.Series | None,
    sub_mask: np.ndarray,
) -> pl.Series:
    """Mix computed and original batch Series using Polars `pl.when(sub_mask)` (no `.to_list()`)."""
    mask_s = pl.Series("__vis__", sub_mask)
    if orig_s is None:
        return (
            pl.DataFrame({"__c__": comp_s, "__m__": mask_s})
            .lazy()
            .select(pl.when(pl.col("__m__")).then(pl.col("__c__")).otherwise(None).alias("__out__"))
            .collect()["__out__"]
        )
    c_dt = comp_s.dtype
    o_dt = orig_s.dtype
    if c_dt == o_dt or c_dt == pl.Null or o_dt == pl.Null:
        c_eff, o_eff = comp_s, orig_s
    elif c_dt.is_numeric() and o_dt.is_numeric():
        needs_str = False
        for int_cand, flt_cand in ((comp_s, orig_s), (orig_s, comp_s)):
            if int_cand.dtype.is_integer() and flt_cand.dtype.is_float():
                nn = int_cand.drop_nulls()
                if len(nn) > 0 and bool((nn.cast(pl.Int64).abs() > MAX_SAFE_FLOAT_INT).any()):
                    needs_str = True
                    break
        if needs_str:
            c_eff = _series_to_str_for_mix(comp_s)
            o_eff = _series_to_str_for_mix(orig_s)
        else:
            c_eff = comp_s.cast(pl.Float64, strict=False)
            o_eff = orig_s.cast(pl.Float64, strict=False)
    else:
        c_eff = _series_to_str_for_mix(comp_s)
        o_eff = _series_to_str_for_mix(orig_s)
    return (
        pl.DataFrame({"__c__": c_eff, "__o__": o_eff, "__m__": mask_s})
        .lazy()
        .select(
            pl.when(pl.col("__m__")).then(pl.col("__c__")).otherwise(pl.col("__o__")).alias("__out__")
        )
        .collect()["__out__"]
    )


def extract_fallback_cell_refs(
    formula: str,
    n_cols: int,
) -> tuple[tuple[int, ...], int, int, tuple[tuple[int, int], ...]]:
    """Inspect AST cell refs to enable batch column preloading for row-by-row Calc fallback."""
    try:
        tree = parse_calc_formula(formula)
    except CalcError:
        return (), 0, 0, ()

    rel_cols: set[int] = set()
    abs_cells: set[tuple[int, int]] = set()
    min_r_off: int | None = None
    max_r_off: int | None = None

    def _walk(node: CalcNode) -> None:
        nonlocal min_r_off, max_r_off
        if isinstance(node, CellRefNode):
            if 0 <= node.col_idx < n_cols:
                if node.abs_row:
                    if node.row_idx >= 0:
                        abs_cells.add((node.col_idx, node.row_idx))
                else:
                    rel_cols.add(node.col_idx)
                    if min_r_off is None or node.row_idx < min_r_off:
                        min_r_off = node.row_idx
                    if max_r_off is None or node.row_idx > max_r_off:
                        max_r_off = node.row_idx
        elif isinstance(node, UnaryOpNode):
            _walk(node.operand)
        elif isinstance(node, BinOpNode):
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, FuncCallNode):
            for a in node.args:
                _walk(a)

    _walk(tree)
    return (
        tuple(sorted(rel_cols)),
        min_r_off if min_r_off is not None else 0,
        max_r_off if max_r_off is not None else 0,
        tuple(sorted(abs_cells)),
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
    compiler_cls: type[FormulaCompiler] | None = None,
    validate_syntax_fn: Callable[[str], str | None] | None = None,
    evaluate_calc_fn: Callable[..., Any] | None = None,
) -> list[tuple[Any, Any]]:
    """Evaluate `expr_text` on the first `sample_rows` visible rows -> `[(before, after), ...]`."""
    if cancel is not None:
        cancel.raise_if_cancelled()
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
        if compiler_cls is None or validate_syntax_fn is None or evaluate_calc_fn is None:
            from csv_editor.engine.formulas import (
                FormulaCompiler as FacadeFormulaCompiler,
            )
            from csv_editor.engine.formulas import (
                evaluate_calc_formula,
                validate_calc_formula_syntax,
            )

            eff_compiler_cls: type[FormulaCompiler] = compiler_cls or FacadeFormulaCompiler
            eff_validate = validate_syntax_fn or validate_calc_formula_syntax
            eff_eval = evaluate_calc_fn or evaluate_calc_formula
        else:
            eff_compiler_cls = compiler_cls
            eff_validate = validate_syntax_fn
            eff_eval = evaluate_calc_fn

        syntax_err = eff_validate(expr_text)
        if syntax_err is not None:
            raise ValueError(syntax_err)
        compiler = eff_compiler_cls(snapshot, overlay, temp_store)
        if cancel is not None:
            cancel.raise_if_cancelled()
        compiled = compiler.try_compile(
            expr_text, source_row=None, preview_pids=pids, cancel=cancel
        )
        if compiled is not None:
            try:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                col_map = {c.col_id: c for c in snapshot.columns}
                ref_cols = tuple(col_map[cid] for cid in compiled.referenced_col_ids)
                after_vals = eval_batch_polars_expr(
                    compiled.expr,
                    ref_cols,
                    pids,
                    overlay,
                    temp_store,
                    err_expr=compiled.err_expr,
                    normalize_int=compiled.normalize_int,
                    precompute=compiled.precompute,
                    date_precompute=compiled.date_precompute,
                    cond_agg_lookups=compiled.cond_agg_lookups,
                )
            finally:
                compiled.close()
        else:
            after_vals = []
            for r in range(n_rows):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                after_vals.append(
                    eff_eval(expr_text, snapshot, overlay, temp_store, row_shift=r)
                )
    elif mode == "polars":
        if cancel is not None:
            cancel.raise_if_cancelled()
        pl_expr, ref_ids = build_polars_expr_from_text(expr_text, snapshot.columns)
        col_map = {c.col_id: c for c in snapshot.columns}
        ref_cols = tuple(col_map[cid] for cid in ref_ids)
        if cancel is not None:
            cancel.raise_if_cancelled()
        after_vals = eval_batch_polars_expr(pl_expr, ref_cols, pids, overlay, temp_store)
    elif mode == "python":
        if cancel is not None:
            cancel.raise_if_cancelled()
        py_tree = validate_safe_expr_ast(expr_text)
        code_obj = _compile_validated_python_ast(py_tree)
        py_needed_cols, py_letter_bindings, py_needs_row, py_row_escapes = (
            analyze_python_expr_columns(py_tree, snapshot.columns, before_col.col_id)
        )
        col_data = (
            read_columns_for_physical_ids(py_needed_cols, pids, temp_store, overlay=overlay)
            if py_needed_cols
            else {}
        )
        if cancel is not None:
            cancel.raise_if_cancelled()
        after_vals = eval_python_batch(
            code_obj,
            py_needed_cols,
            col_data,
            source_col_id=before_col.col_id,
            row_count=len(pids),
            letter_bindings=py_letter_bindings,
            needs_row_dict=py_needs_row,
            row_escapes=py_row_escapes,
            cancel=cancel,
        )
    else:
        raise ValueError(f"Unsupported expression mode: {mode!r}")

    return list(zip(before_vals, after_vals, strict=True))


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
    compiler_cls: type[FormulaCompiler] | None = None,
    evaluate_calc_fn: Callable[..., Any] | None = None,
    read_single_cell_fn: Callable[..., Any] | None = None,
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
    compiled_calc: CompiledFormula | None = None
    pl_expr: pl.Expr | None = None
    pl_err_expr: pl.Expr | None = None
    pl_normalize_int: bool = False
    pl_precompute: tuple[pl.Expr, ...] = ()
    pl_date_precompute: tuple[tuple[str, str, str], ...] = ()
    pl_cond_agg_lookups: tuple[ConditionalAggLookup, ...] = ()
    ref_cols: tuple[ColumnRef, ...] = ()
    py_code: Any = None
    py_needed_cols: tuple[ColumnRef, ...] = ()
    py_letter_bindings: list[tuple[str, str]] = []
    py_needs_row_dict: bool = True
    py_row_escapes: bool = True

    unfiltered_snap: TableSnapshot | None = (
        replace(snapshot, view_row_ids_path=None, visible_rows=snapshot.total_rows)
        if (not only_visible and snapshot.view_row_ids_path is not None)
        else None
    )
    eval_snap = unfiltered_snap if unfiltered_snap is not None else snapshot

    eff_eval: Callable[..., Any] | None = evaluate_calc_fn
    eff_read_cell: Callable[..., Any] | None = read_single_cell_fn

    py_val_col_id = (
        overwrite_col_id
        if overwrite_col_id is not None
        else (snapshot.columns[0].col_id if snapshot.columns else None)
    )
    if mode == "calc":
        if compiler_cls is None or eff_eval is None or eff_read_cell is None:
            from csv_editor.engine.formulas import (
                FormulaCompiler as FacadeFormulaCompiler,
            )
            from csv_editor.engine.formulas import (
                evaluate_calc_formula,
                read_single_cell,
            )

            eff_compiler_cls: type[FormulaCompiler] = compiler_cls or FacadeFormulaCompiler
            eff_eval = eff_eval or evaluate_calc_formula
            eff_read_cell = eff_read_cell or read_single_cell
        else:
            eff_compiler_cls = compiler_cls

        compiler = eff_compiler_cls(eval_snap, overlay, temp_store)
        compiled_calc = compiler.try_compile(
            expr_text, source_row=None, allow_string_coercion=True, cancel=cancel
        )
        if compiled_calc is not None:
            pl_expr = compiled_calc.expr
            pl_err_expr = compiled_calc.err_expr
            pl_normalize_int = compiled_calc.normalize_int
            pl_precompute = compiled_calc.precompute
            pl_date_precompute = compiled_calc.date_precompute
            pl_cond_agg_lookups = compiled_calc.cond_agg_lookups
            ref_cols = tuple(col_map[cid] for cid in compiled_calc.referenced_col_ids)
    elif mode == "polars":
        pl_expr, ref_ids = build_polars_expr_from_text(expr_text, snapshot.columns)
        ref_cols = tuple(col_map[cid] for cid in ref_ids)
    elif mode == "python":
        py_tree = validate_safe_expr_ast(expr_text)
        py_code = _compile_validated_python_ast(py_tree)
        py_needed_cols, py_letter_bindings, py_needs_row_dict, py_row_escapes = (
            analyze_python_expr_columns(py_tree, snapshot.columns, py_val_col_id)
        )
    else:
        raise ValueError(f"Unsupported expression mode: {mode!r}")

    try:
        # Optional visible-row mask when `only_visible=True` and filter is active
        vis_mask: np.ndarray | None = None
        if (
            only_visible
            and snapshot.view_row_ids_path is not None
            and snapshot.physical_row_count > 0
        ):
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
        target_arrow_type: pa.DataType = pa.large_string()

        # Build visual-row mapping for non-vectorizable Calc formulas & collect inserted rows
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
                ins_offs = np.flatnonzero(chunk >= INSERTED_ROW_BIT)
                for off_val in ins_offs:
                    off_i = int(off_val)
                    inserted_vis_entries.append((vpos + off_i, int(chunk[off_i])))
                if phys_to_vis_vrow is not None:
                    valid_offs = np.flatnonzero(chunk < phys_count)
                    if valid_offs.size > 0:
                        phys_to_vis_vrow[chunk[valid_offs]] = vpos + valid_offs
                vpos += int(chunk.size)

        # Pre-extract fallback cell ref info once for non-vectorizable Calc formulas
        fb_rel_cols: tuple[int, ...] = ()
        fb_min_off = 0
        fb_max_off = 0
        fb_abs_cache: dict[tuple[int, int], Any] = {}
        if need_calc_map:
            assert eff_read_cell is not None
            fb_rel_cols, fb_min_off, fb_max_off, fb_abs_coords = extract_fallback_cell_refs(
                expr_text, len(eval_snap.columns)
            )
            for ac_idx, ar_idx in fb_abs_coords:
                fb_abs_cache[(ac_idx, ar_idx)] = eff_read_cell(
                    ac_idx, ar_idx, eval_snap, overlay, temp_store
                )

        date_format_hints: dict[str, list[str]] = {}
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
                    sub_mask: np.ndarray | None = (
                        vis_mask[b_start : b_start + expected] if vis_mask is not None else None
                    )

                    # Fast zero-copy skip when `only_visible=True` and batch has 0 visible rows
                    if sub_mask is not None and not np.any(sub_mask):
                        if overwrite_col is not None:
                            batch_series = read_columns_as_polars_frame(
                                (overwrite_col,),
                                pids,
                                temp_store,
                                overlay=overlay,
                                use_cache=use_batch_cache,
                            )[overwrite_col.col_id]
                        else:
                            batch_series = pl.repeat(
                                None, expected, dtype=pl.Null, eager=True
                            ).alias("__out__")
                    elif pl_expr is not None:
                        res = eval_batch_polars_series(
                            pl_expr,
                            ref_cols,
                            pids,
                            overlay,
                            temp_store,
                            err_expr=pl_err_expr,
                            normalize_int=pl_normalize_int,
                            use_cache=use_batch_cache,
                            precompute=pl_precompute,
                            date_precompute=pl_date_precompute,
                            cond_agg_lookups=pl_cond_agg_lookups,
                            date_format_hints=date_format_hints,
                            cancel=cancel,
                        )
                        if isinstance(res, pl.Series):
                            batch_series = res
                        else:
                            vals = res
                    elif mode == "python":
                        col_data = (
                            read_columns_for_physical_ids(
                                py_needed_cols,
                                pids,
                                temp_store,
                                overlay=overlay,
                                use_cache=use_batch_cache,
                            )
                            if py_needed_cols
                            else {}
                        )
                        vals = eval_python_batch(
                            py_code,
                            py_needed_cols,
                            col_data,
                            source_col_id=py_val_col_id,
                            row_count=expected,
                            letter_bindings=py_letter_bindings,
                            needs_row_dict=py_needs_row_dict,
                            row_escapes=py_row_escapes,
                            cancel=cancel,
                        )
                    else:
                        assert eff_eval is not None and eff_read_cell is not None
                        n_eval_cols = len(eval_snap.columns)
                        vis_rows_total = eval_snap.visible_rows
                        preloaded_by_cidx: dict[int, list[Any]] = {}
                        win_start = 0
                        win_end = 0
                        if phys_to_vis_vrow is None and fb_rel_cols:
                            w_s = max(0, b_start + fb_min_off)
                            w_e = min(vis_rows_total, b_start + expected + fb_max_off)
                            if w_e > w_s and (w_e - w_s) <= BATCH_SIZE + 256:
                                win_start, win_end = w_s, w_e
                                p_cols = tuple(eval_snap.columns[ci] for ci in fb_rel_cols)
                                p_data = read_columns_for_physical_ids(
                                    p_cols,
                                    range(win_start, win_end),
                                    temp_store,
                                    overlay=overlay,
                                    use_cache=False,
                                )
                                for ci in fb_rel_cols:
                                    preloaded_by_cidx[ci] = p_data[eval_snap.columns[ci].col_id]

                        def _fast_cell_reader(
                            c_idx: int,
                            r_idx: int,
                            _n_cols: int = n_eval_cols,
                            _vis_total: int = vis_rows_total,
                            _ws: int = win_start,
                            _we: int = win_end,
                            _pre: dict[int, list[Any]] = preloaded_by_cidx,
                            _rc: Callable[..., Any] = eff_read_cell,
                        ) -> Any:
                            if c_idx < 0 or c_idx >= _n_cols or r_idx < 0:
                                raise CalcError(ERR_REF, t("engine.formulas.err_invalid_ref"))
                            if r_idx >= _vis_total:
                                return None
                            abs_key = (c_idx, r_idx)
                            if abs_key in fb_abs_cache:
                                return fb_abs_cache[abs_key]
                            col_buf = _pre.get(c_idx)
                            if col_buf is not None and _ws <= r_idx < _we:
                                return col_buf[r_idx - _ws]
                            return _rc(c_idx, r_idx, eval_snap, overlay, temp_store)

                        if phys_to_vis_vrow is None:
                            vals = [None] * expected
                            for i in range(expected):
                                if (i & 1023) == 0 and cancel is not None:
                                    cancel.raise_if_cancelled()
                                vals[i] = eff_eval(
                                    expr_text,
                                    eval_snap,
                                    overlay,
                                    temp_store,
                                    row_shift=b_start + i,
                                    _cell_reader=_fast_cell_reader,
                                )
                        else:
                            vals = [None] * expected
                            orig_fallback: list[Any] | None = None
                            for i in range(expected):
                                if (i & 1023) == 0 and cancel is not None:
                                    cancel.raise_if_cancelled()
                                pid_i = b_start + i
                                vrow_i = int(phys_to_vis_vrow[pid_i])
                                if vrow_i >= 0:
                                    vals[i] = eff_eval(
                                        expr_text,
                                        eval_snap,
                                        overlay,
                                        temp_store,
                                        row_shift=vrow_i,
                                        _cell_reader=_fast_cell_reader,
                                    )
                                elif (
                                    not only_visible
                                    and phys_to_base_vrow is not None
                                    and unfiltered_snap is not None
                                    and int(phys_to_base_vrow[pid_i]) >= 0
                                ):
                                    vals[i] = eff_eval(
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

                    # Preserve non-visible rows if `only_visible=True` (partial batch)
                    if sub_mask is not None and np.any(sub_mask) and not np.all(sub_mask):
                        if batch_series is not None:
                            orig_s = (
                                read_columns_as_polars_frame(
                                    (overwrite_col,),
                                    pids,
                                    temp_store,
                                    overlay=overlay,
                                    use_cache=use_batch_cache,
                                )[overwrite_col.col_id]
                                if overwrite_col is not None
                                else None
                            )
                            batch_series = mix_visible_series_polars(
                                batch_series, orig_s, sub_mask
                            )
                        else:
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
                            target_arrow_type = to_sidecar_arrow_type(
                                infer_arrow_type_from_sample(vals)
                            )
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
            eval_snap_inner: TableSnapshot,
        ) -> None:
            if not entries:
                return
            for start_i in range(0, len(entries), BATCH_SIZE):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                sub = entries[start_i : start_i + BATCH_SIZE]
                ins_pids = [pid_i for _, pid_i in sub]
                if pl_expr is not None:
                    ins_vals = eval_batch_polars_expr(
                        pl_expr,
                        ref_cols,
                        ins_pids,
                        overlay,
                        temp_store,
                        err_expr=pl_err_expr,
                        normalize_int=pl_normalize_int,
                        precompute=pl_precompute,
                        date_precompute=pl_date_precompute,
                        cond_agg_lookups=pl_cond_agg_lookups,
                        date_format_hints=date_format_hints,
                        cancel=cancel,
                    )
                elif mode == "python":
                    col_data = (
                        read_columns_for_physical_ids(
                            py_needed_cols, ins_pids, temp_store, overlay=overlay
                        )
                        if py_needed_cols
                        else {}
                    )
                    ins_vals = eval_python_batch(
                        py_code,
                        py_needed_cols,
                        col_data,
                        source_col_id=py_val_col_id,
                        row_count=len(ins_pids),
                        letter_bindings=py_letter_bindings,
                        needs_row_dict=py_needs_row_dict,
                        row_escapes=py_row_escapes,
                        cancel=cancel,
                    )
                else:
                    assert eff_eval is not None
                    ins_vals = [
                        eff_eval(
                            expr_text, eval_snap_inner, overlay, temp_store, row_shift=vrow_i
                        )
                        for vrow_i, _ in sub
                    ]
                for (_, pid_i), val_i in zip(sub, ins_vals, strict=True):
                    inserted_updates[pid_i] = val_i

        _eval_inserted_group(inserted_vis_entries, eval_snap)
    finally:
        if compiled_calc is not None:
            compiled_calc.close()

    if phys_count == 0 and inserted_updates:
        target_arrow_type = infer_arrow_type_from_sample(list(inserted_updates.values()))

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
            dtype=arrow_to_polars_type(target_arrow_type),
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
            dtype=arrow_to_polars_type(target_arrow_type),
        )
        new_cols = (*snapshot.columns, new_ref)

    progress(100, t("engine.formulas.done", name=new_ref.name))
    return new_cols, cur_overlay
