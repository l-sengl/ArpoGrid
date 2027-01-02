"""Streaming & O(N) hash-aggregated Calc conditional aggregates (Phase 34e).

Implements LibreOffice Calc `COUNTIF` / `ZÄHLENWENN`, `SUMIF` / `SUMMEWENN`, and
`AVERAGEIF` / `MITTELWERTWENN` strictly within the 65,536-row batch / `TempStore`
architecture:
- Single-cell evaluation streams 65k batches with projection pushdown.
- Column-wide evaluation (`=ZÄHLENWENN($A:$A; A2)`, `=SUMMEWENN($A:$A; A2; $B:$B)`)
  runs a single O(N) 65k-batch Polars hash aggregation and emits an O(1) vectorized
  `replace_strict` lookup expression — never O(N^2).

No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

import gc
import math
import re
import weakref
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import pyarrow as pa

from csv_editor.engine._out_of_core import compute_ooc_key_budget_bytes, scan_ipc_no_mmap
from csv_editor.engine.calc_parser import (
    ERR_DIV0,
    ERR_NUM,
    ERR_VALUE,
    CalcError,
    is_calc_error_value,
)
from csv_editor.engine.exporter import (
    read_columns_as_polars_frame,
    read_row_ids_slice_numpy,
)
from csv_editor.engine.numbers import build_parse_float_expr, parse_number_scalar
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import ManagedIpcWriter, TempStore
from csv_editor.engine.types import BATCH_SIZE, CancelToken, ColumnRef, TableSnapshot
from csv_editor.i18n import t

CondAggKind = Literal["COUNTIF", "SUMIF", "AVERAGEIF"]
_OP_PREFIXES: tuple[str, ...] = ("<>", "<=", ">=", "<", ">", "=")
_DYNAMIC_CRIT_RE: str = r"^(?:<>|<=|>=|<|>|=)|[*?]|~[~*?]"
_DYNAMIC_CRIT_TOKENS: tuple[str, ...] = ("<", ">", "=", "*", "?", "~")
_MAYBE_NUM_KEY_RE: str = r"^\s*[0-9+\-.,]"
_MAYBE_BOOL_KEY_RE: str = r"^\s*(?i:true|false|wahr|falsch)\s*$"
_IN_RAM_JOIN_MAX_BYTES: int = 12 * 1024 * 1024
MAX_WILDCARD_PATTERN_LEN: int = 1_024
MAX_WILDCARD_STAR_COUNT: int = 32
_COMPACT_PARTIALS_THRESHOLD: int = 8
_HASH_SEED: int = 0x517CC1B7


def _partition_id_expr(key_col: str, num_parts: int) -> pl.Expr:
    """Deterministic Polars hash partition index in `[0, num_parts - 1]`."""
    return (pl.col(key_col).hash(seed=_HASH_SEED) % num_parts).cast(pl.UInt16)


def _safe_remove_scratch_list(temp_store: TempStore, paths: list[Path]) -> None:
    for path in list(paths):
        _safe_remove_scratch(temp_store, path)
    paths.clear()


def has_unescaped_wildcards(pattern: str) -> bool:
    """Return True if `pattern` contains an unescaped Calc `*` or `?` wildcard."""
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "~" and i + 1 < n and pattern[i + 1] in ("*", "?", "~"):
            i += 2
            continue
        if ch in ("*", "?"):
            return True
        i += 1
    return False


def unescape_calc_wildcards(pattern: str) -> str:
    """Resolve `~*`, `~?`, `~~` escapes into literal characters."""
    out: list[str] = []
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "~" and i + 1 < n and pattern[i + 1] in ("*", "?", "~"):
            out.append(pattern[i + 1])
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def wildcard_to_regex(pattern: str, *, anchor: bool = True) -> str:
    """Convert Calc `*`/`?` (with `~` escape) wildcard pattern into a case-insensitive regex."""
    if len(pattern) > MAX_WILDCARD_PATTERN_LEN:
        raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
    parts: list[str] = []
    star_count = 0
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "~" and i + 1 < n and pattern[i + 1] in ("*", "?", "~"):
            parts.append(re.escape(pattern[i + 1]))
            i += 2
            continue
        if ch == "*":
            # Collapse consecutive unescaped `*` to prevent exponential regex backtracking
            while i + 1 < n and pattern[i + 1] == "*":
                i += 1
            star_count += 1
            if star_count > MAX_WILDCARD_STAR_COUNT:
                raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
            parts.append(".*")
        elif ch == "?":
            parts.append(".")
        else:
            parts.append(re.escape(ch))
        i += 1
    body = "".join(parts)
    if anchor:
        return f"^(?is:{body})$"
    return f"(?is:{body})"


def _tokenize_calc_wildcard(pattern: str) -> list[tuple[str, str]]:
    """Tokenize Calc wildcard pattern into `('star', '')`, `('any', '')`, or `('lit', ch)`."""
    if len(pattern) > MAX_WILDCARD_PATTERN_LEN:
        raise CalcError(ERR_VALUE, t("engine.formulas.err_invalid_value"))
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "~" and i + 1 < n and pattern[i + 1] in ("*", "?", "~"):
            tokens.append(("lit", pattern[i + 1].lower()))
            i += 2
            continue
        if ch == "*":
            if not tokens or tokens[-1][0] != "star":
                tokens.append(("star", ""))
        elif ch == "?":
            tokens.append(("any", ""))
        else:
            tokens.append(("lit", ch.lower()))
        i += 1
    return tokens


def search_calc_wildcard(pattern: str, text: str) -> int:
    """Find 0-based earliest start index of Calc wildcard `pattern` in `text` without ReDoS.

    Runs in guaranteed polynomial time (zero catastrophic backtracking) using standard
    wildcard greedy-star matching (`*` matches 0+ chars, `?` matches 1 char, case-insensitive).
    Returns `-1` if no match exists.
    """
    tokens = _tokenize_calc_wildcard(pattern)
    if not tokens:
        return 0
    hay = text.lower()
    hlen = len(hay)
    tlen = len(tokens)

    def _matches_from(start: int) -> bool:
        ti = 0
        hi = start
        star_ti = -1
        star_hi = -1
        while ti < tlen:
            kind, lit = tokens[ti]
            if kind == "star":
                star_ti = ti
                star_hi = hi
                ti += 1
            elif hi < hlen and (kind == "any" or hay[hi] == lit):
                ti += 1
                hi += 1
            elif star_ti != -1 and star_hi < hlen:
                star_hi += 1
                hi = star_hi
                ti = star_ti + 1
            else:
                return False
        return True

    for start_pos in range(hlen + 1):
        if _matches_from(start_pos):
            return start_pos
    return -1


@dataclass(frozen=True, slots=True)
class ParsedCriteria:
    """Structured representation of a LibreOffice Calc COUNTIF/SUMIF criteria value."""

    mode: Literal[
        "empty",
        "not_empty",
        "bool",
        "num_cmp",
        "text_eq",
        "text_ne",
        "text_cmp",
        "wildcard",
        "not_wildcard",
    ]
    op: str = "="
    num_val: float | None = None
    text_val: str = ""
    bool_val: bool = False
    regex_pat: str = ""


def parse_criteria(crit: Any) -> ParsedCriteria:
    """Parse a Calc criteria scalar (`'>10'`, `'<=0'`, `'<>foo'`, `'*abc*'`, `42`, `''`)."""
    if is_calc_error_value(crit):
        return ParsedCriteria(mode="text_eq", text_val=str(crit).lower())
    if crit is None or (isinstance(crit, str) and crit == ""):
        return ParsedCriteria(mode="empty")
    if isinstance(crit, bool):
        return ParsedCriteria(mode="bool", bool_val=crit)
    if isinstance(crit, (int, float)):
        f = float(crit)
        if not math.isfinite(f):
            return ParsedCriteria(mode="text_eq", text_val=str(crit).lower())
        return ParsedCriteria(mode="num_cmp", op="=", num_val=0.0 if f == 0.0 else f)

    s = str(crit)
    for op in _OP_PREFIXES:
        if s.startswith(op):
            rhs = s[len(op) :]
            if rhs == "":
                if op == "=":
                    return ParsedCriteria(mode="empty")
                if op == "<>":
                    return ParsedCriteria(mode="not_empty")
                return ParsedCriteria(mode="text_cmp", op=op, text_val="")
            if op in ("=", "<>"):
                if has_unescaped_wildcards(rhs):
                    pat = wildcard_to_regex(rhs, anchor=True)
                    return ParsedCriteria(
                        mode="wildcard" if op == "=" else "not_wildcard",
                        op=op,
                        regex_pat=pat,
                    )
                rhs_num = parse_number_scalar(rhs)
                if rhs_num is not None and math.isfinite(float(rhs_num)):
                    f = float(rhs_num)
                    return ParsedCriteria(
                        mode="num_cmp", op=op, num_val=0.0 if f == 0.0 else f
                    )
                unesc = unescape_calc_wildcards(rhs)
                rhs_up = unesc.strip().upper()
                if rhs_up in ("TRUE", "WAHR"):
                    return ParsedCriteria(mode="bool", op=op, bool_val=True)
                if rhs_up in ("FALSE", "FALSCH"):
                    return ParsedCriteria(mode="bool", op=op, bool_val=False)
                return ParsedCriteria(
                    mode="text_eq" if op == "=" else "text_ne",
                    op=op,
                    text_val=unesc.lower(),
                )
            # Relational operator: <, <=, >, >=
            rhs_num = parse_number_scalar(rhs)
            if rhs_num is not None and math.isfinite(float(rhs_num)):
                f = float(rhs_num)
                return ParsedCriteria(mode="num_cmp", op=op, num_val=0.0 if f == 0.0 else f)
            return ParsedCriteria(mode="text_cmp", op=op, text_val=rhs.lower())

    # Plain string (no operator prefix)
    if has_unescaped_wildcards(s):
        return ParsedCriteria(mode="wildcard", op="=", regex_pat=wildcard_to_regex(s, anchor=True))
    plain_num = parse_number_scalar(s)
    if plain_num is not None and math.isfinite(float(plain_num)):
        f = float(plain_num)
        return ParsedCriteria(mode="num_cmp", op="=", num_val=0.0 if f == 0.0 else f)
    plain_unesc = unescape_calc_wildcards(s)
    plain_up = plain_unesc.strip().upper()
    if plain_up in ("TRUE", "WAHR"):
        return ParsedCriteria(mode="bool", op="=", bool_val=True)
    if plain_up in ("FALSE", "FALSCH"):
        return ParsedCriteria(mode="bool", op="=", bool_val=False)
    return ParsedCriteria(mode="text_eq", op="=", text_val=plain_unesc.lower())


def _build_criteria_mask_expr(col_id: str, dtype: pl.DataType, crit: ParsedCriteria) -> pl.Expr:
    """Build a vectorized Polars boolean mask matching `crit` on column `col_id`."""
    col = pl.col(col_id)
    is_num_col = bool(dtype.is_numeric())
    is_bool_col = dtype == pl.Boolean

    if is_num_col:
        is_empty = col.is_null()
        num_e = col.cast(pl.Float64, strict=False)
        str_e = (
            pl.when(col.is_null())
            .then(pl.lit(""))
            .otherwise(col.cast(pl.String, strict=False))
        )
    elif is_bool_col:
        is_empty = col.is_null()
        num_e = pl.lit(None, dtype=pl.Float64)
        str_e = (
            pl.when(col.is_null())
            .then(pl.lit(""))
            .when(col)
            .then(pl.lit("TRUE"))
            .otherwise(pl.lit("FALSE"))
        )
    else:
        raw_s = col.cast(pl.String, strict=False)
        is_empty = col.is_null() | (raw_s == "")
        num_e = build_parse_float_expr(col)
        str_e = raw_s.fill_null("")

    if crit.mode == "empty":
        return is_empty
    if crit.mode == "not_empty":
        return ~is_empty
    if crit.mode == "bool":
        if is_bool_col:
            is_match = col.is_not_null() & (col == crit.bool_val)
        else:
            target_toks = ["TRUE", "WAHR"] if crit.bool_val else ["FALSE", "FALSCH"]
            is_match = (~is_empty) & str_e.str.strip_chars().str.to_uppercase().is_in(target_toks)
        return ~is_match if crit.op == "<>" else is_match
    if crit.mode == "num_cmp":
        assert crit.num_val is not None
        rhs = crit.num_val
        if crit.op == "=":
            return num_e.is_not_null() & (num_e == rhs)
        if crit.op == "<>":
            return num_e.is_null() | (num_e != rhs)
        if crit.op == "<":
            return num_e.is_not_null() & (num_e < rhs)
        if crit.op == "<=":
            return num_e.is_not_null() & (num_e <= rhs)
        if crit.op == ">":
            return num_e.is_not_null() & (num_e > rhs)
        return num_e.is_not_null() & (num_e >= rhs)
    if crit.mode == "text_eq":
        return (~is_empty) & (str_e.str.to_lowercase() == crit.text_val)
    if crit.mode == "text_ne":
        return is_empty | (str_e.str.to_lowercase() != crit.text_val)
    if crit.mode == "wildcard":
        return (~is_empty) & str_e.str.contains(crit.regex_pat)
    if crit.mode == "not_wildcard":
        return is_empty | (~str_e.str.contains(crit.regex_pat))
    # text_cmp: <, <=, >, >= on non-empty strings
    low = str_e.str.to_lowercase()
    if crit.op == "<":
        return (~is_empty) & (low < crit.text_val)
    if crit.op == "<=":
        return (~is_empty) & (low <= crit.text_val)
    if crit.op == ">":
        return (~is_empty) & (low > crit.text_val)
    return (~is_empty) & (low >= crit.text_val)


def _sum_col_float_expr(col_id: str, dtype: pl.DataType) -> pl.Expr:
    if dtype.is_numeric():
        return pl.col(col_id).cast(pl.Float64, strict=False)
    if dtype == pl.Boolean:
        return pl.lit(None, dtype=pl.Float64)
    return build_parse_float_expr(pl.col(col_id))


def eval_conditional_agg_streaming(
    func_name: CondAggKind,
    crit_cols: tuple[ColumnRef, ...],
    crit_start: int,
    crit_end: int,
    crit_val: Any,
    sum_cols: tuple[ColumnRef, ...] | None,
    sum_start: int,
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    temp_store: TempStore,
    *,
    cancel: CancelToken | None = None,
) -> int | float:
    """Stream-evaluate COUNTIF / SUMIF / AVERAGEIF in 65k batches with projection pushdown."""
    total_rows = max(0, crit_end - crit_start)
    if total_rows == 0 or not crit_cols:
        if func_name == "AVERAGEIF":
            raise CalcError(ERR_DIV0, t("engine.formulas.err_div_zero"))
        return 0

    parsed_crit = parse_criteria(crit_val)
    row_ids_path = (
        snapshot.view_row_ids_path
        if snapshot.view_row_ids_path is not None
        else snapshot.base_row_ids_path
    )

    eff_sum_cols = sum_cols if sum_cols is not None else crit_cols
    same_row_window = sum_cols is None or sum_start == crit_start
    need_count = func_name == "AVERAGEIF"
    total_count = 0
    total_sum = 0.0
    total_num_count = 0

    pos = 0
    while pos < total_rows:
        if cancel is not None:
            cancel.raise_if_cancelled()
        take = min(BATCH_SIZE, total_rows - pos)
        c_pos = crit_start + pos
        c_pids: Sequence[int] | np.ndarray = (
            read_row_ids_slice_numpy(row_ids_path, c_pos, take, temp_store, use_cache=False)
            if row_ids_path is not None
            else range(c_pos, c_pos + take)
        )

        if func_name == "COUNTIF":
            df_c = read_columns_as_polars_frame(
                crit_cols, c_pids, temp_store, overlay=overlay, use_cache=False
            )
            exprs = [
                _build_criteria_mask_expr(c.col_id, df_c.schema[c.col_id], parsed_crit)
                .sum()
                .alias(f"__m_{i}")
                for i, c in enumerate(crit_cols)
            ]
            res_row = df_c.lazy().select(exprs).collect().row(0)
            total_count += sum(int(v or 0) for v in res_row)
            pos += take
            continue

        # SUMIF / AVERAGEIF
        if same_row_window:
            unique_cols_map: dict[str, ColumnRef] = {c.col_id: c for c in crit_cols}
            for sc in eff_sum_cols:
                unique_cols_map[sc.col_id] = sc
            df_both = read_columns_as_polars_frame(
                tuple(unique_cols_map.values()),
                c_pids,
                temp_store,
                overlay=overlay,
                use_cache=False,
            )
            n_pairs = min(len(crit_cols), len(eff_sum_cols))
            agg_exprs: list[pl.Expr] = []
            for i in range(n_pairs):
                cc = crit_cols[i]
                sc = eff_sum_cols[i]
                mask = _build_criteria_mask_expr(cc.col_id, df_both.schema[cc.col_id], parsed_crit)
                s_num = _sum_col_float_expr(sc.col_id, df_both.schema[sc.col_id])
                valid = mask & s_num.is_not_null() & s_num.is_finite()
                agg_exprs.append(pl.when(valid).then(s_num).otherwise(0.0).sum().alias(f"__s_{i}"))
                if need_count:
                    agg_exprs.append(valid.sum().alias(f"__n_{i}"))
            row_vals = df_both.lazy().select(agg_exprs).collect().row(0)
            if need_count:
                for i in range(n_pairs):
                    total_sum += float(row_vals[2 * i] or 0.0)
                    total_num_count += int(row_vals[2 * i + 1] or 0)
            else:
                for i in range(n_pairs):
                    total_sum += float(row_vals[i] or 0.0)
        else:
            s_pos = sum_start + pos
            avail_sum = max(0, min(take, snapshot.visible_rows - s_pos))
            if avail_sum <= 0:
                pos += take
                continue
            c_pids_trim: Sequence[int] | np.ndarray = c_pids[:avail_sum]
            s_pids: Sequence[int] | np.ndarray = (
                read_row_ids_slice_numpy(
                    row_ids_path, s_pos, avail_sum, temp_store, use_cache=False
                )
                if row_ids_path is not None
                else range(s_pos, s_pos + avail_sum)
            )
            df_c = read_columns_as_polars_frame(
                crit_cols, c_pids_trim, temp_store, overlay=overlay, use_cache=False
            )
            df_s = read_columns_as_polars_frame(
                eff_sum_cols, s_pids, temp_store, overlay=overlay, use_cache=False
            )
            n_pairs = min(len(crit_cols), len(eff_sum_cols))
            for i in range(n_pairs):
                cc = crit_cols[i]
                sc = eff_sum_cols[i]
                mask_s = (
                    df_c.lazy()
                    .select(
                        _build_criteria_mask_expr(
                            cc.col_id, df_c.schema[cc.col_id], parsed_crit
                        ).alias("__m")
                    )
                    .collect()["__m"]
                )
                num_s = (
                    df_s.lazy()
                    .select(
                        _sum_col_float_expr(sc.col_id, df_s.schema[sc.col_id]).alias("__v")
                    )
                    .collect()["__v"]
                )
                valid_comb = (
                    pl.col("__m") & pl.col("__v").is_not_null() & pl.col("__v").is_finite()
                )
                sel_exprs: list[pl.Expr] = [
                    pl.when(valid_comb).then(pl.col("__v")).otherwise(0.0).sum().alias("s")
                ]
                if need_count:
                    sel_exprs.append(valid_comb.sum().alias("n"))
                comb = (
                    pl.DataFrame({"__m": mask_s, "__v": num_s})
                    .lazy()
                    .select(sel_exprs)
                    .collect()
                )
                total_sum += float(comb["s"][0] or 0.0)
                if need_count:
                    total_num_count += int(comb["n"][0] or 0)

        pos += take

    if func_name == "COUNTIF":
        return total_count
    if func_name == "SUMIF":
        if not math.isfinite(total_sum):
            raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
        return total_sum
    if total_num_count == 0:
        raise CalcError(ERR_DIV0, t("engine.formulas.err_div_zero"))
    avg_val = total_sum / total_num_count
    if not math.isfinite(avg_val):
        raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
    return avg_val


# ---------------------------------------------------------------------------
# O(N) Batch Hash-Aggregation for Column-Wide COUNTIF / SUMIF / AVERAGEIF
# ---------------------------------------------------------------------------


def build_canonical_match_key_expr(val_expr: pl.Expr, kind: str) -> pl.Expr:
    """Map any Calc value expression to a non-null canonical string key for O(1) hash lookup.

    Ensures Calc parity:
    - Empty (`None` / `""`) -> `""`
    - Numeric (including numeric text like `"42"` / `"42,0"`) -> `"\\x01N:<float>"`
    - Boolean -> `"\\x01B:1"` / `"\\x01B:0"`
    - Text -> `"\\x01S:<lowercase>"`
    """
    if kind == "num":
        f = val_expr.cast(pl.Float64, strict=False)
        norm_f = pl.when(f == 0.0).then(0.0).otherwise(f)
        return (
            pl.when(f.is_null())
            .then(pl.lit(""))
            .otherwise(pl.concat_str([pl.lit("\x01N:"), norm_f.cast(pl.String)]))
        )
    if kind == "bool":
        b = val_expr.cast(pl.Boolean, strict=False)
        return (
            pl.when(b.is_null())
            .then(pl.lit(""))
            .when(b)
            .then(pl.lit("\x01B:1"))
            .otherwise(pl.lit("\x01B:0"))
        )

    raw_s = val_expr.cast(pl.String, strict=False)
    is_empty = val_expr.is_null() | (raw_s == "")
    parsed = build_parse_float_expr(val_expr)
    norm_f = pl.when(parsed == 0.0).then(0.0).otherwise(parsed)
    up = raw_s.str.strip_chars().str.to_uppercase()
    return (
        pl.when(is_empty)
        .then(pl.lit(""))
        .when(parsed.is_not_null())
        .then(pl.concat_str([pl.lit("\x01N:"), norm_f.cast(pl.String)]))
        .when(up.is_in(["TRUE", "WAHR"]))
        .then(pl.lit("\x01B:1"))
        .when(up.is_in(["FALSE", "FALSCH"]))
        .then(pl.lit("\x01B:0"))
        .otherwise(pl.concat_str([pl.lit("\x01S:"), raw_s.str.to_lowercase()]))
    )


def _eval_canonical_match_key_series(s: pl.Series, kind: str) -> pl.Series:
    """Fast-path eager canonical match-key computation for a 65k batch Series.

    Skips expensive float/number regex normalization and boolean uppercase scans on batches
    whose strings cannot parse as numbers or Calc booleans (e.g. alphanumeric IDs/SKUs),
    producing output bit-for-bit identical to `build_canonical_match_key_expr`.
    """
    eff_kind = kind
    if eff_kind not in ("num", "bool"):
        eff_kind = _col_kind_from_dtype(s.dtype)

    if eff_kind in ("num", "bool"):
        return (
            pl.DataFrame({"__v": s})
            .select(build_canonical_match_key_expr(pl.col("__v"), eff_kind).alias("__k"))["__k"]
        )

    if s.dtype == pl.String:
        has_maybe_num = bool(s.str.contains(_MAYBE_NUM_KEY_RE).any())
        has_maybe_bool = bool(s.str.contains(_MAYBE_BOOL_KEY_RE).any())
        if not has_maybe_num and not has_maybe_bool:
            return (
                pl.DataFrame({"__v": s})
                .select(
                    pl.when(pl.col("__v").is_null() | (pl.col("__v") == ""))
                    .then(pl.lit(""))
                    .otherwise(pl.concat_str([pl.lit("\x01S:"), pl.col("__v").str.to_lowercase()]))
                    .alias("__k")
                )["__k"]
            )

    return (
        pl.DataFrame({"__v": s})
        .select(build_canonical_match_key_expr(pl.col("__v"), "any").alias("__k"))["__k"]
    )


def _has_dynamic_criteria_in_series(raw_crit_s: pl.Series) -> bool:
    """Fast SIMD pre-filter before running `_DYNAMIC_CRIT_RE` on string criteria."""
    if raw_crit_s.dtype != pl.String:
        return False
    if not bool(raw_crit_s.str.contains_any(list(_DYNAMIC_CRIT_TOKENS)).any()):
        return False
    return bool(
        (raw_crit_s.is_not_null() & raw_crit_s.str.contains(_DYNAMIC_CRIT_RE)).any()
    )


def _col_kind_from_dtype(dtype: pl.DataType) -> str:
    if dtype.is_numeric():
        return "num"
    if dtype == pl.Boolean:
        return "bool"
    return "any"


def column_has_dynamic_criteria_syntax(
    col: ColumnRef,
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    temp_store: TempStore,
    *,
    cancel: CancelToken | None = None,
) -> bool:
    """Stream-scan all 65k batches of `col` for Calc operator/wildcard criteria syntax."""
    if snapshot.visible_rows <= 0:
        return False
    col_ov = overlay.get(col.col_id)
    if col.dtype.is_numeric() or col.dtype == pl.Boolean:
        if not col_ov:
            return False
        for v in col_ov.values():
            if isinstance(v, str) and re.search(_DYNAMIC_CRIT_RE, v):
                return True
        return False

    row_ids_path = (
        snapshot.view_row_ids_path
        if snapshot.view_row_ids_path is not None
        else snapshot.base_row_ids_path
    )
    total = snapshot.visible_rows
    pos = 0
    while pos < total:
        if cancel is not None:
            cancel.raise_if_cancelled()
        take = min(BATCH_SIZE, total - pos)
        pids: Sequence[int] | np.ndarray = (
            read_row_ids_slice_numpy(row_ids_path, pos, take, temp_store, use_cache=False)
            if row_ids_path is not None
            else range(pos, pos + take)
        )
        df = read_columns_as_polars_frame(
            (col,), pids, temp_store, overlay=overlay, use_cache=False
        )
        s = df[col.col_id].cast(pl.String, strict=False).drop_nulls()
        if len(s) > 0 and bool(s.str.contains(_DYNAMIC_CRIT_RE).any()):
            return True
        pos += take
    return False


def _safe_remove_scratch(temp_store: TempStore, path: Path | None) -> None:
    if path is None:
        return
    try:
        temp_store.remove_file(path)
    except PermissionError:
        gc.collect()
        try:
            temp_store.remove_file(path)
        except OSError:
            pass
    except OSError:
        pass


def _write_df_to_ipc_writer(df: pl.DataFrame, writer: ManagedIpcWriter, schema: pa.Schema) -> None:
    if len(df) == 0:
        return
    arrays: list[pa.Array] = []
    for field in schema:
        arr = df[field.name].to_arrow()
        if isinstance(arr, pa.ChunkedArray):
            arr = arr.combine_chunks()
        if arr.type != field.type:
            arr = arr.cast(field.type)
        arrays.append(arr)
    writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=schema))


def _compact_partials(func_name: CondAggKind, partials: list[pl.DataFrame]) -> pl.DataFrame:
    combined = partials[0] if len(partials) == 1 else pl.concat(partials, rechunk=False)
    if func_name == "COUNTIF":
        return (
            combined.lazy()
            .group_by("__k")
            .agg(pl.col("__cnt").sum().cast(pl.Int64).alias("__cnt"))
            .collect()
        )
    if func_name == "SUMIF":
        return (
            combined.lazy()
            .group_by("__k")
            .agg(pl.col("__sum").sum().cast(pl.Float64).alias("__sum"))
            .collect()
        )
    return (
        combined.lazy()
        .group_by("__k")
        .agg(
            [
                pl.col("__sum").sum().cast(pl.Float64).alias("__sum"),
                pl.col("__cnt").sum().cast(pl.Int64).alias("__cnt"),
            ]
        )
        .collect()
    )


_ACTIVE_COND_AGG_LOOKUPS: weakref.WeakValueDictionary[str, ConditionalAggLookup] = (
    weakref.WeakValueDictionary()
)


def lookup_active_cond_agg(alias: str) -> ConditionalAggLookup | None:
    """Resolve a live `ConditionalAggLookup` by its unique val/err column alias."""
    return _ACTIVE_COND_AGG_LOOKUPS.get(alias)


class ConditionalAggLookup:
    """Bounded-RAM / O(N) partitioned OOC lookup table for COUNTIF / SUMIF / AVERAGEIF.

    - Low/medium cardinality: keeps deduplicated `(__k, __val)` DataFrame in RAM and joins
      each batch once (avoiding 153x/306x `replace_strict` hashmap rebuilds).
    - High cardinality (exceeding budget): hash-partitions partial aggregates across `P`
      `TempStore` LZ4 IPC partitions, aggregates each partition independently in bounded RAM,
      and supports a single-pass O(N) Grace Hash Partitioned + Direct-Scatter pre-join
      (`prepare_ooc_aligned_values`) so 10M-row evaluation never re-scans disk per batch.
    - Dynamic wildcard/operator criteria (`">10"`, `"*abc*"`, `"<>foo"`): isolated to matching
      rows with per-key memoization instead of aborting the whole column to O(N^2).
    """

    def __init__(
        self,
        *,
        val_alias: str,
        err_alias: str,
        func_name: CondAggKind,
        crit_expr: pl.Expr,
        crit_kind: str,
        crit_cols: tuple[ColumnRef, ...],
        crit_start: int,
        crit_end: int,
        sum_cols: tuple[ColumnRef, ...] | None,
        sum_start: int,
        snapshot: TableSnapshot,
        overlay: EditOverlay,
        temp_store: TempStore,
        agg_df: pl.DataFrame | None = None,
        agg_ipc_path: Path | None = None,
        agg_part_paths: Sequence[Path | None] = (),
    ) -> None:
        self.val_alias = val_alias
        self.err_alias = err_alias
        self.func_name = func_name
        self.crit_expr = crit_expr
        self.crit_kind = crit_kind
        self.crit_cols = crit_cols
        self.crit_start = crit_start
        self.crit_end = crit_end
        self.sum_cols = sum_cols
        self.sum_start = sum_start
        self.snapshot = snapshot
        self.overlay = overlay
        self.temp_store = temp_store
        self.agg_df = agg_df
        if agg_part_paths:
            self.agg_part_paths: tuple[Path | None, ...] = tuple(agg_part_paths)
        elif agg_ipc_path is not None:
            self.agg_part_paths = (agg_ipc_path,)
        else:
            self.agg_part_paths = ()
        self.prejoined_val_path: Path | None = None
        self._prejoined_has_dynamic: bool = False
        self.ooc_partition_read_count: int = 0
        self._dyn_cache: dict[str, tuple[float | None, str | None]] = {}
        self._owned_scratch_paths: list[Path] = [
            p for p in self.agg_part_paths if p is not None
        ]
        self._finalizer: weakref.finalize | None = (
            weakref.finalize(
                self, _safe_remove_scratch_list, temp_store, self._owned_scratch_paths
            )
            if self._owned_scratch_paths
            else None
        )
        _ACTIVE_COND_AGG_LOOKUPS[val_alias] = self
        _ACTIVE_COND_AGG_LOOKUPS[err_alias] = self

    @property
    def agg_ipc_path(self) -> Path | None:
        """Primary OOC scratch IPC path (first non-empty partition), or `None`."""
        for p in self.agg_part_paths:
            if p is not None:
                return p
        return self.prejoined_val_path

    @property
    def is_ooc(self) -> bool:
        return any(p is not None for p in self.agg_part_paths) or (
            self.prejoined_val_path is not None
        )

    def _track_scratch(self, path: Path) -> None:
        self._owned_scratch_paths.append(path)
        if self._finalizer is None:
            self._finalizer = weakref.finalize(
                self, _safe_remove_scratch_list, self.temp_store, self._owned_scratch_paths
            )

    def close(self) -> None:
        """Deterministically remove all OOC scratch IPC files owned by this lookup."""
        self.agg_part_paths = ()
        self.prejoined_val_path = None
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None
        _safe_remove_scratch_list(self.temp_store, self._owned_scratch_paths)

    def _finalize_val_and_err_from_raw(
        self, raw_val: pl.Series, n: int
    ) -> tuple[pl.Series, pl.Series]:
        if self.func_name == "AVERAGEIF":
            val_s = raw_val.cast(pl.Float64).alias(self.val_alias)
            err_s = (
                pl.DataFrame({"_v": val_s})
                .lazy()
                .select(
                    pl.when(pl.col("_v").is_null())
                    .then(pl.lit(ERR_DIV0))
                    .when(~pl.col("_v").is_finite())
                    .then(pl.lit(ERR_NUM))
                    .otherwise(None)
                    .cast(pl.String)
                    .alias(self.err_alias)
                )
                .collect()[self.err_alias]
            )
            return val_s, err_s

        val_s = raw_val.fill_null(0.0).cast(pl.Float64).alias(self.val_alias)
        if self.func_name == "SUMIF" and bool((~val_s.is_finite()).any()):
            err_s = (
                pl.DataFrame({"_v": val_s})
                .lazy()
                .select(
                    pl.when(~pl.col("_v").is_finite())
                    .then(pl.lit(ERR_NUM))
                    .otherwise(None)
                    .cast(pl.String)
                    .alias(self.err_alias)
                )
                .collect()[self.err_alias]
            )
        else:
            err_s = pl.repeat(None, n, dtype=pl.String, eager=True).alias(self.err_alias)
        return val_s, err_s

    def _join_keys_against_partitions(
        self,
        key_s: pl.Series,
        *,
        cancel: CancelToken | None = None,
    ) -> pl.Series:
        """Ad-hoc single-batch join against hash-partitioned `agg_part_paths`."""
        n = len(key_s)
        num_parts = len(self.agg_part_paths)
        if num_parts == 0:
            return pl.repeat(None, n, dtype=pl.Float64, eager=True)
        if num_parts == 1:
            p0 = self.agg_part_paths[0]
            if p0 is None:
                return pl.repeat(None, n, dtype=pl.Float64, eager=True)
            self.ooc_partition_read_count += 1
            with self.temp_store.polars_ooc_query():
                return (
                    pl.DataFrame({"__k": key_s})
                    .lazy()
                    .join(scan_ipc_no_mmap(p0), on="__k", how="left", maintain_order="left")
                    .select("__val")
                    .collect(engine="streaming")["__val"]
                )

        probe_df = (
            pl.DataFrame({"__k": key_s})
            .with_row_index("__pos")
            .with_columns(_partition_id_expr("__k", num_parts).alias("__p"))
        )
        val_arr = np.zeros(n, dtype=np.float64)
        valid_arr = np.zeros(n, dtype=np.bool_)
        grouped = probe_df.partition_by("__p", as_dict=True, include_key=False)
        for p_key, sub_df in grouped.items():
            if cancel is not None:
                cancel.raise_if_cancelled()
            p_idx = int(p_key[0]) if isinstance(p_key, tuple) else int(p_key)
            agg_p = self.agg_part_paths[p_idx]
            if agg_p is None or len(sub_df) == 0:
                continue
            self.ooc_partition_read_count += 1
            with self.temp_store.polars_ooc_query():
                matched = (
                    sub_df.lazy()
                    .join(scan_ipc_no_mmap(agg_p), on="__k", how="inner")
                    .select(["__pos", "__val"])
                    .collect(engine="streaming")
                )
            if len(matched) > 0:
                pos_np = matched["__pos"].to_numpy()
                val_np = matched["__val"].to_numpy()
                val_arr[pos_np] = val_np
                valid_arr[pos_np] = True
        arr = pa.array(val_arr, mask=~valid_arr, type=pa.float64())
        res_s = pl.from_arrow(arr)
        assert isinstance(res_s, pl.Series)
        return res_s

    def prepare_ooc_aligned_values(
        self,
        *,
        phys_count: int,
        batch_df_iter: Iterator[tuple[int, pl.DataFrame]],
        cancel: CancelToken | None = None,
    ) -> None:
        """Execute a single O(N) Grace Hash Partitioned Join into aligned 65k-row batches.

        Each OOC aggregate partition is read AT MOST ONCE regardless of total row count
        (eliminating 153x per-batch disk re-scans on 10M-row tables). Fully cancellable
        via `cancel` with deterministic cleanup of all intermediate scratch files.
        """
        if not self.agg_part_paths or self.prejoined_val_path is not None or phys_count <= 0:
            return

        num_parts = len(self.agg_part_paths)
        probe_schema = pa.schema(
            [pa.field("__rid", pa.uint32()), pa.field("__k", pa.string())]
        )
        probe_paths: list[Path | None] = [None] * num_parts
        probe_writers: list[ManagedIpcWriter | None] = [None] * num_parts
        bucket_paths: list[Path | None] = []
        bucket_writers: list[ManagedIpcWriter | None] = []
        out_path: Path | None = None
        out_writer: ManagedIpcWriter | None = None
        has_any_dynamic = False

        try:
            # Pass 1: Partition probe keys `(__rid, __k)` in a single O(N) pass
            for b_idx, df in batch_df_iter:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                n = len(df)
                if n == 0:
                    continue
                b_start = b_idx * BATCH_SIZE
                raw_crit_s = (
                    df.lazy()
                    .select(self.crit_expr.alias("__raw_crit__"))
                    .collect()["__raw_crit__"]
                )
                if len(raw_crit_s) == 1 and n > 1:
                    raw_crit_s = pl.repeat(raw_crit_s[0], n, dtype=raw_crit_s.dtype, eager=True)
                key_s = _eval_canonical_match_key_series(raw_crit_s, self.crit_kind)
                if not has_any_dynamic and _has_dynamic_criteria_in_series(raw_crit_s):
                    has_any_dynamic = True

                rids_s = pl.Series(
                    "__rid", np.arange(b_start, b_start + n, dtype=np.uint32), dtype=pl.UInt32
                )
                probe_df = pl.DataFrame({"__rid": rids_s, "__k": key_s})
                if num_parts == 1:
                    if self.agg_part_paths[0] is not None:
                        if probe_writers[0] is None:
                            pp_new = self.temp_store.next_path(
                                prefix="condagg_probe", suffix=".arrow"
                            )
                            probe_paths[0] = pp_new
                            probe_writers[0] = self.temp_store.create_writer(
                                pp_new, probe_schema, force_disk=True
                            )
                        w0 = probe_writers[0]
                        assert w0 is not None
                        _write_df_to_ipc_writer(probe_df, w0, probe_schema)
                else:
                    parted = probe_df.with_columns(
                        _partition_id_expr("__k", num_parts).alias("__p")
                    ).partition_by("__p", as_dict=True, include_key=False)
                    for p_key, sub_df in parted.items():
                        p_idx = int(p_key[0]) if isinstance(p_key, tuple) else int(p_key)
                        if self.agg_part_paths[p_idx] is None or len(sub_df) == 0:
                            continue
                        w_p = probe_writers[p_idx]
                        if w_p is None:
                            pp_new = self.temp_store.next_path(
                                prefix="condagg_probe", suffix=".arrow"
                            )
                            probe_paths[p_idx] = pp_new
                            w_p = self.temp_store.create_writer(
                                pp_new, probe_schema, force_disk=True
                            )
                            probe_writers[p_idx] = w_p
                        _write_df_to_ipc_writer(sub_df, w_p, probe_schema)

            for i, w_p in enumerate(probe_writers):
                if w_p is not None:
                    w_p.close()
                    probe_writers[i] = None

            # Pass 2 + 3: Join each partition ONCE and direct-scatter into aligned 65k batches
            batches_per_bucket = 4 if self.temp_store.memory_mode == "eco" else 16
            bucket_rows = batches_per_bucket * BATCH_SIZE
            num_buckets = (phys_count + bucket_rows - 1) // bucket_rows
            val_schema = pa.schema([pa.field("__val", pa.float64())])
            out_path = self.temp_store.next_path(prefix="condagg_aligned", suffix=".arrow")

            if num_buckets == 1:
                val_arr = np.zeros(phys_count, dtype=np.float64)
                valid_arr = np.zeros(phys_count, dtype=np.bool_)
                for p_idx in range(num_parts):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    pp_opt = probe_paths[p_idx]
                    agg_p = self.agg_part_paths[p_idx]
                    if pp_opt is None or agg_p is None:
                        continue
                    self.ooc_partition_read_count += 1
                    agg_df_p = scan_ipc_no_mmap(agg_p).collect()
                    for batch_df in scan_ipc_no_mmap(pp_opt).collect_batches(
                        chunk_size=BATCH_SIZE, lazy=True
                    ):
                        if cancel is not None:
                            cancel.raise_if_cancelled()
                        if len(batch_df) == 0:
                            continue
                        matched = batch_df.join(agg_df_p, on="__k", how="inner").select(
                            ["__rid", "__val"]
                        )
                        if len(matched) > 0:
                            rids_np = matched["__rid"].to_numpy()
                            vals_np = matched["__val"].to_numpy()
                            val_arr[rids_np] = vals_np
                            valid_arr[rids_np] = True
                    _safe_remove_scratch(self.temp_store, pp_opt)
                    probe_paths[p_idx] = None

                out_writer = self.temp_store.create_writer(out_path, val_schema, force_disk=True)
                for b_start in range(0, phys_count, BATCH_SIZE):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    b_end = min(phys_count, b_start + BATCH_SIZE)
                    arr = pa.array(
                        val_arr[b_start:b_end],
                        mask=~valid_arr[b_start:b_end],
                        type=pa.float64(),
                    )
                    out_writer.write_batch(pa.RecordBatch.from_arrays([arr], schema=val_schema))
                out_writer.close()
                out_writer = None
            else:
                bucket_schema = pa.schema(
                    [pa.field("__rid", pa.uint32()), pa.field("__val", pa.float64())]
                )
                bucket_paths = [None] * num_buckets
                bucket_writers = [None] * num_buckets

                for p_idx in range(num_parts):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    pp_opt = probe_paths[p_idx]
                    agg_p = self.agg_part_paths[p_idx]
                    if pp_opt is None or agg_p is None:
                        continue
                    self.ooc_partition_read_count += 1
                    agg_df_p = scan_ipc_no_mmap(agg_p).collect()
                    for batch_df in scan_ipc_no_mmap(pp_opt).collect_batches(
                        chunk_size=BATCH_SIZE, lazy=True
                    ):
                        if cancel is not None:
                            cancel.raise_if_cancelled()
                        if len(batch_df) == 0:
                            continue
                        matched = batch_df.join(agg_df_p, on="__k", how="inner").select(
                            ["__rid", "__val"]
                        )
                        if len(matched) == 0:
                            continue
                        bucketed = matched.with_columns(
                            (pl.col("__rid") // bucket_rows).cast(pl.UInt16).alias("__b")
                        ).partition_by("__b", as_dict=True, include_key=False)
                        for b_key, sub_m in bucketed.items():
                            b_id = int(b_key[0]) if isinstance(b_key, tuple) else int(b_key)
                            if len(sub_m) == 0:
                                continue
                            wb = bucket_writers[b_id]
                            if wb is None:
                                bp_new = self.temp_store.next_path(
                                    prefix="condagg_bkt", suffix=".arrow"
                                )
                                bucket_paths[b_id] = bp_new
                                wb = self.temp_store.create_writer(
                                    bp_new, bucket_schema, force_disk=True
                                )
                                bucket_writers[b_id] = wb
                            _write_df_to_ipc_writer(sub_m, wb, bucket_schema)
                    _safe_remove_scratch(self.temp_store, pp_opt)
                    probe_paths[p_idx] = None

                for i, wb in enumerate(bucket_writers):
                    if wb is not None:
                        wb.close()
                        bucket_writers[i] = None

                out_writer = self.temp_store.create_writer(out_path, val_schema, force_disk=True)
                for b_id in range(num_buckets):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    row_s = b_id * bucket_rows
                    row_e = min(phys_count, row_s + bucket_rows)
                    b_len = row_e - row_s
                    val_arr = np.zeros(b_len, dtype=np.float64)
                    valid_arr = np.zeros(b_len, dtype=np.bool_)
                    bp_opt = bucket_paths[b_id]
                    if bp_opt is not None:
                        for b_df in scan_ipc_no_mmap(bp_opt).collect_batches(
                            chunk_size=BATCH_SIZE, lazy=True
                        ):
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            if len(b_df) == 0:
                                continue
                            local_rids = b_df["__rid"].to_numpy() - np.uint32(row_s)
                            val_arr[local_rids] = b_df["__val"].to_numpy()
                            valid_arr[local_rids] = True
                        _safe_remove_scratch(self.temp_store, bp_opt)
                        bucket_paths[b_id] = None

                    for off in range(0, b_len, BATCH_SIZE):
                        if cancel is not None:
                            cancel.raise_if_cancelled()
                        end_off = min(b_len, off + BATCH_SIZE)
                        arr = pa.array(
                            val_arr[off:end_off],
                            mask=~valid_arr[off:end_off],
                            type=pa.float64(),
                        )
                        out_writer.write_batch(
                            pa.RecordBatch.from_arrays([arr], schema=val_schema)
                        )
                out_writer.close()
                out_writer = None

            self.prejoined_val_path = out_path
            self._prejoined_has_dynamic = has_any_dynamic
            self._track_scratch(out_path)
            out_path = None
        except BaseException:
            if out_writer is not None:
                out_writer.abort()
            elif out_path is not None:
                _safe_remove_scratch(self.temp_store, out_path)
            raise
        finally:
            for i, w_p in enumerate(probe_writers):
                if w_p is not None:
                    try:
                        w_p.abort()
                    except Exception:
                        pass
                    probe_writers[i] = None
            for i, pp_rem in enumerate(probe_paths):
                if pp_rem is not None:
                    _safe_remove_scratch(self.temp_store, pp_rem)
                    probe_paths[i] = None
            for i, wb in enumerate(bucket_writers):
                if wb is not None:
                    try:
                        wb.abort()
                    except Exception:
                        pass
                    bucket_writers[i] = None
            for i, bp_rem in enumerate(bucket_paths):
                if bp_rem is not None:
                    _safe_remove_scratch(self.temp_store, bp_rem)
                    bucket_paths[i] = None

    def _apply_dynamic_overrides(
        self,
        raw_crit_s: pl.Series,
        val_s: pl.Series,
        err_s: pl.Series,
        *,
        cancel: CancelToken | None = None,
    ) -> tuple[pl.Series, pl.Series]:
        if not _has_dynamic_criteria_in_series(raw_crit_s):
            return val_s, err_s
        dyn_mask = raw_crit_s.is_not_null() & raw_crit_s.str.contains(_DYNAMIC_CRIT_RE)
        dyn_idx_s = dyn_mask.arg_true()
        dyn_raw_vals = raw_crit_s.gather(dyn_idx_s).to_list()
        for d_str in dict.fromkeys(dyn_raw_vals):
            if d_str not in self._dyn_cache:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                try:
                    dv = eval_conditional_agg_streaming(
                        func_name=self.func_name,
                        crit_cols=self.crit_cols,
                        crit_start=self.crit_start,
                        crit_end=self.crit_end,
                        crit_val=d_str,
                        sum_cols=self.sum_cols,
                        sum_start=self.sum_start,
                        snapshot=self.snapshot,
                        overlay=self.overlay,
                        temp_store=self.temp_store,
                        cancel=cancel,
                    )
                    self._dyn_cache[d_str] = (float(dv), None)
                except CalcError as exc:
                    self._dyn_cache[d_str] = (None, exc.code)
        sc_vals = [self._dyn_cache[d_str][0] for d_str in dyn_raw_vals]
        sc_errs = [self._dyn_cache[d_str][1] for d_str in dyn_raw_vals]
        val_s = val_s.scatter(dyn_idx_s, pl.Series("_dv", sc_vals, dtype=pl.Float64))
        err_s = err_s.scatter(dyn_idx_s, pl.Series("_de", sc_errs, dtype=pl.String))
        return val_s, err_s

    def apply_to_batch(
        self,
        df: pl.DataFrame,
        *,
        cancel: CancelToken | None = None,
        batch_idx: int | None = None,
    ) -> tuple[pl.Series, pl.Series]:
        """Compute `(val_series, err_series)` for one 65k batch DataFrame."""
        n = len(df)
        if n == 0:
            return (
                pl.Series(self.val_alias, [], dtype=pl.Float64),
                pl.Series(self.err_alias, [], dtype=pl.String),
            )

        # Fast O(1) path: pre-joined aligned OOC batch (0 partition re-scans!)
        if self.prejoined_val_path is not None and batch_idx is not None:
            arr = self.temp_store.get_column_batch(
                self.prejoined_val_path, batch_idx, "__val", use_cache=False
            )
            if len(arr) > n:
                arr = arr.slice(0, n)
            raw_val = pl.from_arrow(arr)
            assert isinstance(raw_val, pl.Series)
            val_s, err_s = self._finalize_val_and_err_from_raw(raw_val, n)
            if self._prejoined_has_dynamic:
                raw_crit_s = df.lazy().select(self.crit_expr.alias("__raw_crit__")).collect()[
                    "__raw_crit__"
                ]
                if len(raw_crit_s) == 1 and n > 1:
                    raw_crit_s = pl.repeat(raw_crit_s[0], n, dtype=raw_crit_s.dtype, eager=True)
                val_s, err_s = self._apply_dynamic_overrides(
                    raw_crit_s, val_s, err_s, cancel=cancel
                )
            return val_s.rename(self.val_alias), err_s.rename(self.err_alias)

        raw_crit_s = (
            df.lazy()
            .select(self.crit_expr.alias("__raw_crit__"))
            .collect()["__raw_crit__"]
        )
        if len(raw_crit_s) == 1 and n > 1:
            raw_crit_s = pl.repeat(raw_crit_s[0], n, dtype=raw_crit_s.dtype, eager=True)
        key_s = _eval_canonical_match_key_series(raw_crit_s, self.crit_kind)

        if self.agg_df is None and not self.agg_part_paths:
            if self.func_name == "AVERAGEIF":
                val_s = pl.repeat(None, n, dtype=pl.Float64, eager=True).alias(self.val_alias)
                err_s = pl.repeat(ERR_DIV0, n, dtype=pl.String, eager=True).alias(self.err_alias)
            else:
                val_s = pl.repeat(0.0, n, dtype=pl.Float64, eager=True).alias(self.val_alias)
                err_s = pl.repeat(None, n, dtype=pl.String, eager=True).alias(self.err_alias)
        else:
            if self.agg_df is not None:
                raw_val = (
                    pl.DataFrame({"__k": key_s})
                    .lazy()
                    .join(self.agg_df.lazy(), on="__k", how="left", maintain_order="left")
                    .select("__val")
                    .collect()["__val"]
                )
            else:
                raw_val = self._join_keys_against_partitions(key_s, cancel=cancel)
            val_s, err_s = self._finalize_val_and_err_from_raw(raw_val, n)

        val_s, err_s = self._apply_dynamic_overrides(raw_crit_s, val_s, err_s, cancel=cancel)
        return val_s.rename(self.val_alias), err_s.rename(self.err_alias)


def build_conditional_agg_lookup(
    *,
    val_alias: str,
    err_alias: str,
    func_name: CondAggKind,
    crit_col: ColumnRef,
    crit_start: int,
    crit_end: int,
    sum_col: ColumnRef | None,
    sum_start: int,
    crit_expr: pl.Expr,
    crit_kind: str,
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    max_ram_bytes: int | None = None,
    filter_keys: frozenset[str] | None = None,
) -> ConditionalAggLookup:
    """Build a bounded-RAM / OOC `ConditionalAggLookup` in a single streaming O(N) pass."""
    crit_cols = (crit_col,)
    sum_cols = (sum_col,) if sum_col is not None else None
    total_rows = max(0, crit_end - crit_start)
    filter_key_list: list[str] | None = list(filter_keys) if filter_keys is not None else None
    if total_rows == 0 or (filter_key_list is not None and not filter_key_list):
        return ConditionalAggLookup(
            val_alias=val_alias,
            err_alias=err_alias,
            func_name=func_name,
            crit_expr=crit_expr,
            crit_kind=crit_kind,
            crit_cols=crit_cols,
            crit_start=crit_start,
            crit_end=crit_end,
            sum_cols=sum_cols,
            sum_start=sum_start,
            snapshot=snapshot,
            overlay=overlay,
            temp_store=temp_store,
            agg_df=None,
            agg_ipc_path=None,
        )

    row_ids_path = (
        snapshot.view_row_ids_path
        if snapshot.view_row_ids_path is not None
        else snapshot.base_row_ids_path
    )
    eff_sum_col = sum_col if sum_col is not None else crit_col
    same_window = sum_col is None or sum_start == crit_start
    need_count = func_name == "AVERAGEIF"

    ooc_budget_bytes = (
        max(0, int(max_ram_bytes))
        if max_ram_bytes is not None
        else max(
            2 * 1024 * 1024,
            min(_IN_RAM_JOIN_MAX_BYTES, compute_ooc_key_budget_bytes(temp_store) // 2),
        )
    )

    if func_name == "COUNTIF":
        raw_schema = pa.schema([pa.field("__k", pa.string()), pa.field("__cnt", pa.int64())])
    elif func_name == "SUMIF":
        raw_schema = pa.schema([pa.field("__k", pa.string()), pa.field("__sum", pa.float64())])
    else:
        raw_schema = pa.schema(
            [
                pa.field("__k", pa.string()),
                pa.field("__sum", pa.float64()),
                pa.field("__cnt", pa.int64()),
            ]
        )

    num_parts = 32 if temp_store.memory_mode == "eco" else 16
    partials: list[pl.DataFrame] = []
    acc_bytes = 0
    spilled_to_ooc = False
    raw_part_paths: list[Path | None] = [None] * num_parts
    raw_part_writers: list[ManagedIpcWriter | None] = [None] * num_parts
    agg_part_paths: list[Path | None] = [None] * num_parts

    def _write_part_to_ooc(p_df: pl.DataFrame) -> None:
        if len(p_df) == 0:
            return
        parted = p_df.with_columns(
            _partition_id_expr("__k", num_parts).alias("__p")
        ).partition_by("__p", as_dict=True, include_key=False)
        for p_key, sub_df in parted.items():
            if len(sub_df) == 0:
                continue
            p_idx = int(p_key[0]) if isinstance(p_key, tuple) else int(p_key)
            w_p = raw_part_writers[p_idx]
            if w_p is None:
                rp = temp_store.next_path(prefix="condagg_rawp", suffix=".arrow")
                raw_part_paths[p_idx] = rp
                w_p = temp_store.create_writer(rp, raw_schema, force_disk=True)
                raw_part_writers[p_idx] = w_p
            _write_df_to_ipc_writer(sub_df, w_p, raw_schema)

    def _switch_to_ooc_spill() -> None:
        nonlocal spilled_to_ooc, acc_bytes
        if spilled_to_ooc:
            return
        temp_store.evict_read_cache()
        spilled_to_ooc = True
        for p_df in partials:
            _write_part_to_ooc(p_df)
        partials.clear()
        acc_bytes = 0

    try:
        pos = 0
        while pos < total_rows:
            if cancel is not None:
                cancel.raise_if_cancelled()
            take = min(BATCH_SIZE, total_rows - pos)
            c_pos = crit_start + pos
            c_pids: Sequence[int] | np.ndarray = (
                read_row_ids_slice_numpy(row_ids_path, c_pos, take, temp_store, use_cache=False)
                if row_ids_path is not None
                else range(c_pos, c_pos + take)
            )

            if func_name == "COUNTIF":
                df_c = read_columns_as_polars_frame(
                    (crit_col,), c_pids, temp_store, overlay=overlay, use_cache=False
                )
                k_s = _eval_canonical_match_key_series(
                    df_c[crit_col.col_id], _col_kind_from_dtype(df_c.schema[crit_col.col_id])
                )
                lf_c = pl.DataFrame({"__k": k_s}).lazy()
                if filter_key_list is not None:
                    lf_c = lf_c.filter(pl.col("__k").is_in(filter_key_list))
                part = (
                    lf_c.group_by("__k")
                    .agg(pl.len().cast(pl.Int64).alias("__cnt"))
                    .collect()
                )
            elif same_window:
                cols_to_read = (
                    (crit_col,)
                    if eff_sum_col.col_id == crit_col.col_id
                    else (crit_col, eff_sum_col)
                )
                df_b = read_columns_as_polars_frame(
                    cols_to_read, c_pids, temp_store, overlay=overlay, use_cache=False
                )
                k_s = _eval_canonical_match_key_series(
                    df_b[crit_col.col_id], _col_kind_from_dtype(df_b.schema[crit_col.col_id])
                )
                s_num = _sum_col_float_expr(eff_sum_col.col_id, df_b.schema[eff_sum_col.col_id])
                valid = s_num.is_not_null() & s_num.is_finite()
                if need_count:
                    lf_b = df_b.with_columns(k_s.alias("__k")).lazy().select(
                        [
                            pl.col("__k"),
                            pl.when(valid).then(s_num).otherwise(0.0).alias("__sv"),
                            valid.cast(pl.Int64).alias("__sn"),
                        ]
                    )
                    if filter_key_list is not None:
                        lf_b = lf_b.filter(pl.col("__k").is_in(filter_key_list))
                    part = (
                        lf_b.group_by("__k")
                        .agg(
                            [
                                pl.col("__sv").sum().alias("__sum"),
                                pl.col("__sn").sum().alias("__cnt"),
                            ]
                        )
                        .collect()
                    )
                else:
                    lf_b = df_b.with_columns(k_s.alias("__k")).lazy().select(
                        [
                            pl.col("__k"),
                            pl.when(valid).then(s_num).otherwise(0.0).alias("__sv"),
                        ]
                    )
                    if filter_key_list is not None:
                        lf_b = lf_b.filter(pl.col("__k").is_in(filter_key_list))
                    part = (
                        lf_b.group_by("__k")
                        .agg(pl.col("__sv").sum().alias("__sum"))
                        .collect()
                    )
            else:
                s_pos = sum_start + pos
                avail = max(0, min(take, snapshot.visible_rows - s_pos))
                if avail <= 0:
                    pos += take
                    continue
                c_pids_trim: Sequence[int] | np.ndarray = c_pids[:avail]
                s_pids: Sequence[int] | np.ndarray = (
                    read_row_ids_slice_numpy(
                        row_ids_path, s_pos, avail, temp_store, use_cache=False
                    )
                    if row_ids_path is not None
                    else range(s_pos, s_pos + avail)
                )
                df_c = read_columns_as_polars_frame(
                    (crit_col,), c_pids_trim, temp_store, overlay=overlay, use_cache=False
                )
                df_s = read_columns_as_polars_frame(
                    (eff_sum_col,), s_pids, temp_store, overlay=overlay, use_cache=False
                )
                k_s = _eval_canonical_match_key_series(
                    df_c[crit_col.col_id], _col_kind_from_dtype(df_c.schema[crit_col.col_id])
                )
                v_s = (
                    df_s.lazy()
                    .select(
                        _sum_col_float_expr(
                            eff_sum_col.col_id, df_s.schema[eff_sum_col.col_id]
                        ).alias("__v")
                    )
                    .collect()["__v"]
                )
                valid = pl.col("__v").is_not_null() & pl.col("__v").is_finite()
                if need_count:
                    lf_s = pl.DataFrame({"__k": k_s, "__v": v_s}).lazy().select(
                        [
                            pl.col("__k"),
                            pl.when(valid).then(pl.col("__v")).otherwise(0.0).alias("__sv"),
                            valid.cast(pl.Int64).alias("__sn"),
                        ]
                    )
                    if filter_key_list is not None:
                        lf_s = lf_s.filter(pl.col("__k").is_in(filter_key_list))
                    part = (
                        lf_s.group_by("__k")
                        .agg(
                            [
                                pl.col("__sv").sum().alias("__sum"),
                                pl.col("__sn").sum().alias("__cnt"),
                            ]
                        )
                        .collect()
                    )
                else:
                    lf_s = pl.DataFrame({"__k": k_s, "__v": v_s}).lazy().select(
                        [
                            pl.col("__k"),
                            pl.when(valid).then(pl.col("__v")).otherwise(0.0).alias("__sv"),
                        ]
                    )
                    if filter_key_list is not None:
                        lf_s = lf_s.filter(pl.col("__k").is_in(filter_key_list))
                    part = (
                        lf_s.group_by("__k")
                        .agg(pl.col("__sv").sum().alias("__sum"))
                        .collect()
                    )

            if spilled_to_ooc:
                _write_part_to_ooc(part)
            else:
                partials.append(part)
                acc_bytes += int(part.estimated_size())
                if acc_bytes > ooc_budget_bytes:
                    if len(partials) > 1:
                        compacted = _compact_partials(func_name, partials)
                        partials = [compacted]
                        acc_bytes = int(compacted.estimated_size())
                    if acc_bytes > ooc_budget_bytes:
                        _switch_to_ooc_spill()
                elif len(partials) >= _COMPACT_PARTIALS_THRESHOLD:
                    compacted = _compact_partials(func_name, partials)
                    partials = [compacted]
                    acc_bytes = int(compacted.estimated_size())

            pos += take

        if spilled_to_ooc:
            for i, w_p in enumerate(raw_part_writers):
                if w_p is not None:
                    w_p.close()
                    raw_part_writers[i] = None

            agg_schema = pa.schema([pa.field("__k", pa.string()), pa.field("__val", pa.float64())])
            for p_idx in range(num_parts):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                rp = raw_part_paths[p_idx]
                if rp is None:
                    continue
                lf = scan_ipc_no_mmap(rp)
                if func_name == "COUNTIF":
                    agg_lf = lf.group_by("__k").agg(
                        pl.col("__cnt").sum().cast(pl.Float64).alias("__val")
                    )
                elif func_name == "SUMIF":
                    agg_lf = lf.group_by("__k").agg(
                        pl.col("__sum").sum().cast(pl.Float64).alias("__val")
                    )
                else:
                    agg_lf = (
                        lf.group_by("__k")
                        .agg(
                            [
                                pl.col("__sum").sum().alias("__sum"),
                                pl.col("__cnt").sum().alias("__cnt"),
                            ]
                        )
                        .filter(pl.col("__cnt") > 0)
                        .select(
                            [
                                pl.col("__k"),
                                (pl.col("__sum") / pl.col("__cnt").cast(pl.Float64))
                                .cast(pl.Float64)
                                .alias("__val"),
                            ]
                        )
                    )
                part_agg_path = temp_store.next_path(prefix="condagg_tbl", suffix=".arrow")
                wrote_any = False
                with (
                    temp_store.polars_ooc_query(),
                    temp_store.create_writer(
                        part_agg_path, agg_schema, force_disk=True
                    ) as agg_writer,
                ):
                    for batch_df in agg_lf.collect_batches(
                        chunk_size=BATCH_SIZE, lazy=True, engine="streaming"
                    ):
                        if cancel is not None:
                            cancel.raise_if_cancelled()
                        if len(batch_df) > 0:
                            _write_df_to_ipc_writer(batch_df, agg_writer, agg_schema)
                            wrote_any = True
                _safe_remove_scratch(temp_store, rp)
                raw_part_paths[p_idx] = None
                if wrote_any:
                    agg_part_paths[p_idx] = part_agg_path
                else:
                    _safe_remove_scratch(temp_store, part_agg_path)

            return ConditionalAggLookup(
                val_alias=val_alias,
                err_alias=err_alias,
                func_name=func_name,
                crit_expr=crit_expr,
                crit_kind=crit_kind,
                crit_cols=crit_cols,
                crit_start=crit_start,
                crit_end=crit_end,
                sum_cols=sum_cols,
                sum_start=sum_start,
                snapshot=snapshot,
                overlay=overlay,
                temp_store=temp_store,
                agg_df=None,
                agg_part_paths=tuple(agg_part_paths),
            )

        if not partials:
            return ConditionalAggLookup(
                val_alias=val_alias,
                err_alias=err_alias,
                func_name=func_name,
                crit_expr=crit_expr,
                crit_kind=crit_kind,
                crit_cols=crit_cols,
                crit_start=crit_start,
                crit_end=crit_end,
                sum_cols=sum_cols,
                sum_start=sum_start,
                snapshot=snapshot,
                overlay=overlay,
                temp_store=temp_store,
                agg_df=None,
                agg_ipc_path=None,
            )

        compacted = _compact_partials(func_name, partials)
        if func_name == "COUNTIF":
            agg_df: pl.DataFrame | None = compacted.select(
                [pl.col("__k"), pl.col("__cnt").cast(pl.Float64).alias("__val")]
            )
        elif func_name == "SUMIF":
            agg_df = compacted.select(
                [pl.col("__k"), pl.col("__sum").cast(pl.Float64).alias("__val")]
            )
        else:
            valid_groups = compacted.filter(pl.col("__cnt") > 0)
            if len(valid_groups) == 0:
                agg_df = None
            else:
                agg_df = valid_groups.select(
                    [
                        pl.col("__k"),
                        (pl.col("__sum") / pl.col("__cnt").cast(pl.Float64))
                        .cast(pl.Float64)
                        .alias("__val"),
                    ]
                )

        return ConditionalAggLookup(
            val_alias=val_alias,
            err_alias=err_alias,
            func_name=func_name,
            crit_expr=crit_expr,
            crit_kind=crit_kind,
            crit_cols=crit_cols,
            crit_start=crit_start,
            crit_end=crit_end,
            sum_cols=sum_cols,
            sum_start=sum_start,
            snapshot=snapshot,
            overlay=overlay,
            temp_store=temp_store,
            agg_df=agg_df,
            agg_ipc_path=None,
        )
    except BaseException:
        for i, w_p in enumerate(raw_part_writers):
            if w_p is not None:
                try:
                    w_p.abort()
                except Exception:
                    pass
                raw_part_writers[i] = None
        for i, rp in enumerate(raw_part_paths):
            if rp is not None:
                _safe_remove_scratch(temp_store, rp)
                raw_part_paths[i] = None
        for i, ap in enumerate(agg_part_paths):
            if ap is not None:
                _safe_remove_scratch(temp_store, ap)
                agg_part_paths[i] = None
        raise
