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

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import polars as pl

from csv_editor.engine.calc_parser import ERR_DIV0, ERR_VALUE, CalcError, is_calc_error_value
from csv_editor.engine.exporter import (
    read_columns_as_polars_frame,
    read_row_ids_slice,
)
from csv_editor.engine.numbers import build_parse_float_expr, parse_number_scalar
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import BATCH_SIZE, ColumnRef, TableSnapshot
from csv_editor.i18n import t

CondAggKind = Literal["COUNTIF", "SUMIF", "AVERAGEIF"]
_OP_PREFIXES: tuple[str, ...] = ("<>", "<=", ">=", "<", ">", "=")
MAX_WILDCARD_PATTERN_LEN: int = 1_024
MAX_WILDCARD_STAR_COUNT: int = 32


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
                unesc = unescape_calc_wildcards(rhs).lower()
                return ParsedCriteria(
                    mode="text_eq" if op == "=" else "text_ne",
                    op=op,
                    text_val=unesc,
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
    return ParsedCriteria(mode="text_eq", op="=", text_val=unescape_calc_wildcards(s).lower())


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
            return col.fill_null(False) == crit.bool_val if crit.bool_val else (
                col.is_not_null() & (~col)
            )
        target_toks = ["TRUE", "WAHR"] if crit.bool_val else ["FALSE", "FALSCH"]
        return str_e.str.strip_chars().str.to_uppercase().is_in(target_toks)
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
    total_count = 0
    total_sum = 0.0
    total_num_count = 0

    pos = 0
    while pos < total_rows:
        take = min(BATCH_SIZE, total_rows - pos)
        c_pos = crit_start + pos
        if row_ids_path is not None:
            c_pids: Sequence[int] = read_row_ids_slice(row_ids_path, c_pos, take, temp_store)
        else:
            c_pids = range(c_pos, c_pos + take)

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
            res_row = df_c.select(exprs).row(0)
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
                agg_exprs.append(valid.sum().alias(f"__n_{i}"))
            row_vals = df_both.select(agg_exprs).row(0)
            for i in range(n_pairs):
                total_sum += float(row_vals[2 * i] or 0.0)
                total_num_count += int(row_vals[2 * i + 1] or 0)
        else:
            s_pos = sum_start + pos
            avail_sum = max(0, min(take, snapshot.visible_rows - s_pos))
            if avail_sum <= 0:
                pos += take
                continue
            c_pids_trim = c_pids[:avail_sum]
            if row_ids_path is not None:
                s_pids: Sequence[int] = read_row_ids_slice(
                    row_ids_path, s_pos, avail_sum, temp_store
                )
            else:
                s_pids = range(s_pos, s_pos + avail_sum)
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
                mask_s = df_c.select(
                    _build_criteria_mask_expr(cc.col_id, df_c.schema[cc.col_id], parsed_crit).alias(
                        "__m"
                    )
                )["__m"]
                num_s = df_s.select(
                    _sum_col_float_expr(sc.col_id, df_s.schema[sc.col_id]).alias("__v")
                )["__v"]
                valid_comb = (
                    pl.col("__m") & pl.col("__v").is_not_null() & pl.col("__v").is_finite()
                )
                comb = pl.DataFrame({"__m": mask_s, "__v": num_s}).select(
                    [
                        pl.when(valid_comb).then(pl.col("__v")).otherwise(0.0).sum().alias("s"),
                        valid_comb.sum().alias("n"),
                    ]
                )
                total_sum += float(comb["s"][0] or 0.0)
                total_num_count += int(comb["n"][0] or 0)

        pos += take

    if func_name == "COUNTIF":
        return total_count
    if func_name == "SUMIF":
        return total_sum
    if total_num_count == 0:
        raise CalcError(ERR_DIV0, t("engine.formulas.err_div_zero"))
    return total_sum / total_num_count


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
) -> bool:
    """Stream-scan all 65k batches of `col` for Calc operator/wildcard criteria syntax."""
    if snapshot.visible_rows <= 0:
        return False
    col_ov = overlay.get(col.col_id)
    if col.dtype.is_numeric() or col.dtype == pl.Boolean:
        if not col_ov:
            return False
        for v in col_ov.values():
            if isinstance(v, str) and re.search(r"^(?:<>|<=|>=|<|>|=)|[*?]", v):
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
        take = min(BATCH_SIZE, total - pos)
        pids: Sequence[int] = (
            read_row_ids_slice(row_ids_path, pos, take, temp_store)
            if row_ids_path is not None
            else range(pos, pos + take)
        )
        df = read_columns_as_polars_frame(
            (col,), pids, temp_store, overlay=overlay, use_cache=False
        )
        s = df[col.col_id].cast(pl.String, strict=False).drop_nulls()
        if len(s) > 0 and bool(s.str.contains(r"^(?:<>|<=|>=|<|>|=)|[*?]").any()):
            return True
        pos += take
    return False


def build_hash_lookup_conditional_agg(
    func_name: CondAggKind,
    crit_col: ColumnRef,
    crit_start: int,
    crit_end: int,
    sum_col: ColumnRef | None,
    sum_start: int,
    lookup_key_expr: pl.Expr,
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    temp_store: TempStore,
    *,
    abort_on_dynamic_key: bool = False,
) -> tuple[pl.Expr, pl.Expr | None] | None:
    """Run a single O(N) 65k-batch hash aggregation and return `(val_expr, err_expr)`.

    Uses Polars `group_by` per 65k batch (bounded memory, strict TempStore streaming)
    merged into a compact lookup table and evaluated in O(1) per row via `replace_strict`.
    """
    total_rows = max(0, crit_end - crit_start)
    if total_rows == 0:
        if func_name == "AVERAGEIF":
            return pl.lit(None, dtype=pl.Float64), pl.lit(ERR_DIV0)
        return pl.lit(0.0, dtype=pl.Float64), None

    row_ids_path = (
        snapshot.view_row_ids_path
        if snapshot.view_row_ids_path is not None
        else snapshot.base_row_ids_path
    )
    eff_sum_col = sum_col if sum_col is not None else crit_col
    same_window = sum_col is None or sum_start == crit_start

    partials: list[pl.DataFrame] = []
    pos = 0
    while pos < total_rows:
        take = min(BATCH_SIZE, total_rows - pos)
        c_pos = crit_start + pos
        c_pids: Sequence[int] = (
            read_row_ids_slice(row_ids_path, c_pos, take, temp_store)
            if row_ids_path is not None
            else range(c_pos, c_pos + take)
        )

        if func_name == "COUNTIF":
            df_c = read_columns_as_polars_frame(
                (crit_col,), c_pids, temp_store, overlay=overlay, use_cache=False
            )
            k_expr = build_canonical_match_key_expr(
                pl.col(crit_col.col_id), _col_kind_from_dtype(df_c.schema[crit_col.col_id])
            ).alias("__k")
            part = df_c.select(k_expr).group_by("__k").agg(pl.len().cast(pl.Int64).alias("__cnt"))
            partials.append(part)
        elif same_window:
            cols_to_read = (
                (crit_col,) if eff_sum_col.col_id == crit_col.col_id else (crit_col, eff_sum_col)
            )
            df_b = read_columns_as_polars_frame(
                cols_to_read, c_pids, temp_store, overlay=overlay, use_cache=False
            )
            k_expr = build_canonical_match_key_expr(
                pl.col(crit_col.col_id), _col_kind_from_dtype(df_b.schema[crit_col.col_id])
            ).alias("__k")
            s_num = _sum_col_float_expr(eff_sum_col.col_id, df_b.schema[eff_sum_col.col_id])
            valid = s_num.is_not_null() & s_num.is_finite()
            part = (
                df_b.select(
                    [
                        k_expr,
                        pl.when(valid).then(s_num).otherwise(0.0).alias("__sv"),
                        valid.cast(pl.Int64).alias("__sn"),
                    ]
                )
                .group_by("__k")
                .agg([pl.col("__sv").sum().alias("__sum"), pl.col("__sn").sum().alias("__cnt")])
            )
            partials.append(part)
        else:
            s_pos = sum_start + pos
            avail = max(0, min(take, snapshot.visible_rows - s_pos))
            if avail <= 0:
                pos += take
                continue
            c_pids_trim = c_pids[:avail]
            s_pids: Sequence[int] = (
                read_row_ids_slice(row_ids_path, s_pos, avail, temp_store)
                if row_ids_path is not None
                else range(s_pos, s_pos + avail)
            )
            df_c = read_columns_as_polars_frame(
                (crit_col,), c_pids_trim, temp_store, overlay=overlay, use_cache=False
            )
            df_s = read_columns_as_polars_frame(
                (eff_sum_col,), s_pids, temp_store, overlay=overlay, use_cache=False
            )
            k_s = df_c.select(
                build_canonical_match_key_expr(
                    pl.col(crit_col.col_id), _col_kind_from_dtype(df_c.schema[crit_col.col_id])
                ).alias("__k")
            )["__k"]
            v_s = df_s.select(
                _sum_col_float_expr(eff_sum_col.col_id, df_s.schema[eff_sum_col.col_id]).alias(
                    "__v"
                )
            )["__v"]
            valid = pl.col("__v").is_not_null() & pl.col("__v").is_finite()
            part = (
                pl.DataFrame({"__k": k_s, "__v": v_s})
                .select(
                    [
                        pl.col("__k"),
                        pl.when(valid).then(pl.col("__v")).otherwise(0.0).alias("__sv"),
                        valid.cast(pl.Int64).alias("__sn"),
                    ]
                )
                .group_by("__k")
                .agg([pl.col("__sv").sum().alias("__sum"), pl.col("__sn").sum().alias("__cnt")])
            )
            partials.append(part)

        pos += take

    if not partials:
        if func_name == "AVERAGEIF":
            return pl.lit(None, dtype=pl.Float64), pl.lit(ERR_DIV0)
        return pl.lit(0.0, dtype=pl.Float64), None

    combined = partials[0] if len(partials) == 1 else pl.concat(partials, rechunk=False)

    if func_name == "COUNTIF":
        agg = combined.group_by("__k").agg(pl.col("__cnt").sum().cast(pl.Float64).alias("__val"))
        keys_s = agg["__k"]
        if abort_on_dynamic_key and bool(
            keys_s.str.contains(r"^\x01S:(?:<>|<=|>=|<|>|=)|[*?]").any()
        ):
            return None
        vals_s = agg["__val"]
        return (
            lookup_key_expr.replace_strict(
                keys_s, vals_s, default=0.0, return_dtype=pl.Float64
            ),
            None,
        )

    agg = combined.group_by("__k").agg(
        [pl.col("__sum").sum().alias("__sum"), pl.col("__cnt").sum().alias("__cnt")]
    )
    if abort_on_dynamic_key and bool(
        agg["__k"].str.contains(r"^\x01S:(?:<>|<=|>=|<|>|=)|[*?]").any()
    ):
        return None
    if func_name == "SUMIF":
        keys_s = agg["__k"]
        vals_s = agg["__sum"].cast(pl.Float64)
        return (
            lookup_key_expr.replace_strict(
                keys_s, vals_s, default=0.0, return_dtype=pl.Float64
            ),
            None,
        )

    # AVERAGEIF: groups with __cnt > 0 map to __sum / __cnt; missing / __cnt == 0 -> #DIV/0!
    valid_groups = agg.filter(pl.col("__cnt") > 0)
    if len(valid_groups) == 0:
        return pl.lit(None, dtype=pl.Float64), pl.lit(ERR_DIV0)
    keys_s = valid_groups["__k"]
    avg_s = (valid_groups["__sum"] / valid_groups["__cnt"].cast(pl.Float64)).cast(pl.Float64)
    val_expr = lookup_key_expr.replace_strict(
        keys_s, avg_s, default=None, return_dtype=pl.Float64
    )
    err_expr = pl.when(val_expr.is_null()).then(pl.lit(ERR_DIV0)).otherwise(None)
    return val_expr, err_expr
