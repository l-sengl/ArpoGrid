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
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import pyarrow as pa

from csv_editor.engine._out_of_core import compute_ooc_key_budget_bytes, scan_ipc_no_mmap
from csv_editor.engine.calc_parser import ERR_DIV0, ERR_VALUE, CalcError, is_calc_error_value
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
MAX_WILDCARD_PATTERN_LEN: int = 1_024
MAX_WILDCARD_STAR_COUNT: int = 32
_COMPACT_PARTIALS_THRESHOLD: int = 8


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
    """Bounded-RAM / OOC lookup table for column-wide COUNTIF / SUMIF / AVERAGEIF.

    - Low/medium cardinality: keeps deduplicated `(__k, __val)` DataFrame in RAM and joins
      each batch once (avoiding 153x/306x `replace_strict` hashmap rebuilds).
    - High cardinality (exceeding budget): spills partial aggregates to a `TempStore` LZ4 IPC
      file, aggregates via `scan_ipc_no_mmap` + `engine="streaming"`, and evaluates batches
      via streaming left-join with deterministic scratch cleanup.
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
        self.agg_ipc_path = agg_ipc_path
        self._dyn_cache: dict[str, tuple[float | None, str | None]] = {}
        self._finalizer: weakref.finalize | None = (
            weakref.finalize(self, _safe_remove_scratch, temp_store, agg_ipc_path)
            if agg_ipc_path is not None
            else None
        )
        _ACTIVE_COND_AGG_LOOKUPS[val_alias] = self
        _ACTIVE_COND_AGG_LOOKUPS[err_alias] = self

    @property
    def is_ooc(self) -> bool:
        return self.agg_ipc_path is not None

    def close(self) -> None:
        """Deterministically remove any OOC scratch IPC file from `TempStore`."""
        path = self.agg_ipc_path
        self.agg_ipc_path = None
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None
        if path is not None:
            _safe_remove_scratch(self.temp_store, path)

    def apply_to_batch(
        self,
        df: pl.DataFrame,
        *,
        cancel: CancelToken | None = None,
    ) -> tuple[pl.Series, pl.Series]:
        """Compute `(val_series, err_series)` for one 65k batch DataFrame."""
        n = len(df)
        if n == 0:
            return (
                pl.Series(self.val_alias, [], dtype=pl.Float64),
                pl.Series(self.err_alias, [], dtype=pl.String),
            )

        key_df = (
            df.lazy()
            .select(
                self.crit_expr.alias("__raw_crit__"),
                build_canonical_match_key_expr(self.crit_expr, self.crit_kind).alias("__k"),
            )
            .collect()
        )
        raw_crit_s = key_df["__raw_crit__"]
        key_s = key_df["__k"]
        if len(raw_crit_s) == 1 and n > 1:
            raw_crit_s = pl.repeat(raw_crit_s[0], n, dtype=raw_crit_s.dtype, eager=True)
        if len(key_s) == 1 and n > 1:
            key_s = pl.repeat(key_s[0], n, dtype=key_s.dtype, eager=True)

        dyn_mask: pl.Series | None = None
        if raw_crit_s.dtype == pl.String:
            cand_mask = raw_crit_s.is_not_null() & raw_crit_s.str.contains(_DYNAMIC_CRIT_RE)
            if bool(cand_mask.any()):
                dyn_mask = cand_mask

        if self.agg_df is None and self.agg_ipc_path is None:
            if self.func_name == "AVERAGEIF":
                val_s = pl.repeat(None, n, dtype=pl.Float64, eager=True).alias(self.val_alias)
                err_s = pl.repeat(ERR_DIV0, n, dtype=pl.String, eager=True).alias(self.err_alias)
            else:
                val_s = pl.repeat(0.0, n, dtype=pl.Float64, eager=True).alias(self.val_alias)
                err_s = pl.repeat(None, n, dtype=pl.String, eager=True).alias(self.err_alias)
        else:
            left_lf = pl.DataFrame({"__k": key_s}).lazy()
            if self.agg_df is not None:
                joined = (
                    left_lf.join(self.agg_df.lazy(), on="__k", how="left", maintain_order="left")
                    .select("__val")
                    .collect()
                )
            else:
                assert self.agg_ipc_path is not None
                joined = (
                    left_lf.join(
                        scan_ipc_no_mmap(self.agg_ipc_path),
                        on="__k",
                        how="left",
                        maintain_order="left",
                    )
                    .select("__val")
                    .collect(engine="streaming")
                )
            raw_val = joined["__val"]
            if self.func_name == "AVERAGEIF":
                val_s = raw_val.cast(pl.Float64).alias(self.val_alias)
                err_s = (
                    pl.DataFrame({"_v": val_s})
                    .lazy()
                    .select(
                        pl.when(pl.col("_v").is_null())
                        .then(pl.lit(ERR_DIV0))
                        .otherwise(None)
                        .cast(pl.String)
                        .alias(self.err_alias)
                    )
                    .collect()[self.err_alias]
                )
            else:
                val_s = raw_val.fill_null(0.0).cast(pl.Float64).alias(self.val_alias)
                err_s = pl.repeat(None, n, dtype=pl.String, eager=True).alias(self.err_alias)

        if dyn_mask is not None:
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
        else max(2 * 1024 * 1024, compute_ooc_key_budget_bytes(temp_store) // 2)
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

    partials: list[pl.DataFrame] = []
    acc_bytes = 0
    raw_spill_path: Path | None = None
    raw_writer: ManagedIpcWriter | None = None
    agg_ipc_path: Path | None = None

    def _switch_to_ooc_spill() -> None:
        nonlocal raw_spill_path, raw_writer, acc_bytes
        if raw_writer is not None:
            return
        temp_store.evict_read_cache()
        raw_spill_path = temp_store.next_path(prefix="condagg_raw", suffix=".arrow")
        raw_writer = temp_store.create_writer(raw_spill_path, raw_schema, force_disk=True)
        for p_df in partials:
            _write_df_to_ipc_writer(p_df, raw_writer, raw_schema)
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
                k_expr = build_canonical_match_key_expr(
                    pl.col(crit_col.col_id), _col_kind_from_dtype(df_c.schema[crit_col.col_id])
                ).alias("__k")
                lf_c = df_c.lazy().select(k_expr)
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
                k_expr = build_canonical_match_key_expr(
                    pl.col(crit_col.col_id), _col_kind_from_dtype(df_b.schema[crit_col.col_id])
                ).alias("__k")
                s_num = _sum_col_float_expr(eff_sum_col.col_id, df_b.schema[eff_sum_col.col_id])
                valid = s_num.is_not_null() & s_num.is_finite()
                if need_count:
                    lf_b = df_b.lazy().select(
                        [
                            k_expr,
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
                    lf_b = df_b.lazy().select(
                        [
                            k_expr,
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
                k_s = (
                    df_c.lazy()
                    .select(
                        build_canonical_match_key_expr(
                            pl.col(crit_col.col_id),
                            _col_kind_from_dtype(df_c.schema[crit_col.col_id]),
                        ).alias("__k")
                    )
                    .collect()["__k"]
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

            if raw_writer is not None:
                _write_df_to_ipc_writer(part, raw_writer, raw_schema)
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

        if raw_writer is not None:
            raw_writer.close()
            raw_writer = None
            assert raw_spill_path is not None
            lf = scan_ipc_no_mmap(raw_spill_path)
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

            agg_schema = pa.schema([pa.field("__k", pa.string()), pa.field("__val", pa.float64())])
            agg_ipc_path = temp_store.next_path(prefix="condagg_tbl", suffix=".arrow")
            wrote_any = False
            with temp_store.create_writer(agg_ipc_path, agg_schema, force_disk=True) as agg_writer:
                for batch_df in agg_lf.collect_batches(
                    chunk_size=BATCH_SIZE, lazy=True, engine="streaming"
                ):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    if len(batch_df) > 0:
                        _write_df_to_ipc_writer(batch_df, agg_writer, agg_schema)
                        wrote_any = True
            _safe_remove_scratch(temp_store, raw_spill_path)
            raw_spill_path = None
            if not wrote_any:
                _safe_remove_scratch(temp_store, agg_ipc_path)
                agg_ipc_path = None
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
                agg_ipc_path=agg_ipc_path,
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
        if raw_writer is not None:
            raw_writer.abort()
        elif raw_spill_path is not None:
            _safe_remove_scratch(temp_store, raw_spill_path)
        if agg_ipc_path is not None:
            _safe_remove_scratch(temp_store, agg_ipc_path)
        raise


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
    cancel: CancelToken | None = None,
) -> tuple[pl.Expr, pl.Expr | None] | None:
    """Run a single O(N) 65k-batch hash aggregation and return `(val_expr, err_expr)`.

    Backwards-compatible expression helper; `FormulaCompiler` uses `build_conditional_agg_lookup`
    which supports OOC streaming left-joins and isolated dynamic wildcard/operator keys.
    """
    lookup = build_conditional_agg_lookup(
        val_alias="__val",
        err_alias="__err",
        func_name=func_name,
        crit_col=crit_col,
        crit_start=crit_start,
        crit_end=crit_end,
        sum_col=sum_col,
        sum_start=sum_start,
        crit_expr=lookup_key_expr,
        crit_kind="any",
        snapshot=snapshot,
        overlay=overlay,
        temp_store=temp_store,
        cancel=cancel,
    )
    try:
        if lookup.agg_df is None and lookup.agg_ipc_path is None:
            if func_name == "AVERAGEIF":
                return pl.lit(None, dtype=pl.Float64), pl.lit(ERR_DIV0)
            return pl.lit(0.0, dtype=pl.Float64), None
        agg = (
            lookup.agg_df
            if lookup.agg_df is not None
            else scan_ipc_no_mmap(lookup.agg_ipc_path).collect()  # type: ignore[arg-type]
        )
        keys_s = agg["__k"]
        if abort_on_dynamic_key and bool(
            keys_s.str.contains(r"^\x01S:(?:<>|<=|>=|<|>|=)|[*?]").any()
        ):
            return None
        vals_s = agg["__val"]
        if func_name in ("COUNTIF", "SUMIF"):
            return (
                lookup_key_expr.replace_strict(
                    keys_s, vals_s, default=0.0, return_dtype=pl.Float64
                ),
                None,
            )
        val_expr = lookup_key_expr.replace_strict(
            keys_s, vals_s, default=None, return_dtype=pl.Float64
        )
        err_expr = pl.when(val_expr.is_null()).then(pl.lit(ERR_DIV0)).otherwise(None)
        return val_expr, err_expr
    finally:
        lookup.close()
