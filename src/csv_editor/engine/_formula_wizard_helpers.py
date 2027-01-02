"""Headless Formula Wizard helpers: live <1ms inspection, friendly errors & grid `=...` guard.

No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from csv_editor.engine._calc_compiler import (
    formula_has_range_ref,
    validate_column_formula_row_semantics,
)
from csv_editor.engine.calc_parser import (
    ERR_DIV0,
    ERR_NA,
    ERR_NAME,
    ERR_NUM,
    ERR_REF,
    ERR_VALUE,
    BinOpNode,
    CalcError,
    CalcNode,
    CellRefNode,
    ErrorNode,
    FuncCallNode,
    RangeRefNode,
    UnaryOpNode,
    UnknownNameNode,
    error_detail_for_code,
    parse_calc_formula,
    shift_calc_formula,
)
from csv_editor.engine.types import ColumnRef, ExpressionMode, excel_col_name
from csv_editor.i18n import t

LARGE_TABLE_PREVIEW_THRESHOLD: int = 100_000
MAX_PREVIEW_INPUT_COLS: int = 4

_LOOKUP_HINT_FUNCS: frozenset[str] = frozenset(
    {
        "VLOOKUP",
        "SVERWEIS",
        "HLOOKUP",
        "WVERWEIS",
        "XLOOKUP",
        "XVERWEIS",
        "MATCH",
        "VERGLEICH",
        "INDEX",
        "LOOKUP",
        "VERWEIS",
    }
)

_WHOLE_COL_AGG_FUNCS: frozenset[str] = frozenset(
    {
        "COUNTIF",
        "ZÄHLENWENN",
        "ZAEHLENWENN",
        "SUMIF",
        "SUMMEWENN",
        "AVERAGEIF",
        "MITTELWERTWENN",
        "SUM",
        "SUMME",
        "AVG",
        "AVERAGE",
        "MITTELWERT",
        "MIN",
        "MAX",
        "COUNT",
        "ANZAHL",
        "COUNTA",
        "ANZAHL2",
    }
)

_DIVIDER_CHARS: frozenset[str] = frozenset("=-_*~#+|/\\ \t")


@dataclass(frozen=True, slots=True)
class FormulaInspection:
    """Result of an instant (< 1 ms, 0 data reads) live syntax & rule check."""

    valid: bool
    error_message: str | None = None
    referenced_col_indices: tuple[int, ...] = ()
    uses_whole_column_or_agg: bool = False
    is_constant_or_global_agg: bool = False
    unknown_func_name: str | None = None


@dataclass(frozen=True, slots=True)
class ExpressionPreviewResult:
    """Detailed 20-row preview with referenced input columns and plain-language row errors."""

    input_col_ids: tuple[str, ...]
    input_rows: list[list[Any]]
    result_values: list[Any]
    row_errors: list[str | None]
    error_count_in_sample: int


def is_probable_grid_formula(new_text: str, old_text: str = "") -> bool:
    """Return True if a manual single-cell edit looks like a new Calc formula.

    Explicitly returns False for:
    - Re-editing a cell that already started with `=` (existing `=`-prefixed text)
    - Empty or bare `=` / `= ` / `==` / `===` / `=---` text & divider markers
    - Strings not beginning with `=` followed by a plausible formula start token
    """
    if old_text.startswith("="):
        return False
    if not new_text.startswith("=") or len(new_text) < 2:
        return False
    body = new_text[1:]
    first = body[0]
    if first.isspace() or first == "=":
        return False
    stripped = body.strip()
    if not stripped or all(ch in _DIVIDER_CHARS for ch in stripped):
        return False
    if first.isalpha() or first.isdigit() or first in ("(", "+", "-", '"', "$", "_"):
        return True
    return False


def normalize_grid_formula_to_row1(formula: str, source_row_0based: int) -> str:
    """Normalize a formula typed on `source_row_0based` (e.g. `=A5*1,19`) to row 1 (`=A1*1,19`)."""
    if source_row_0based <= 0 or not formula.lstrip().startswith("="):
        return formula
    try:
        rel_row = validate_column_formula_row_semantics(formula)
    except ValueError:
        return formula
    if rel_row <= 0:
        return formula
    shifted = shift_calc_formula(formula, row_delta=-rel_row, col_delta=0)
    if ERR_REF in shifted and ERR_REF not in formula:
        return formula
    return shifted


def format_friendly_calc_error(
    code: str,
    detail: str | None = None,
    *,
    unknown_func: str | None = None,
    bad_text_sample: str | None = None,
) -> str:
    """Translate a Calc error code / diagnostic into a helpful plain-language explanation."""
    if code == ERR_DIV0:
        return t("dialogs.formula_wizard.err_div_zero_tip")
    if code == ERR_NAME:
        fn_upper = (unknown_func or "").upper()
        if fn_upper in _LOOKUP_HINT_FUNCS:
            return t("dialogs.formula_wizard.err_lookup_func_tip", name=unknown_func)
        if unknown_func:
            return t("dialogs.formula_wizard.err_unknown_func", name=unknown_func)
        if detail:
            return detail
        return error_detail_for_code(ERR_NAME)
    if code == ERR_VALUE:
        if bad_text_sample is not None:
            sample_clean = bad_text_sample.replace("\n", " ")[:40]
            return t("dialogs.formula_wizard.err_text_not_number", value=sample_clean)
        if detail and detail != ERR_VALUE:
            return detail
        return t("dialogs.formula_wizard.err_value_tip")
    if code == ERR_REF:
        if detail and detail != ERR_REF:
            return detail
        return t("dialogs.formula_wizard.err_ref_tip")
    if code == ERR_NUM:
        if detail and detail != ERR_NUM:
            return detail
        return t("dialogs.formula_wizard.err_num_tip")
    if code == ERR_NA:
        return t("dialogs.formula_wizard.err_na_tip")
    if code == "#FEHLER":
        return detail or t("dialogs.formula_wizard.err_python_row")
    return detail or error_detail_for_code(code)


def _find_unknown_func_in_ast(node: CalcNode, known_funcs: frozenset[str]) -> str | None:
    stack: list[CalcNode] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, FuncCallNode):
            if cur.name.upper() not in known_funcs:
                return cur.name
            for arg in reversed(cur.args):
                stack.append(arg)
        elif isinstance(cur, UnaryOpNode):
            stack.append(cur.operand)
        elif isinstance(cur, BinOpNode):
            stack.append(cur.right)
            stack.append(cur.left)
    return None


def _find_unknown_name_in_ast(node: CalcNode) -> str | None:
    stack: list[CalcNode] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, UnknownNameNode):
            return cur.name
        if isinstance(cur, UnaryOpNode):
            stack.append(cur.operand)
        elif isinstance(cur, BinOpNode):
            stack.append(cur.right)
            stack.append(cur.left)
        elif isinstance(cur, FuncCallNode):
            for arg in reversed(cur.args):
                stack.append(arg)
    return None


def _find_bad_col_ref_in_ast(node: CalcNode, num_cols: int) -> str | None:
    stack: list[CalcNode] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, CellRefNode):
            if cur.col_idx < 0 or cur.col_idx >= num_cols:
                c_str = excel_col_name(cur.col_idx) if cur.col_idx >= 0 else "?"
                return f"{c_str}{cur.row_idx + 1}"
        elif isinstance(cur, RangeRefNode):
            if (
                cur.start_col < 0
                or cur.end_col < 0
                or cur.start_col >= num_cols
                or cur.end_col >= num_cols
            ):
                c1 = excel_col_name(cur.start_col) if cur.start_col >= 0 else "?"
                c2 = excel_col_name(cur.end_col) if cur.end_col >= 0 else "?"
                return f"{c1}:{c2}"
        elif isinstance(cur, UnaryOpNode):
            stack.append(cur.operand)
        elif isinstance(cur, BinOpNode):
            stack.append(cur.right)
            stack.append(cur.left)
        elif isinstance(cur, FuncCallNode):
            for arg in reversed(cur.args):
                stack.append(arg)
    return None


def inspect_expression_live(
    expr_text: str,
    mode: ExpressionMode,
    columns: Sequence[ColumnRef],
    *,
    total_rows: int = 0,
) -> FormulaInspection:
    """Instant (< 1 ms, 0 data reads) validation and metadata extraction for the Formula Wizard."""
    text = expr_text.strip()
    if not text:
        return FormulaInspection(valid=False, error_message=None)

    num_cols = len(columns)

    if mode == "calc":
        try:
            tree = parse_calc_formula(text)
        except CalcError as exc:
            return FormulaInspection(
                valid=False,
                error_message=exc.detail or exc.code,
            )

        # Reject bare syntax/ref error literals only when invalidly parsed
        if isinstance(tree, ErrorNode) and tree.code == ERR_REF:
            return FormulaInspection(
                valid=False,
                error_message=format_friendly_calc_error(ERR_REF),
            )

        # Check unknown function names with helpful tips (e.g. SVERWEIS / VLOOKUP)
        from csv_editor.engine.formulas import FUNC_ALIASES

        known_funcs = frozenset(FUNC_ALIASES.keys())
        unk_fn = _find_unknown_func_in_ast(tree, known_funcs)
        if unk_fn is not None:
            return FormulaInspection(
                valid=False,
                error_message=format_friendly_calc_error(ERR_NAME, unknown_func=unk_fn),
                unknown_func_name=unk_fn,
            )

        unk_ident = _find_unknown_name_in_ast(tree)
        if unk_ident is not None:
            return FormulaInspection(
                valid=False,
                error_message=t("dialogs.formula_wizard.err_unknown_name_tip", name=unk_ident),
            )

        bad_ref = _find_bad_col_ref_in_ast(tree, num_cols)
        if bad_ref is not None:
            max_col = excel_col_name(num_cols - 1) if num_cols > 0 else "A"
            return FormulaInspection(
                valid=False,
                error_message=t(
                    "dialogs.formula_wizard.err_col_out_of_range",
                    ref=bad_ref,
                    max_col=max_col,
                ),
            )

        # Strict per-row semantics check (rejects =A2-A1, =SUMME(A1:A5), etc.)
        try:
            validate_column_formula_row_semantics(text)
        except ValueError as exc:
            return FormulaInspection(valid=False, error_message=str(exc))

        # Collect referenced column indices in order of appearance + classify whole-col/constant
        seen_cols: dict[int, None] = {}
        has_relative_row_ref = False
        uses_whole_col_or_agg = False

        stack: list[CalcNode] = [tree]
        while stack:
            cur = stack.pop()
            if isinstance(cur, CellRefNode):
                if 0 <= cur.col_idx < num_cols:
                    seen_cols[cur.col_idx] = None
                if not cur.abs_row:
                    has_relative_row_ref = True
            elif isinstance(cur, RangeRefNode):
                lo = max(0, min(cur.start_col, cur.end_col))
                hi = min(num_cols - 1, max(cur.start_col, cur.end_col))
                for c_i in range(lo, hi + 1):
                    seen_cols[c_i] = None
                if cur.start_row is None and cur.end_row is None:
                    uses_whole_col_or_agg = True
                elif cur.abs_r1 and cur.abs_r2:
                    uses_whole_col_or_agg = True
                else:
                    has_relative_row_ref = True
            elif isinstance(cur, FuncCallNode):
                if cur.name.upper() in _WHOLE_COL_AGG_FUNCS and formula_has_range_ref(text):
                    # Horizontal SUM(A1:D1) is cheap; whole-col / abs range is flagged above
                    pass
                for arg in reversed(cur.args):
                    stack.append(arg)
            elif isinstance(cur, UnaryOpNode):
                stack.append(cur.operand)
            elif isinstance(cur, BinOpNode):
                stack.append(cur.right)
                stack.append(cur.left)

        is_const_or_global = not has_relative_row_ref
        return FormulaInspection(
            valid=True,
            error_message=None,
            referenced_col_indices=tuple(seen_cols.keys()),
            uses_whole_column_or_agg=uses_whole_col_or_agg,
            is_constant_or_global_agg=is_const_or_global,
        )

    if mode == "polars":
        from csv_editor.engine._expression_ops import build_polars_expr_from_text

        try:
            _expr, ref_ids = build_polars_expr_from_text(text, columns)
        except Exception as exc:  # noqa: BLE001
            return FormulaInspection(valid=False, error_message=str(exc))
        id_to_idx = {c.col_id: i for i, c in enumerate(columns)}
        ref_indices = tuple(id_to_idx[cid] for cid in ref_ids if cid in id_to_idx)
        return FormulaInspection(
            valid=True,
            error_message=None,
            referenced_col_indices=ref_indices,
            uses_whole_column_or_agg=False,
            is_constant_or_global_agg=len(ref_indices) == 0,
        )

    if mode == "python":
        from csv_editor.engine._expression_ops import (
            analyze_python_expr_columns,
            validate_safe_expr_ast,
        )

        try:
            py_tree = validate_safe_expr_ast(text)
        except Exception as exc:  # noqa: BLE001
            return FormulaInspection(valid=False, error_message=str(exc))
        first_cid = columns[0].col_id if columns else None
        needed_cols, _letters, _needs_row, _escapes = analyze_python_expr_columns(
            py_tree, columns, first_cid
        )
        id_to_idx = {c.col_id: i for i, c in enumerate(columns)}
        ref_indices = tuple(id_to_idx[c.col_id] for c in needed_cols if c.col_id in id_to_idx)
        return FormulaInspection(
            valid=True,
            error_message=None,
            referenced_col_indices=ref_indices,
            uses_whole_column_or_agg=False,
            is_constant_or_global_agg=len(ref_indices) == 0,
        )

    return FormulaInspection(valid=False, error_message=f"Unsupported mode: {mode}")


def build_localized_formula_templates(
    lang: str,
    primary_col_idx: int,
    num_cols: int,
    *,
    lookup_col_idx: int | None = None,
) -> list[tuple[str, str, str, str]]:
    """Return localized 1-click formula templates `(id, label, tooltip, formula)`.

    DE uses `;` and German function names (`VERKETTEN`, `WENN`, `ZÄHLENWENN`, `ISOKALENDERWOCHE`);
    EN uses `,` and English function names (`CONCAT`, `IF`, `COUNTIF`, `ISOWEEKNUM`).
    """
    safe_primary = max(0, min(primary_col_idx, max(0, num_cols - 1)))
    if lookup_col_idx is not None and 0 <= lookup_col_idx < num_cols:
        safe_second = lookup_col_idx
    elif num_cols >= 2:
        safe_second = 1 if safe_primary == 0 else 0
    else:
        safe_second = safe_primary

    c1 = excel_col_name(safe_primary)
    c2 = excel_col_name(safe_second)
    is_de = lang.lower().startswith("de")

    if is_de:
        f_concat = f'=VERKETTEN({c1}1; " "; {c2}1)'
        f_date = f"=ISOKALENDERWOCHE({c1}1)"
        f_if = f'=WENN({c1}1>0; "Ja"; "Nein")'
        f_freq = f"=ZÄHLENWENN(${c1}:${c1}; {c1}1)"
        f_lookup = f'=WENN(ZÄHLENWENN(${c2}:${c2}; {c1}1)>0; "Ja"; "Nein")'
    else:
        f_concat = f'=CONCAT({c1}1, " ", {c2}1)'
        f_date = f"=ISOWEEKNUM({c1}1)"
        f_if = f'=IF({c1}1>0, "Yes", "No")'
        f_freq = f"=COUNTIF(${c1}:${c1}, {c1}1)"
        f_lookup = f'=IF(COUNTIF(${c2}:${c2}, {c1}1)>0, "Yes", "No")'

    return [
        (
            "concat",
            t("dialogs.formula_wizard.tpl_concat"),
            t("dialogs.formula_wizard.tpl_concat_tip"),
            f_concat,
        ),
        (
            "date",
            t("dialogs.formula_wizard.tpl_date"),
            t("dialogs.formula_wizard.tpl_date_tip"),
            f_date,
        ),
        (
            "if",
            t("dialogs.formula_wizard.tpl_if"),
            t("dialogs.formula_wizard.tpl_if_tip"),
            f_if,
        ),
        (
            "freq",
            t("dialogs.formula_wizard.tpl_freq"),
            t("dialogs.formula_wizard.tpl_freq_tip"),
            f_freq,
        ),
        (
            "lookup",
            t("dialogs.formula_wizard.tpl_lookup"),
            t("dialogs.formula_wizard.tpl_lookup_tip"),
            f_lookup,
        ),
    ]
