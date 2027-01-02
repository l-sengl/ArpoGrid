"""Dedicated LibreOffice-Calc formula tokenizer, AST parser, and reference shifter.

Designed to eliminate regex/Python-`ast` edge cases:
- Preserves string literals verbatim (including `""` escapes, backslashes, commas,
  semicolons, and cell-like text such as `"A1"` or `"1,2"`).
- Distinguishes German decimal commas (`=RUNDEN(1,5; 2)`, `=A1*1,19`, `=ABS(-1,5)`)
  from English comma argument separators (`=ROUND(A2, 2)`, `=SUM(1,2,3)`).
- Supports unary `+/-`, postfix `%`, power `^`, concat `&`, left-associative Calc
  comparisons (`=`, `<>`, `<`, `<=`, `>`, `>=`), cell/range refs (`A1`, `$A$1`,
  `AA100`, `B2:B100`, `B:B`), Calc error literals (`#DIV/0!`, `#REF!`, ...), and
  omitted arguments (`=WENN(A1>0; 1; )`).
- Provides lossless `shift_calc_formula()` that produces `#REF!` instead of clamping
  when shifting past row 1 or column A.

No PySide6 / Qt imports are permitted in this module.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from csv_editor.engine.types import excel_col_name, parse_excel_col_name
from csv_editor.i18n import t

MAX_FORMULA_PARSE_DEPTH: int = 64
MAX_INT_LITERAL_DIGITS: int = 4_000

# ---------------------------------------------------------------------------
# Standard LibreOffice Calc Error Codes
# ---------------------------------------------------------------------------

ERR_DIV0: str = "#DIV/0!"
ERR_VALUE: str = "#VALUE!"
ERR_REF: str = "#REF!"
ERR_NAME: str = "#NAME?"
ERR_NUM: str = "#NUM!"
ERR_NA: str = "#N/A"
ERR_SYNTAX: str = "#ERR!"
ERR_CIRC: str = "#CIRC!"

CALC_ERROR_CODES: frozenset[str] = frozenset(
    {
        ERR_DIV0,
        ERR_VALUE,
        ERR_REF,
        ERR_NAME,
        ERR_NUM,
        ERR_NA,
        ERR_SYNTAX,
        ERR_CIRC,
        "#FEHLER",
        "#WERT!",
    }
)


def is_calc_error_value(val: object) -> bool:
    """Return True if `val` is a recognized Calc error string."""
    return isinstance(val, str) and val in CALC_ERROR_CODES


def error_detail_for_code(code: str) -> str:
    """Return a localized human-readable error detail for a standard Calc error code."""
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
    if code == ERR_CIRC:
        return t("engine.formulas.err_circular_ref")
    return t("engine.formulas.err_empty_expr")


class CalcError(Exception):
    """Structured Calc evaluation or syntax error carrying code and localized detail."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(detail or code)
        self.code = code
        self.detail = detail or code


# Single-argument functions where `FUNC(-1,5)` without `;` is unambiguously a German decimal.
_UNARY_FUNC_NAMES: frozenset[str] = frozenset(
    {
        "ABS",
        "INT",
        "GANZZAHL",
        "LEN",
        "LÄNGE",
        "LAENGE",
        "TRIM",
        "GLÄTTEN",
        "GLAETTEN",
        "UPPER",
        "GROSS",
        "LOWER",
        "KLEIN",
        "NOT",
        "NICHT",
        "YEAR",
        "JAHR",
        "MONTH",
        "MONAT",
        "DAY",
        "TAG",
        "ISOWEEKNUM",
        "ISOKALENDERWOCHE",
        "ISBLANK",
        "ISTLEER",
        "ISNUMBER",
        "ISTZAHL",
        "ISERROR",
        "ISTFEHLER",
    }
)

_CELL_TOKEN_RE = re.compile(r"^(\$?)([A-Za-z]{1,3})(\$?)(\d+)$")
_COL_ONLY_TOKEN_RE = re.compile(r"^(\$?)([A-Za-z]{1,3})$")
_ERROR_LITERAL_RE = re.compile(
    r"^#(?:DIV/0!|VALUE!|REF!|NAME\?|NUM!|N/A|ERR!|CIRC!|WERT!|FEHLER)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# AST Node Definitions
# ---------------------------------------------------------------------------


class CalcNode:
    """Base class for all parsed Calc formula AST nodes."""

    __slots__ = ()


@dataclass(frozen=True, slots=True)
class NumberNode(CalcNode):
    value: int | float


@dataclass(frozen=True, slots=True)
class StringNode(CalcNode):
    value: str


@dataclass(frozen=True, slots=True)
class BoolNode(CalcNode):
    value: bool


@dataclass(frozen=True, slots=True)
class ErrorNode(CalcNode):
    code: str


@dataclass(frozen=True, slots=True)
class OmittedArgNode(CalcNode):
    """Represents an explicitly omitted function argument, e.g. `IF(A1>0; 1; )`."""


@dataclass(frozen=True, slots=True)
class UnknownNameNode(CalcNode):
    name: str


@dataclass(frozen=True, slots=True)
class CellRefNode(CalcNode):
    col_idx: int
    row_idx: int  # 0-based visual row index (A1 -> 0, A0 -> -1 => #REF!)
    abs_col: bool
    abs_row: bool


@dataclass(frozen=True, slots=True)
class RangeRefNode(CalcNode):
    start_col: int
    end_col: int
    start_row: int | None  # None => whole-column range (e.g. B:B)
    end_row: int | None
    abs_c1: bool = False
    abs_r1: bool = False
    abs_c2: bool = False
    abs_r2: bool = False


@dataclass(frozen=True, slots=True)
class UnaryOpNode(CalcNode):
    op: str  # "+", "-", "%"
    operand: CalcNode


@dataclass(frozen=True, slots=True)
class BinOpNode(CalcNode):
    op: str  # "+", "-", "*", "/", "^", "&", "=", "<>", "<", "<=", ">", ">="
    left: CalcNode
    right: CalcNode


@dataclass(frozen=True, slots=True)
class FuncCallNode(CalcNode):
    name: str
    args: tuple[CalcNode, ...]


# ---------------------------------------------------------------------------
# Lexer / Tokenizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Token:
    kind: str  # NUMBER, STRING, IDENT, CELL, ERROR, OP, LPAREN, RPAREN, SEP, COLON, EOF
    text: str
    start: int
    end: int
    value: object = None


def _scan_has_semicolon_outside_strings(src: str) -> bool:
    """Return True if `;` appears anywhere outside double-quoted string literals."""
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == '"':
            i += 1
            while i < n:
                if src[i] == '"':
                    if i + 1 < n and src[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
        elif ch == ";":
            return True
        else:
            i += 1
    return False


def _is_ident_start(ch: str) -> bool:
    return ch.isalpha() or ch == "_"


def _is_ident_part(ch: str) -> bool:
    return ch.isalnum() or ch in ("_", ".")


@lru_cache(maxsize=1024)
def tokenize_calc_formula(formula: str) -> tuple[Token, ...]:
    """Tokenize a Calc formula body (with or without leading `=`)."""
    src = formula
    pos = 0
    n = len(src)
    while pos < n and src[pos].isspace():
        pos += 1
    if pos < n and src[pos] == "=":
        pos += 1

    has_semicolon = _scan_has_semicolon_outside_strings(src[pos:])
    tokens: list[Token] = []
    # Track paren context: each entry is either None (grouping paren) or uppercase func name
    paren_stack: list[str | None] = []

    def _decimal_comma_allowed() -> bool:
        if has_semicolon:
            return True
        if not paren_stack:
            return True
        top = paren_stack[-1]
        if top is None:
            return True
        return top in _UNARY_FUNC_NAMES

    while pos < n:
        ch = src[pos]
        if ch.isspace():
            pos += 1
            continue

        start = pos

        # 1. String literal `"..."` with `""` escape
        if ch == '"':
            pos += 1
            chars: list[str] = []
            closed = False
            while pos < n:
                c = src[pos]
                if c == '"':
                    if pos + 1 < n and src[pos + 1] == '"':
                        chars.append('"')
                        pos += 2
                        continue
                    pos += 1
                    closed = True
                    break
                chars.append(c)
                pos += 1
            if not closed:
                raise CalcError(ERR_SYNTAX, t("engine.formulas.err_unclosed_string"))
            tokens.append(Token("STRING", src[start:pos], start, pos, "".join(chars)))
            continue

        # 2. Calc error literal (`#DIV/0!`, `#REF!`, `#NAME?`, `#VALUE!`, `#NUM!`, `#N/A`, ...)
        if ch == "#":
            m = _ERROR_LITERAL_RE.match(src[pos:])
            if m is not None:
                raw = m.group(0)
                pos += len(raw)
                code = raw.upper()
                tokens.append(Token("ERROR", raw, start, pos, code))
                continue
            raise CalcError(ERR_SYNTAX, t("engine.formulas.err_unexpected_char", ch=ch))

        # 3. Number literal (integer, dot decimal, or German comma decimal, optional exponent)
        if ch.isdigit() or (ch == "." and pos + 1 < n and src[pos + 1].isdigit()):
            has_dot = False
            has_comma_dec = False
            while pos < n and src[pos].isdigit():
                pos += 1
            if pos < n and src[pos] == ".":
                has_dot = True
                pos += 1
                while pos < n and src[pos].isdigit():
                    pos += 1
            elif (
                pos < n
                and src[pos] == ","
                and pos + 1 < n
                and src[pos + 1].isdigit()
                and _decimal_comma_allowed()
            ):
                has_comma_dec = True
                pos += 1
                while pos < n and src[pos].isdigit():
                    pos += 1
            # Optional scientific exponent (e.g. `1.5e-3`, `1e5`)
            if pos < n and src[pos] in ("e", "E"):
                exp_pos = pos + 1
                if exp_pos < n and src[exp_pos] in ("+", "-"):
                    exp_pos += 1
                if exp_pos < n and src[exp_pos].isdigit():
                    pos = exp_pos
                    while pos < n and src[pos].isdigit():
                        pos += 1
                    has_dot = True  # force float parsing
            raw = src[start:pos]
            norm = raw.replace(",", ".") if has_comma_dec else raw
            try:
                if has_dot or has_comma_dec:
                    num_val: int | float = float(norm)
                    if not math.isfinite(num_val):
                        raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
                else:
                    if len(norm) > MAX_INT_LITERAL_DIGITS:
                        raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num"))
                    num_val = int(norm)
            except (ValueError, OverflowError) as exc:
                raise CalcError(ERR_NUM, t("engine.formulas.err_invalid_num")) from exc
            tokens.append(Token("NUMBER", raw, start, pos, num_val))
            continue

        # 4. Cell reference (`$A$1`, `$AA100`) or column-only part (`$B` before `:`) or identifier
        if ch == "$" or _is_ident_start(ch):
            if ch == "$":
                pos += 1
                while pos < n and src[pos].isascii() and src[pos].isalpha():
                    pos += 1
                if pos < n and src[pos] == "$":
                    pos += 1
                    while pos < n and src[pos].isdigit():
                        pos += 1
                else:
                    while pos < n and src[pos].isdigit():
                        pos += 1
                raw = src[start:pos]
                if _CELL_TOKEN_RE.match(raw):
                    tokens.append(Token("CELL", raw, start, pos))
                    continue
                if _COL_ONLY_TOKEN_RE.match(raw):
                    tokens.append(Token("COL_ABS", raw, start, pos))
                    continue
                raise CalcError(ERR_REF, t("engine.formulas.err_invalid_ref"))

            # Starts with letter or underscore
            while pos < n and _is_ident_part(src[pos]):
                pos += 1
            # Check for `A$1` mixed-absolute cell ref (`$` immediately following ASCII letters)
            if (
                pos < n
                and src[pos] == "$"
                and src[start:pos].isascii()
                and src[start:pos].isalpha()
            ):
                dollar_pos = pos
                pos += 1
                while pos < n and src[pos].isdigit():
                    pos += 1
                raw = src[start:pos]
                if _CELL_TOKEN_RE.match(raw):
                    tokens.append(Token("CELL", raw, start, pos))
                    continue
                # Backtrack if not a valid `A$1` cell ref
                pos = dollar_pos

            raw = src[start:pos]
            # Peek next non-space char: if `(`, it is ALWAYS a function name (e.g. `LOG10(`)
            peek = pos
            while peek < n and src[peek].isspace():
                peek += 1
            is_call = peek < n and src[peek] == "("
            if not is_call and _CELL_TOKEN_RE.match(raw):
                tokens.append(Token("CELL", raw, start, pos))
            else:
                tokens.append(Token("IDENT", raw, start, pos))
            continue

        # 5. Two-char comparison operators
        if pos + 1 < n and src[pos : pos + 2] in ("<>", "<=", ">="):
            op2 = src[pos : pos + 2]
            pos += 2
            tokens.append(Token("OP", op2, start, pos))
            continue

        # 6. Parentheses (update paren_stack for decimal-comma disambiguation)
        if ch == "(":
            prev = tokens[-1] if tokens else None
            func_ctx = prev.text.upper() if (prev is not None and prev.kind == "IDENT") else None
            paren_stack.append(func_ctx)
            pos += 1
            tokens.append(Token("LPAREN", "(", start, pos))
            continue
        if ch == ")":
            if paren_stack:
                paren_stack.pop()
            pos += 1
            tokens.append(Token("RPAREN", ")", start, pos))
            continue

        # 7. Argument separators & range colon
        if ch == ";":
            pos += 1
            tokens.append(Token("SEP", ";", start, pos))
            continue
        if ch == ",":
            pos += 1
            tokens.append(Token("SEP", ",", start, pos))
            continue
        if ch == ":":
            pos += 1
            tokens.append(Token("COLON", ":", start, pos))
            continue

        # 8. Single-char operators
        if ch in "+-*/^&=<>%":
            pos += 1
            tokens.append(Token("OP", ch, start, pos))
            continue

        raise CalcError(ERR_SYNTAX, t("engine.formulas.err_unexpected_char", ch=ch))

    tokens.append(Token("EOF", "", n, n))
    return tuple(tokens)


# ---------------------------------------------------------------------------
# Recursive-Descent Parser
# ---------------------------------------------------------------------------


def _parse_cell_token(raw: str) -> CellRefNode:
    m = _CELL_TOKEN_RE.match(raw)
    if m is None:
        raise CalcError(ERR_REF, t("engine.formulas.err_invalid_ref"))
    abs_c = m.group(1) == "$"
    col_idx = parse_excel_col_name(m.group(2))
    abs_r = m.group(3) == "$"
    row_digits = m.group(4)
    if len(row_digits) > 12:
        raise CalcError(ERR_REF, t("engine.formulas.err_invalid_ref"))
    row_num = int(row_digits)
    # Row 0 (e.g. `A0`) gets row_idx = -1 which evaluates to `#REF!`
    return CellRefNode(col_idx=col_idx, row_idx=row_num - 1, abs_col=abs_c, abs_row=abs_r)


def _parse_col_only_token(raw: str) -> tuple[int, bool] | None:
    m = _COL_ONLY_TOKEN_RE.match(raw)
    if m is None:
        return None
    return parse_excel_col_name(m.group(2)), m.group(1) == "$"


class _CalcParser:
    """Recursive-descent parser matching LibreOffice Calc / OpenFormula precedence."""

    def __init__(self, tokens: Sequence[Token]) -> None:
        self._tokens = tokens
        self._pos = 0
        self._depth = 0

    def _enter_depth(self) -> None:
        self._depth += 1
        if self._depth > MAX_FORMULA_PARSE_DEPTH:
            raise CalcError(ERR_SYNTAX, t("engine.formulas.err_unexpected_token", token="..."))

    def _leave_depth(self) -> None:
        self._depth -= 1

    @property
    def _cur(self) -> Token:
        return self._tokens[self._pos]

    def _peek(self, offset: int = 1) -> Token:
        idx = self._pos + offset
        return self._tokens[idx] if idx < len(self._tokens) else self._tokens[-1]

    def _advance(self) -> Token:
        tok = self._tokens[self._pos]
        if self._pos < len(self._tokens) - 1:
            self._pos += 1
        return tok

    def parse(self) -> CalcNode:
        if self._cur.kind == "EOF":
            return StringNode("")
        node = self._parse_comparison()
        if self._cur.kind != "EOF":
            raise CalcError(
                ERR_SYNTAX,
                t("engine.formulas.err_unexpected_token", token=self._cur.text),
            )
        return node

    def _parse_comparison(self) -> CalcNode:
        node = self._parse_concat()
        while self._cur.kind == "OP" and self._cur.text in ("=", "<>", "<", "<=", ">", ">="):
            op = self._advance().text
            right = self._parse_concat()
            node = BinOpNode(op=op, left=node, right=right)
        return node

    def _parse_concat(self) -> CalcNode:
        node = self._parse_additive()
        while self._cur.kind == "OP" and self._cur.text == "&":
            self._advance()
            right = self._parse_additive()
            node = BinOpNode(op="&", left=node, right=right)
        return node

    def _parse_additive(self) -> CalcNode:
        node = self._parse_multiplicative()
        while self._cur.kind == "OP" and self._cur.text in ("+", "-"):
            op = self._advance().text
            right = self._parse_multiplicative()
            node = BinOpNode(op=op, left=node, right=right)
        return node

    def _parse_multiplicative(self) -> CalcNode:
        node = self._parse_power()
        while self._cur.kind == "OP" and self._cur.text in ("*", "/"):
            op = self._advance().text
            right = self._parse_power()
            node = BinOpNode(op=op, left=node, right=right)
        return node

    def _parse_power(self) -> CalcNode:
        node = self._parse_unary()
        while self._cur.kind == "OP" and self._cur.text == "^":
            self._advance()
            right = self._parse_unary()
            node = BinOpNode(op="^", left=node, right=right)
        return node

    def _parse_unary(self) -> CalcNode:
        if self._cur.kind == "OP" and self._cur.text in ("+", "-"):
            self._enter_depth()
            try:
                op = self._advance().text
                operand = self._parse_unary()
                return UnaryOpNode(op=op, operand=operand)
            finally:
                self._leave_depth()
        return self._parse_postfix()

    def _parse_postfix(self) -> CalcNode:
        node = self._parse_primary()
        while self._cur.kind == "OP" and self._cur.text == "%":
            self._advance()
            node = UnaryOpNode(op="%", operand=node)
        return node

    def _parse_primary(self) -> CalcNode:
        tok = self._cur

        if tok.kind == "NUMBER":
            self._advance()
            assert isinstance(tok.value, (int, float))
            return NumberNode(tok.value)

        if tok.kind == "STRING":
            self._advance()
            assert isinstance(tok.value, str)
            return StringNode(tok.value)

        if tok.kind == "ERROR":
            self._advance()
            assert isinstance(tok.value, str)
            return ErrorNode(tok.value)

        if tok.kind == "LPAREN":
            self._enter_depth()
            try:
                self._advance()
                inner = self._parse_comparison()
                if self._cur.kind != "RPAREN":
                    raise CalcError(ERR_SYNTAX, t("engine.formulas.err_missing_paren"))
                self._advance()
                return inner
            finally:
                self._leave_depth()

        if tok.kind == "CELL":
            self._advance()
            first = _parse_cell_token(tok.text)
            if self._cur.kind == "COLON":
                self._advance()
                if self._cur.kind != "CELL":
                    raise CalcError(ERR_REF, t("engine.formulas.err_invalid_ref"))
                second = _parse_cell_token(self._advance().text)
                return RangeRefNode(
                    start_col=first.col_idx,
                    end_col=second.col_idx,
                    start_row=first.row_idx,
                    end_row=second.row_idx,
                    abs_c1=first.abs_col,
                    abs_r1=first.abs_row,
                    abs_c2=second.abs_col,
                    abs_r2=second.abs_row,
                )
            return first

        if tok.kind == "COL_ABS":
            self._advance()
            parsed_c1 = _parse_col_only_token(tok.text)
            if parsed_c1 is not None and self._cur.kind == "COLON":
                self._advance()
                nxt = self._cur
                if nxt.kind in ("IDENT", "COL_ABS"):
                    parsed_c2 = _parse_col_only_token(nxt.text)
                    if parsed_c2 is not None:
                        self._advance()
                        return RangeRefNode(
                            start_col=parsed_c1[0],
                            end_col=parsed_c2[0],
                            start_row=None,
                            end_row=None,
                            abs_c1=parsed_c1[1],
                            abs_r1=False,
                            abs_c2=parsed_c2[1],
                            abs_r2=False,
                        )
            raise CalcError(ERR_REF, t("engine.formulas.err_invalid_ref"))

        if tok.kind == "IDENT":
            # 1. Function call `NAME(...)`
            if self._peek().kind == "LPAREN":
                self._enter_depth()
                try:
                    fname = self._advance().text
                    self._advance()  # consume `(`
                    args: list[CalcNode] = []
                    if self._cur.kind != "RPAREN":
                        while True:
                            if self._cur.kind in ("SEP", "RPAREN"):
                                args.append(OmittedArgNode())
                            else:
                                args.append(self._parse_comparison())
                            if self._cur.kind == "SEP":
                                self._advance()
                                if self._cur.kind == "RPAREN":
                                    args.append(OmittedArgNode())
                                    break
                                continue
                            break
                    if self._cur.kind != "RPAREN":
                        raise CalcError(ERR_SYNTAX, t("engine.formulas.err_missing_paren"))
                    self._advance()  # consume `)`
                    return FuncCallNode(name=fname, args=tuple(args))
                finally:
                    self._leave_depth()

            # 2. Whole-column range `B:B` or `B:$D`
            if self._peek().kind == "COLON":
                parsed_c1 = _parse_col_only_token(tok.text)
                if parsed_c1 is not None:
                    self._advance()  # col1
                    self._advance()  # `:`
                    nxt = self._cur
                    if nxt.kind in ("IDENT", "COL_ABS"):
                        parsed_c2 = _parse_col_only_token(nxt.text)
                        if parsed_c2 is not None:
                            self._advance()
                            return RangeRefNode(
                                start_col=parsed_c1[0],
                                end_col=parsed_c2[0],
                                start_row=None,
                                end_row=None,
                                abs_c1=parsed_c1[1],
                                abs_r1=False,
                                abs_c2=parsed_c2[1],
                                abs_r2=False,
                            )
                    raise CalcError(ERR_REF, t("engine.formulas.err_invalid_ref"))

            # 3. Boolean literals (`TRUE`/`WAHR`, `FALSE`/`FALSCH`)
            self._advance()
            up = tok.text.upper()
            if up in ("TRUE", "WAHR"):
                return BoolNode(True)
            if up in ("FALSE", "FALSCH"):
                return BoolNode(False)
            return UnknownNameNode(tok.text)

        if tok.kind == "EOF":
            raise CalcError(ERR_SYNTAX, t("engine.formulas.err_empty_expr"))
        raise CalcError(
            ERR_SYNTAX,
            t("engine.formulas.err_unexpected_token", token=tok.text),
        )


@lru_cache(maxsize=1024)
def parse_calc_formula(formula: str) -> CalcNode:
    """Parse a Calc formula string (`=...`) into a typed `CalcNode` AST."""
    tokens = tokenize_calc_formula(formula)
    try:
        return _CalcParser(tokens).parse()
    except RecursionError as exc:
        raise CalcError(ERR_SYNTAX, t("engine.formulas.err_unexpected_token", token="...")) from exc


@dataclass(frozen=True, slots=True)
class FormulaReferences:
    """Extracted cell, bounded-range, and whole-column references of a Calc formula."""

    cells: tuple[tuple[int, int], ...]  # (col_idx, row_idx) 0-based visual coordinates
    ranges: tuple[tuple[int, int, int, int], ...]  # (c1, c2, r1, r2) inclusive normalized
    whole_cols: frozenset[int]  # 0-based column indices referenced via whole-column ranges


@lru_cache(maxsize=16_384)
def extract_calc_references(formula: str) -> FormulaReferences:
    """Extract all valid cell, bounded-range, and whole-column refs from a Calc formula AST.

    Returns an empty `FormulaReferences` if the formula has syntax errors.
    Uses an explicit stack so deeply nested ASTs never hit Python's recursion limit.
    """
    if not formula or not formula.lstrip().startswith("="):
        return FormulaReferences((), (), frozenset())
    try:
        root = parse_calc_formula(formula)
    except CalcError:
        return FormulaReferences((), (), frozenset())

    cells_seen: dict[tuple[int, int], None] = {}
    ranges_seen: dict[tuple[int, int, int, int], None] = {}
    whole_cols: set[int] = set()

    stack: list[CalcNode] = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, CellRefNode):
            if node.col_idx >= 0 and node.row_idx >= 0:
                cells_seen[(node.col_idx, node.row_idx)] = None
        elif isinstance(node, RangeRefNode):
            c1 = min(node.start_col, node.end_col)
            c2 = max(node.start_col, node.end_col)
            if c2 < 0:
                continue
            c1 = max(0, c1)
            if node.start_row is None or node.end_row is None:
                for col_i in range(c1, c2 + 1):
                    whole_cols.add(col_i)
            else:
                r1 = min(node.start_row, node.end_row)
                r2 = max(node.start_row, node.end_row)
                if r2 >= 0:
                    ranges_seen[(c1, c2, max(0, r1), r2)] = None
        elif isinstance(node, UnaryOpNode):
            stack.append(node.operand)
        elif isinstance(node, BinOpNode):
            stack.append(node.right)
            stack.append(node.left)
        elif isinstance(node, FuncCallNode):
            for arg in reversed(node.args):
                stack.append(arg)

    return FormulaReferences(
        cells=tuple(cells_seen),
        ranges=tuple(ranges_seen),
        whole_cols=frozenset(whole_cols),
    )


# ---------------------------------------------------------------------------
# Lossless Reference Shifter (Down / Up / Right / Left)
# ---------------------------------------------------------------------------


def shift_calc_formula(formula: str, row_delta: int, col_delta: int = 0) -> str:
    """Shift relative row and/or column references in a Calc formula losslessly.

    Preserves string literals (including `""` escapes & backslashes), whitespace,
    and German decimal commas byte-for-byte. References shifted before row 1 or
    column A become `#REF!` just like in LibreOffice Calc.
    """
    if not formula.lstrip().startswith("=") or (row_delta == 0 and col_delta == 0):
        return formula

    try:
        tokens = tokenize_calc_formula(formula)
    except CalcError:
        return formula

    replacements: list[tuple[int, int, str]] = []
    i = 0
    # Exclude EOF token
    count = len(tokens) - 1
    while i < count:
        tok = tokens[i]

        # Range `CELL : CELL`
        if (
            tok.kind == "CELL"
            and i + 2 < count
            and tokens[i + 1].kind == "COLON"
            and tokens[i + 2].kind == "CELL"
        ):
            t2 = tokens[i + 2]
            c1 = _parse_cell_token(tok.text)
            c2 = _parse_cell_token(t2.text)
            nc1 = c1.col_idx if c1.abs_col else c1.col_idx + col_delta
            nr1 = (c1.row_idx + 1) if c1.abs_row else (c1.row_idx + 1) + row_delta
            nc2 = c2.col_idx if c2.abs_col else c2.col_idx + col_delta
            nr2 = (c2.row_idx + 1) if c2.abs_row else (c2.row_idx + 1) + row_delta
            if nc1 < 0 or nr1 < 1 or nc2 < 0 or nr2 < 1:
                replacements.append((tok.start, t2.end, ERR_REF))
            else:
                ac1 = "$" if c1.abs_col else ""
                ar1 = "$" if c1.abs_row else ""
                ac2 = "$" if c2.abs_col else ""
                ar2 = "$" if c2.abs_row else ""
                s1 = f"{ac1}{excel_col_name(nc1)}{ar1}{nr1}"
                s2 = f"{ac2}{excel_col_name(nc2)}{ar2}{nr2}"
                replacements.append((tok.start, t2.end, f"{s1}:{s2}"))
            i += 3
            continue

        # Whole-column range `B:B` / `$B:$D`
        if (
            tok.kind in ("IDENT", "COL_ABS")
            and i + 2 < count
            and tokens[i + 1].kind == "COLON"
            and tokens[i + 2].kind in ("IDENT", "COL_ABS")
        ):
            p1 = _parse_col_only_token(tok.text)
            p2 = _parse_col_only_token(tokens[i + 2].text)
            if p1 is not None and p2 is not None:
                if col_delta != 0:
                    nc1 = p1[0] if p1[1] else p1[0] + col_delta
                    nc2 = p2[0] if p2[1] else p2[0] + col_delta
                    if nc1 < 0 or nc2 < 0:
                        replacements.append((tok.start, tokens[i + 2].end, ERR_REF))
                    else:
                        s1 = f"{'$' if p1[1] else ''}{excel_col_name(nc1)}"
                        s2 = f"{'$' if p2[1] else ''}{excel_col_name(nc2)}"
                        replacements.append((tok.start, tokens[i + 2].end, f"{s1}:{s2}"))
                i += 3
                continue

        # Single cell `A1`, `$A1`, `A$1`, `$A$1`, `AA100`
        if tok.kind == "CELL":
            c = _parse_cell_token(tok.text)
            nc = c.col_idx if c.abs_col else c.col_idx + col_delta
            nr = (c.row_idx + 1) if c.abs_row else (c.row_idx + 1) + row_delta
            if nc < 0 or nr < 1:
                replacements.append((tok.start, tok.end, ERR_REF))
            else:
                s = f"{'$' if c.abs_col else ''}{excel_col_name(nc)}{'$' if c.abs_row else ''}{nr}"
                replacements.append((tok.start, tok.end, s))
            i += 1
            continue

        i += 1

    if not replacements:
        return formula

    out_parts: list[str] = []
    cursor = 0
    for start, end, repl in replacements:
        out_parts.append(formula[cursor:start])
        out_parts.append(repl)
        cursor = end
    out_parts.append(formula[cursor:])
    return "".join(out_parts)
