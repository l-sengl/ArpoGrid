"""Background Recipe Recorder, JSON 1-Click Templates, RecipeRunner, and AI-Prompt Export.

Strictly headless (NO PySide6 imports). Executes saved `.csvrecipe.json` templates
out-of-core via an isolated `CsvEngine` instance with bounded RAM.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args

from csv_editor.engine._codecs import canonical_codec_name, is_valid_text_codec
from csv_editor.engine.mojibake import (
    CHARSET_PRESETS,
    MAX_MOJIBAKE_PASSES,
    MojibakeRepairConfig,
)
from csv_editor.engine.types import (
    CancelToken,
    ColumnTargetType,
    ColumnTypeConversionConfig,
    ConcreteLineTerminator,
    CsvExportConfig,
    CsvImportConfig,
    DateConversionConfig,
    DateOrderMode,
    DecimalSeparatorMode,
    ExpressionErrorPolicy,
    ExpressionMode,
    FilterCondition,
    FilterOperator,
    ImportColumnType,
    LineTerminatorOption,
    MemoryMode,
    ProgressCallback,
    SortSpec,
    TextTransformMode,
    UnparsableNumberPolicy,
    noop_progress,
)
from csv_editor.i18n import t

RECIPE_SCHEMA_VERSION: int = 1
MAX_RECIPE_FILE_BYTES: int = 5 * 1024 * 1024  # 5 MiB limit against untrusted JSON OOM

_RECIPE_FILENAME_DISALLOWED_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|.)")
_BIDI_CONTROL_CHARS = frozenset(
    "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\u200e\u200f"
)

RecipeStepKind = Literal[
    "filter",
    "sort",
    "delete_filtered_rows",
    "delete_every_nth_row",
    "deduplicate",
    "insert_column",
    "rename_column",
    "promote_row_to_header",
    "demote_header_to_row",
    "duplicate_column",
    "drop_column",
    "reorder_columns",
    "trim",
    "find_replace",
    "split_text_to_columns",
    "mojibake_repair",
    "convert_date_format",
    "convert_column_type",
    "auto_fill",
    "formula_column",
    "expression_column",
]

VALID_RECIPE_STEP_KINDS: frozenset[str] = frozenset(get_args(RecipeStepKind))
VALID_FILTER_OPERATORS: frozenset[str] = frozenset(get_args(FilterOperator))
VALID_FILTER_COMBINATORS: frozenset[str] = frozenset(("and", "or"))
VALID_LINE_TERMINATORS: frozenset[str] = frozenset(get_args(LineTerminatorOption))
VALID_CONCRETE_LINE_TERMINATORS: frozenset[str] = frozenset(get_args(ConcreteLineTerminator))
VALID_IMPORT_COLUMN_TYPES: frozenset[str] = frozenset(get_args(ImportColumnType))
VALID_TEXT_TRANSFORM_MODES: frozenset[str] = frozenset(get_args(TextTransformMode))
VALID_DATE_ORDER_MODES: frozenset[str] = frozenset(
    (*get_args(DateOrderMode), "auto", "auto_ymd", "auto_mdy")
)
VALID_COLUMN_TARGET_TYPES: frozenset[str] = frozenset(get_args(ColumnTargetType))
VALID_DECIMAL_SEPARATORS: frozenset[str] = frozenset(get_args(DecimalSeparatorMode))
VALID_UNPARSABLE_POLICIES: frozenset[str] = frozenset(get_args(UnparsableNumberPolicy))
VALID_EXPRESSION_MODES: frozenset[str] = frozenset((*get_args(ExpressionMode), "formula"))
VALID_EXPRESSION_ERROR_POLICIES: frozenset[str] = frozenset(get_args(ExpressionErrorPolicy))
VALID_SPLIT_QUOTE_CHARS: frozenset[str] = frozenset(("", '"', "'"))


def _strict_bool(value: Any, field_name: str) -> bool:
    """Validate that `value` is strictly a Python `bool` (rejects 'false' or ints)."""
    if not isinstance(value, bool):
        raise ValueError(
            t(
                "engine.recipe.err_invalid_bool",
                field=field_name,
                actual_type=type(value).__name__,
            )
        )
    return value


def _strict_int(value: Any, field_name: str) -> int:
    """Validate that `value` is strictly an `int` and NOT a `bool` or `float`."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(
            t(
                "engine.recipe.err_invalid_int",
                field=field_name,
                actual_type=type(value).__name__,
            )
        )
    return value


def _strict_str(value: Any, field_name: str, *, allow_empty: bool = True) -> str:
    if not isinstance(value, str):
        raise ValueError(
            t(
                "engine.recipe.err_invalid_field",
                field=field_name,
                reason=f"expected str, got {type(value).__name__}",
            )
        )
    if not allow_empty and not value:
        raise ValueError(
            t(
                "engine.recipe.err_invalid_field",
                field=field_name,
                reason="must not be empty",
            )
        )
    return value


def _strict_opt_str(value: Any, field_name: str, *, allow_empty: bool = True) -> str | None:
    if value is None:
        return None
    return _strict_str(value, field_name, allow_empty=allow_empty)


def _strict_delimiter(value: Any, field_name: str) -> str:
    s = _strict_str(value, field_name, allow_empty=False)
    if len(s) != 1 or s in ("\r", "\n"):
        raise ValueError(
            t(
                "engine.recipe.err_invalid_field",
                field=field_name,
                reason="delimiter must be a single character and not CR/LF",
            )
        )
    return s


def _strict_quote_char(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    s = _strict_str(value, field_name, allow_empty=True)
    if len(s) > 1 or s in ("\r", "\n"):
        raise ValueError(
            t(
                "engine.recipe.err_invalid_field",
                field=field_name,
                reason="quote_char must be None or at most 1 character and not CR/LF",
            )
        )
    return s


def _strict_str_list(value: Any, field_name: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(
            t(
                "engine.recipe.err_invalid_field",
                field=field_name,
                reason=f"expected list, got {type(value).__name__}",
            )
        )
    out: list[str] = []
    for idx, item in enumerate(value):
        out.append(_strict_str(item, f"{field_name}[{idx}]", allow_empty=False))
    return out


def _strict_choice(value: Any, allowed: frozenset[str], field_name: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(
            t(
                "engine.recipe.err_invalid_field",
                field=field_name,
                reason=f"unsupported value {value!r}",
            )
        )
    return value


def _default_engine_version() -> str:
    import csv_editor

    return str(csv_editor.__version__)


def _default_polars_version() -> str:
    import polars as pl

    return str(pl.__version__)


def sanitize_recipe_filename(name: str, fallback: str = "recipe") -> str:
    """Restrict a recipe name to a safe single-segment filename stem (`[A-Za-z0-9._-]`)."""
    cleaned = _RECIPE_FILENAME_DISALLOWED_RE.sub("_", str(name).strip().replace(" ", "_"))
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    if not cleaned or cleaned in (".", ".."):
        return fallback
    return cleaned[:100]


def _escape_preview_text(text: str) -> str:
    """Visibly escape ANSI terminal escapes, CR, NUL, and BiDi overrides in code previews."""
    if not text:
        return ""
    s = _ANSI_ESCAPE_RE.sub(lambda m: m.group(0).encode("unicode_escape").decode("ascii"), text)
    out: list[str] = []
    for ch in s:
        code = ord(ch)
        if ch in ("\n", "\t"):
            out.append(ch)
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\x1b":
            out.append("\\x1b")
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\x{code:02x}")
        elif ch in _BIDI_CONTROL_CHARS:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    return "".join(out)


class RecipeCodeNotAllowedError(PermissionError):
    """Raised when a recipe contains executable Python/Polars code without opt-in approval."""


@dataclass(frozen=True, slots=True)
class RecipeStep:
    """Single JSON-serializable, human-readable transformation step."""

    kind: RecipeStepKind
    params: dict[str, Any]
    label: str
    enabled: bool = True

    def is_code_step(self) -> bool:
        """Return True if this step executes Python or Polars expression code."""
        if self.kind not in ("formula_column", "expression_column"):
            return False
        raw_mode = str(self.params.get("mode", "calc")).strip().lower()
        return raw_mode not in ("calc", "formula")

    def code_mode(self) -> str | None:
        """Return the normalized code mode (`'python'`, `'polars'`, ...) or `None`."""
        if not self.is_code_step():
            return None
        return str(self.params.get("mode", "python")).strip().lower() or "python"

    def code_expression(self) -> str | None:
        """Return the raw expression text for code steps, or `None` for non-code steps."""
        if not self.is_code_step():
            return None
        return str(self.params.get("expr_text", ""))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "params": self.params,
            "label": self.label,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecipeStep:
        if not isinstance(data, Mapping):
            raise ValueError("Recipe step must be a JSON object.")
        raw_kind = data.get("kind")
        if not isinstance(raw_kind, str) or raw_kind not in VALID_RECIPE_STEP_KINDS:
            raise ValueError(f"Unsupported recipe step kind: {raw_kind!r}")
        raw_params = data.get("params", {})
        if not isinstance(raw_params, Mapping):
            raise ValueError(f"Recipe step params for {raw_kind!r} must be a JSON object.")
        raw_label = data.get("label", raw_kind)
        label = _strict_str(raw_label, "step.label")
        enabled = _strict_bool(data.get("enabled", True), "step.enabled")
        return cls(
            kind=raw_kind,  # type: ignore[arg-type]
            params=dict(raw_params),
            label=label,
            enabled=enabled,
        )


@dataclass(frozen=True, slots=True)
class Recipe:
    """Complete reproducible CSV pipeline (import -> steps -> export)."""

    version: int = RECIPE_SCHEMA_VERSION
    name: str = field(default_factory=lambda: t("engine.recipe.untitled"))
    created_at: str = field(
        default_factory=lambda: datetime.datetime.now().isoformat(timespec="seconds")
    )
    import_config: dict[str, Any] = field(default_factory=dict)
    steps: tuple[RecipeStep, ...] = ()
    export_config: dict[str, Any] = field(default_factory=dict)
    engine_version: str | None = field(default_factory=_default_engine_version)
    polars_version: str | None = field(default_factory=_default_polars_version)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "version": self.version,
            "name": self.name,
            "created_at": self.created_at,
            "import_config": dict(self.import_config),
            "steps": [s.to_dict() for s in self.steps],
            "export_config": dict(self.export_config),
        }
        if self.engine_version is not None:
            payload["engine_version"] = self.engine_version
        if self.polars_version is not None:
            payload["polars_version"] = self.polars_version
        return payload

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Recipe:
        if not isinstance(data, Mapping):
            raise ValueError("Recipe must be a JSON object.")
        ver = _strict_int(data.get("version", RECIPE_SCHEMA_VERSION), "version")
        if ver != RECIPE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported recipe schema version: {ver}")
        raw_steps = data.get("steps", [])
        if not isinstance(raw_steps, list):
            raise ValueError(
                t(
                    "engine.recipe.err_invalid_field",
                    field="steps",
                    reason=f"expected list, got {type(raw_steps).__name__}",
                )
            )
        raw_imp = data.get("import_config", {})
        if not isinstance(raw_imp, Mapping):
            raise ValueError(
                t(
                    "engine.recipe.err_invalid_field",
                    field="import_config",
                    reason=f"expected object, got {type(raw_imp).__name__}",
                )
            )
        raw_exp = data.get("export_config", {})
        if not isinstance(raw_exp, Mapping):
            raise ValueError(
                t(
                    "engine.recipe.err_invalid_field",
                    field="export_config",
                    reason=f"expected object, got {type(raw_exp).__name__}",
                )
            )
        name = _strict_str(data.get("name", t("engine.recipe.untitled")), "name")
        created_at = _strict_str(
            data.get(
                "created_at",
                datetime.datetime.now().isoformat(timespec="seconds"),
            ),
            "created_at",
        )
        engine_version = _strict_opt_str(data.get("engine_version"), "engine_version")
        polars_version = _strict_opt_str(data.get("polars_version"), "polars_version")
        return cls(
            version=ver,
            name=name,
            created_at=created_at,
            import_config=dict(raw_imp),
            steps=tuple(RecipeStep.from_dict(s) for s in raw_steps),
            export_config=dict(raw_exp),
            engine_version=engine_version,
            polars_version=polars_version,
        )

    def validate(self) -> None:
        """Strictly validate schema version, configs, and all steps upfront (< 1 ms)."""
        ver = _strict_int(self.version, "version")
        if ver != RECIPE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported recipe schema version: {ver}")
        _strict_str(self.name, "name")
        _strict_str(self.created_at, "created_at")
        _strict_opt_str(self.engine_version, "engine_version")
        _strict_opt_str(self.polars_version, "polars_version")

        if not isinstance(self.import_config, Mapping):
            raise ValueError(
                t(
                    "engine.recipe.err_invalid_field",
                    field="import_config",
                    reason=f"expected object, got {type(self.import_config).__name__}",
                )
            )
        _validate_import_config(self.import_config)

        if not isinstance(self.export_config, Mapping):
            raise ValueError(
                t(
                    "engine.recipe.err_invalid_field",
                    field="export_config",
                    reason=f"expected object, got {type(self.export_config).__name__}",
                )
            )
        default_exp_delim = self.import_config.get("delimiter", ";")
        _validate_export_config(
            self.export_config,
            default_delimiter=default_exp_delim if isinstance(default_exp_delim, str) else ";",
        )

        for idx, step in enumerate(self.steps):
            if not isinstance(step, RecipeStep):
                raise ValueError(
                    t(
                        "engine.recipe.err_invalid_field",
                        field=f"steps[{idx}]",
                        reason=f"expected RecipeStep, got {type(step).__name__}",
                    )
                )
            _validate_recipe_step(step, idx)

    @classmethod
    def from_json(cls, text: str) -> Recipe:
        return cls.from_dict(json.loads(text))

    def save(self, path: Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_json()
        fd, tmp_name = tempfile.mkstemp(
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".part",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            os.replace(tmp_path, target)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: Path) -> Recipe:
        src = Path(path)
        st = src.stat()
        if st.st_size > MAX_RECIPE_FILE_BYTES:
            raise ValueError(
                f"Recipe file exceeds maximum allowed size ({MAX_RECIPE_FILE_BYTES} bytes)."
            )
        with open(src, "rb") as fh:
            raw = fh.read(MAX_RECIPE_FILE_BYTES + 1)
        if len(raw) > MAX_RECIPE_FILE_BYTES:
            raise ValueError(
                f"Recipe file exceeds maximum allowed size ({MAX_RECIPE_FILE_BYTES} bytes)."
            )
        return cls.from_json(raw.decode("utf-8"))

    def code_steps(self, include_disabled: bool = False) -> tuple[RecipeStep, ...]:
        """Return all recipe steps containing executable Python/Polars expressions."""
        return tuple(
            step
            for step in self.steps
            if (include_disabled or step.enabled) and step.is_code_step()
        )

    def contains_code_steps(self, include_disabled: bool = False) -> bool:
        """Return True if the recipe has any active (or any) Python/Polars code step."""
        return bool(self.code_steps(include_disabled=include_disabled))

    def format_code_steps_preview(self, include_disabled: bool = False) -> str:
        """Format all detected code steps with step number, mode, target, and exact code."""
        lines: list[str] = []
        for idx, step in enumerate(self.steps, start=1):
            if not (include_disabled or step.enabled) or not step.is_code_step():
                continue
            mode = _escape_preview_text((step.code_mode() or "python").upper())
            target = _escape_preview_text(
                str(
                    step.params.get("overwrite_col")
                    or step.params.get("target_col_name")
                    or ""
                )
            )
            expr_text = _escape_preview_text(step.code_expression() or "")
            header = f"[{idx}] {mode}"
            if target:
                header = f"{header} -> {target}"
            elif step.label:
                header = f"{header} ({_escape_preview_text(step.label)})"
            lines.append(f"{header}:\n    {expr_text}")
        return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Upfront Recipe Validation Helpers (< 1 ms, before CSV import)
# ---------------------------------------------------------------------------


def _validate_import_config(imp: Mapping[str, Any]) -> None:
    if "encoding" in imp:
        _strict_str(imp["encoding"], "import_config.encoding", allow_empty=False)
    eff_delim = (
        _strict_delimiter(imp["delimiter"], "import_config.delimiter")
        if "delimiter" in imp
        else ";"
    )
    eff_quote = (
        _strict_quote_char(imp["quote_char"], "import_config.quote_char")
        if "quote_char" in imp
        else '"'
    )
    if eff_quote and eff_quote == eff_delim:
        raise ValueError(
            t(
                "engine.recipe.err_invalid_field",
                field="import_config.quote_char",
                reason="quote_char must differ from delimiter",
            )
        )
    if "line_terminator" in imp:
        _strict_choice(
            imp["line_terminator"], VALID_LINE_TERMINATORS, "import_config.line_terminator"
        )
    if "has_header" in imp:
        _strict_bool(imp["has_header"], "import_config.has_header")
    if "skip_rows" in imp:
        skip = _strict_int(imp["skip_rows"], "import_config.skip_rows")
        if skip < 0:
            raise ValueError(
                t(
                    "engine.recipe.err_invalid_field",
                    field="import_config.skip_rows",
                    reason="must be >= 0",
                )
            )
    if "all_as_text" in imp:
        _strict_bool(imp["all_as_text"], "import_config.all_as_text")
    if "column_types" in imp and imp["column_types"] is not None:
        raw_ct = imp["column_types"]
        if not isinstance(raw_ct, Mapping):
            raise ValueError(
                t(
                    "engine.recipe.err_invalid_field",
                    field="import_config.column_types",
                    reason=f"expected object, got {type(raw_ct).__name__}",
                )
            )
        for k, v in raw_ct.items():
            if isinstance(k, bool):
                raise ValueError(
                    t(
                        "engine.recipe.err_invalid_int",
                        field="import_config.column_types key",
                        actual_type=type(k).__name__,
                    )
                )
            if isinstance(k, int):
                col_idx = k
            elif isinstance(k, str) and k.isascii() and k.isdigit():
                col_idx = int(k)
            else:
                raise ValueError(
                    t(
                        "engine.recipe.err_invalid_field",
                        field=f"import_config.column_types[{k!r}]",
                        reason="expected non-negative integer column index",
                    )
                )
            if col_idx < 0:
                raise ValueError(
                    t(
                        "engine.recipe.err_invalid_field",
                        field=f"import_config.column_types[{k!r}]",
                        reason="column index must be >= 0",
                    )
                )
            _strict_choice(v, VALID_IMPORT_COLUMN_TYPES, f"import_config.column_types[{k!r}]")
    if "import_date_target_format" in imp:
        _strict_str(imp["import_date_target_format"], "import_config.import_date_target_format")
    if "trim_whitespace" in imp:
        _strict_bool(imp["trim_whitespace"], "import_config.trim_whitespace")
    if "source_format" in imp:
        _strict_str(imp["source_format"], "import_config.source_format", allow_empty=False)
    if "sheet_name" in imp:
        _strict_opt_str(imp["sheet_name"], "import_config.sheet_name")
    if "json_array_path" in imp:
        _strict_opt_str(imp["json_array_path"], "import_config.json_array_path")
    if "json_flatten" in imp:
        _strict_bool(imp["json_flatten"], "import_config.json_flatten")
    if "json_flatten_depth" in imp:
        depth = _strict_int(imp["json_flatten_depth"], "import_config.json_flatten_depth")
        if depth < 0:
            raise ValueError(
                t(
                    "engine.recipe.err_invalid_field",
                    field="import_config.json_flatten_depth",
                    reason="must be >= 0",
                )
            )
    if "xml_record_path" in imp:
        _strict_opt_str(imp["xml_record_path"], "import_config.xml_record_path")
    if "xml_include_attributes" in imp:
        _strict_bool(imp["xml_include_attributes"], "import_config.xml_include_attributes")
    if "xml_strip_namespaces" in imp:
        _strict_bool(imp["xml_strip_namespaces"], "import_config.xml_strip_namespaces")


def _validate_export_config(
    exp: Mapping[str, Any], *, default_delimiter: str = ";"
) -> None:
    if "encoding" in exp:
        _strict_str(exp["encoding"], "export_config.encoding", allow_empty=False)
    eff_delim = (
        _strict_delimiter(exp["delimiter"], "export_config.delimiter")
        if "delimiter" in exp
        else default_delimiter
    )
    eff_quote = (
        _strict_quote_char(exp["quote_char"], "export_config.quote_char")
        if "quote_char" in exp
        else '"'
    )
    if eff_quote and eff_quote == eff_delim:
        raise ValueError(
            t(
                "engine.recipe.err_invalid_field",
                field="export_config.quote_char",
                reason="quote_char must differ from delimiter",
            )
        )
    if "line_terminator" in exp:
        _strict_choice(
            exp["line_terminator"],
            VALID_CONCRETE_LINE_TERMINATORS,
            "export_config.line_terminator",
        )
    if "include_header" in exp:
        _strict_bool(exp["include_header"], "export_config.include_header")
    if "strict_encoding" in exp:
        _strict_bool(exp["strict_encoding"], "export_config.strict_encoding")
    if "sanitize_formulas" in exp:
        _strict_bool(exp["sanitize_formulas"], "export_config.sanitize_formulas")
    if "only_visible" in exp:
        _strict_bool(exp["only_visible"], "export_config.only_visible")


def _validate_recipe_step(step: RecipeStep, idx: int) -> None:
    prefix = f"steps[{idx}]"
    _strict_choice(step.kind, VALID_RECIPE_STEP_KINDS, f"{prefix}.kind")
    _strict_bool(step.enabled, f"{prefix}.enabled")
    _strict_str(step.label, f"{prefix}.label")
    if not isinstance(step.params, Mapping):
        raise ValueError(
            t(
                "engine.recipe.err_invalid_field",
                field=f"{prefix}.params",
                reason=f"expected object, got {type(step.params).__name__}",
            )
        )
    p = step.params
    kind = step.kind

    if kind == "filter":
        raw_filters = p.get("filters", [])
        if not isinstance(raw_filters, list):
            raise ValueError(
                t(
                    "engine.recipe.err_invalid_field",
                    field=f"{prefix}.params.filters",
                    reason=f"expected list, got {type(raw_filters).__name__}",
                )
            )
        for j, flt in enumerate(raw_filters):
            fp = f"{prefix}.params.filters[{j}]"
            if not isinstance(flt, Mapping):
                raise ValueError(
                    t(
                        "engine.recipe.err_invalid_field",
                        field=fp,
                        reason=f"expected object, got {type(flt).__name__}",
                    )
                )
            if "col" not in flt:
                raise ValueError(t("engine.recipe.err_missing_field", field=f"{fp}.col"))
            _strict_str(flt["col"], f"{fp}.col", allow_empty=False)
            if "op" not in flt:
                raise ValueError(t("engine.recipe.err_missing_field", field=f"{fp}.op"))
            raw_op = flt["op"]
            if not isinstance(raw_op, str) or raw_op not in VALID_FILTER_OPERATORS:
                raise ValueError(f"Unsupported filter operator: {raw_op!r}")
            if "case_sensitive" in flt:
                _strict_bool(flt["case_sensitive"], f"{fp}.case_sensitive")
            if "stage" in flt:
                st_val = _strict_int(flt["stage"], f"{fp}.stage")
                if st_val < 0:
                    raise ValueError(
                        t(
                            "engine.recipe.err_invalid_field",
                            field=f"{fp}.stage",
                            reason="must be >= 0",
                        )
                    )
            if "combinator" in flt:
                _strict_choice(
                    flt["combinator"], VALID_FILTER_COMBINATORS, f"{fp}.combinator"
                )
            if raw_op in ("in_set", "not_in_set") and "value" in flt and flt["value"] is not None:
                if not isinstance(flt["value"], (list, set, tuple, frozenset)):
                    raise ValueError(
                        t(
                            "engine.recipe.err_invalid_field",
                            field=f"{fp}.value",
                            reason="expected list/set for set filter operator",
                        )
                    )
                for item_idx, item in enumerate(flt["value"]):
                    try:
                        hash(item)
                    except TypeError as exc:
                        raise ValueError(
                            t(
                                "engine.recipe.err_invalid_field",
                                field=f"{fp}.value[{item_idx}]",
                                reason="set filter values must be hashable",
                            )
                        ) from exc

    elif kind == "sort":
        raw_sorts = p.get("sorts", [])
        if not isinstance(raw_sorts, list):
            raise ValueError(
                t(
                    "engine.recipe.err_invalid_field",
                    field=f"{prefix}.params.sorts",
                    reason=f"expected list, got {type(raw_sorts).__name__}",
                )
            )
        for j, srt in enumerate(raw_sorts):
            sp = f"{prefix}.params.sorts[{j}]"
            if not isinstance(srt, Mapping):
                raise ValueError(
                    t(
                        "engine.recipe.err_invalid_field",
                        field=sp,
                        reason=f"expected object, got {type(srt).__name__}",
                    )
                )
            if "col" not in srt:
                raise ValueError(t("engine.recipe.err_missing_field", field=f"{sp}.col"))
            _strict_str(srt["col"], f"{sp}.col", allow_empty=False)
            if "descending" in srt:
                _strict_bool(srt["descending"], f"{sp}.descending")
            if "nulls_last" in srt:
                _strict_bool(srt["nulls_last"], f"{sp}.nulls_last")

    elif kind == "delete_filtered_rows":
        if "keep_instead_of_delete" in p:
            _strict_bool(p["keep_instead_of_delete"], f"{prefix}.params.keep_instead_of_delete")

    elif kind == "delete_every_nth_row":
        n_val = _strict_int(p.get("n", 2), f"{prefix}.params.n")
        if n_val < 2:
            raise ValueError(
                t(
                    "engine.recipe.err_invalid_field",
                    field=f"{prefix}.params.n",
                    reason="must be >= 2",
                )
            )
        off_val = _strict_int(p.get("offset", 0), f"{prefix}.params.offset")
        if off_val < 0:
            raise ValueError(
                t(
                    "engine.recipe.err_invalid_field",
                    field=f"{prefix}.params.offset",
                    reason="must be >= 0",
                )
            )
        if "on_visible_only" in p:
            _strict_bool(p["on_visible_only"], f"{prefix}.params.on_visible_only")

    elif kind == "deduplicate":
        if "cols" in p:
            _strict_str_list(p["cols"], f"{prefix}.params.cols")
        if "keep" in p:
            _strict_choice(p["keep"], frozenset(("first", "last")), f"{prefix}.params.keep")

    elif kind == "insert_column":
        if "name" not in p:
            raise ValueError(t("engine.recipe.err_missing_field", field=f"{prefix}.params.name"))
        _strict_str(p["name"], f"{prefix}.params.name")
        if "at_idx" in p:
            at_idx = _strict_int(p["at_idx"], f"{prefix}.params.at_idx")
            if at_idx < 0:
                raise ValueError(
                    t(
                        "engine.recipe.err_invalid_field",
                        field=f"{prefix}.params.at_idx",
                        reason="must be >= 0",
                    )
                )

    elif kind == "rename_column":
        if "old_name" not in p:
            raise ValueError(
                t("engine.recipe.err_missing_field", field=f"{prefix}.params.old_name")
            )
        if "new_name" not in p:
            raise ValueError(
                t("engine.recipe.err_missing_field", field=f"{prefix}.params.new_name")
            )
        _strict_str(p["old_name"], f"{prefix}.params.old_name")
        _strict_str(p["new_name"], f"{prefix}.params.new_name")

    elif kind == "promote_row_to_header":
        if "row_index" in p:
            row_idx = _strict_int(p["row_index"], f"{prefix}.params.row_index")
            if row_idx < 0:
                raise ValueError(
                    t(
                        "engine.recipe.err_invalid_field",
                        field=f"{prefix}.params.row_index",
                        reason="must be >= 0",
                    )
                )
        if "delete_above" in p:
            _strict_bool(p["delete_above"], f"{prefix}.params.delete_above")

    elif kind == "demote_header_to_row":
        pass

    elif kind == "duplicate_column":
        if "col" not in p:
            raise ValueError(t("engine.recipe.err_missing_field", field=f"{prefix}.params.col"))
        _strict_str(p["col"], f"{prefix}.params.col", allow_empty=False)
        if "target_idx" in p and p["target_idx"] is not None:
            t_idx = _strict_int(p["target_idx"], f"{prefix}.params.target_idx")
            if t_idx < 0:
                raise ValueError(
                    t(
                        "engine.recipe.err_invalid_field",
                        field=f"{prefix}.params.target_idx",
                        reason="must be >= 0",
                    )
                )
        if "new_name" in p:
            _strict_opt_str(p["new_name"], f"{prefix}.params.new_name")

    elif kind in ("drop_column", "reorder_columns"):
        if "cols" in p:
            _strict_str_list(p["cols"], f"{prefix}.params.cols")

    elif kind == "trim":
        if "cols" in p:
            _strict_str_list(p["cols"], f"{prefix}.params.cols")
        if "mode" in p:
            _strict_choice(p["mode"], VALID_TEXT_TRANSFORM_MODES, f"{prefix}.params.mode")

    elif kind == "find_replace":
        if "query" not in p:
            raise ValueError(t("engine.recipe.err_missing_field", field=f"{prefix}.params.query"))
        if "replacement" not in p:
            raise ValueError(
                t("engine.recipe.err_missing_field", field=f"{prefix}.params.replacement")
            )
        _strict_str(p["query"], f"{prefix}.params.query")
        _strict_str(p["replacement"], f"{prefix}.params.replacement")
        if "cols" in p and p["cols"] is not None:
            _strict_str_list(p["cols"], f"{prefix}.params.cols")
        if "case_sensitive" in p:
            _strict_bool(p["case_sensitive"], f"{prefix}.params.case_sensitive")
        if "regex" in p:
            _strict_bool(p["regex"], f"{prefix}.params.regex")

    elif kind == "split_text_to_columns":
        if "col" not in p:
            raise ValueError(t("engine.recipe.err_missing_field", field=f"{prefix}.params.col"))
        if "delimiter" not in p:
            raise ValueError(
                t("engine.recipe.err_missing_field", field=f"{prefix}.params.delimiter")
            )
        _strict_str(p["col"], f"{prefix}.params.col", allow_empty=False)
        _strict_str(p["delimiter"], f"{prefix}.params.delimiter", allow_empty=False)
        if "max_splits" in p:
            ms = _strict_int(p["max_splits"], f"{prefix}.params.max_splits")
            if ms < 0:
                raise ValueError(
                    t(
                        "engine.recipe.err_invalid_field",
                        field=f"{prefix}.params.max_splits",
                        reason="must be >= 0",
                    )
                )
        if "trim_whitespace" in p:
            _strict_bool(p["trim_whitespace"], f"{prefix}.params.trim_whitespace")
        if "quote_char" in p and p["quote_char"] is not None:
            _strict_choice(
                p["quote_char"], VALID_SPLIT_QUOTE_CHARS, f"{prefix}.params.quote_char"
            )

    elif kind == "mojibake_repair":
        if "cols" in p and p["cols"] is not None:
            _strict_str_list(p["cols"], f"{prefix}.params.cols")
        eff_encode_as = "cp1252"
        if "encode_as" in p:
            eff_encode_as = _strict_str(
                p["encode_as"], f"{prefix}.params.encode_as", allow_empty=False
            )
            if not is_valid_text_codec(eff_encode_as):
                raise ValueError(
                    t(
                        "engine.recipe.err_invalid_field",
                        field=f"{prefix}.params.encode_as",
                        reason=f"unsupported text codec {eff_encode_as!r}",
                    )
                )
        eff_decode_as = "utf-8"
        if "decode_as" in p:
            eff_decode_as = _strict_str(
                p["decode_as"], f"{prefix}.params.decode_as", allow_empty=False
            )
            if not is_valid_text_codec(eff_decode_as):
                raise ValueError(
                    t(
                        "engine.recipe.err_invalid_field",
                        field=f"{prefix}.params.decode_as",
                        reason=f"unsupported text codec {eff_decode_as!r}",
                    )
                )
        if canonical_codec_name(eff_encode_as) == canonical_codec_name(eff_decode_as):
            raise ValueError(
                t(
                    "engine.recipe.err_invalid_field",
                    field=f"{prefix}.params.decode_as",
                    reason="encode_as and decode_as must be different encodings",
                )
            )
        if "passes" in p:
            passes = _strict_int(p["passes"], f"{prefix}.params.passes")
            if passes < 1 or passes > MAX_MOJIBAKE_PASSES:
                raise ValueError(
                    t(
                        "engine.recipe.err_invalid_field",
                        field=f"{prefix}.params.passes",
                        reason=f"must be between 1 and {MAX_MOJIBAKE_PASSES}",
                    )
                )
        if "only_suspicious" in p:
            _strict_bool(p["only_suspicious"], f"{prefix}.params.only_suspicious")
        if "target_chars" in p:
            _strict_str(p["target_chars"], f"{prefix}.params.target_chars")
        if "in_place" in p:
            _strict_bool(p["in_place"], f"{prefix}.params.in_place")
        if "new_col_suffix" in p:
            suffix_val = _strict_opt_str(
                p["new_col_suffix"], f"{prefix}.params.new_col_suffix", allow_empty=False
            )
            if suffix_val is not None and not suffix_val.strip():
                raise ValueError(
                    t(
                        "engine.recipe.err_invalid_field",
                        field=f"{prefix}.params.new_col_suffix",
                        reason="must not be blank",
                    )
                )

    elif kind == "convert_date_format":
        if "cols" in p and p["cols"] is not None:
            _strict_str_list(p["cols"], f"{prefix}.params.cols")
        if "source_mode" in p:
            _strict_choice(p["source_mode"], VALID_DATE_ORDER_MODES, f"{prefix}.params.source_mode")
        if "custom_source_format" in p:
            _strict_str(p["custom_source_format"], f"{prefix}.params.custom_source_format")
        if "target_format" in p:
            _strict_str(p["target_format"], f"{prefix}.params.target_format", allow_empty=False)
        if "locale" in p:
            _strict_choice(p["locale"], frozenset(("de", "en")), f"{prefix}.params.locale")
        if "keep_unparsed" in p:
            _strict_bool(p["keep_unparsed"], f"{prefix}.params.keep_unparsed")
        if "in_place" in p:
            _strict_bool(p["in_place"], f"{prefix}.params.in_place")
        if "new_col_name" in p:
            _strict_opt_str(p["new_col_name"], f"{prefix}.params.new_col_name")

    elif kind == "convert_column_type":
        if "cols" in p and p["cols"] is not None:
            _strict_str_list(p["cols"], f"{prefix}.params.cols")
        if "target_type" in p:
            _strict_choice(
                p["target_type"], VALID_COLUMN_TARGET_TYPES, f"{prefix}.params.target_type"
            )
        if "decimal_separator" in p:
            _strict_choice(
                p["decimal_separator"],
                VALID_DECIMAL_SEPARATORS,
                f"{prefix}.params.decimal_separator",
            )
        if "on_unparsable" in p:
            _strict_choice(
                p["on_unparsable"], VALID_UNPARSABLE_POLICIES, f"{prefix}.params.on_unparsable"
            )
        if "in_place" in p:
            _strict_bool(p["in_place"], f"{prefix}.params.in_place")
        if "new_col_name" in p:
            _strict_opt_str(p["new_col_name"], f"{prefix}.params.new_col_name")

    elif kind == "auto_fill":
        if "cols" in p and p["cols"] is not None:
            _strict_str_list(p["cols"], f"{prefix}.params.cols")
        for key in ("source_start", "source_stop", "target_start"):
            if key in p:
                idx_val = _strict_int(p[key], f"{prefix}.params.{key}")
                if idx_val < 0:
                    raise ValueError(
                        t(
                            "engine.recipe.err_invalid_field",
                            field=f"{prefix}.params.{key}",
                            reason="must be >= 0",
                        )
                    )
        for key in ("source_step", "target_step"):
            if key in p:
                sv = _strict_int(p[key], f"{prefix}.params.{key}")
                if sv == 0:
                    raise ValueError(
                        t(
                            "engine.recipe.err_invalid_field",
                            field=f"{prefix}.params.{key}",
                            reason="step must not be 0",
                        )
                    )
        if "target_stop" in p and p["target_stop"] is not None:
            t_stop_val = _strict_int(p["target_stop"], f"{prefix}.params.target_stop")
            if t_stop_val < 0:
                raise ValueError(
                    t(
                        "engine.recipe.err_invalid_field",
                        field=f"{prefix}.params.target_stop",
                        reason="must be >= 0",
                    )
                )
        if "fill_to_end" in p:
            _strict_bool(p["fill_to_end"], f"{prefix}.params.fill_to_end")
        if "copy_only" in p:
            _strict_bool(p["copy_only"], f"{prefix}.params.copy_only")
        if "source_formulas" in p and p["source_formulas"] is not None:
            if not isinstance(p["source_formulas"], Mapping):
                raise ValueError(
                    t(
                        "engine.recipe.err_invalid_field",
                        field=f"{prefix}.params.source_formulas",
                        reason="expected object",
                    )
                )

    elif kind in ("formula_column", "expression_column"):
        if "target_col_name" not in p:
            raise ValueError(
                t("engine.recipe.err_missing_field", field=f"{prefix}.params.target_col_name")
            )
        if "expr_text" not in p:
            raise ValueError(
                t("engine.recipe.err_missing_field", field=f"{prefix}.params.expr_text")
            )
        _strict_str(p["target_col_name"], f"{prefix}.params.target_col_name", allow_empty=False)
        _strict_str(p["expr_text"], f"{prefix}.params.expr_text")
        if "mode" in p:
            _strict_choice(p["mode"], VALID_EXPRESSION_MODES, f"{prefix}.params.mode")
        if "overwrite_col" in p:
            _strict_opt_str(p["overwrite_col"], f"{prefix}.params.overwrite_col")
        if "only_visible" in p:
            _strict_bool(p["only_visible"], f"{prefix}.params.only_visible")
        if "error_policy" in p:
            _strict_choice(
                p["error_policy"],
                VALID_EXPRESSION_ERROR_POLICIES,
                f"{prefix}.params.error_policy",
            )


# ---------------------------------------------------------------------------
# RecipeRunner: Headless Out-of-Core Execution via Isolated CsvEngine
# ---------------------------------------------------------------------------


def _resolve_col_id(columns: tuple[Any, ...], name_or_id: str) -> str:
    """Resolve a column name (preferred) or col_id against current snapshot columns."""
    for c in columns:
        if c.name == name_or_id:
            return str(c.col_id)
    for c in columns:
        if c.col_id == name_or_id:
            return str(c.col_id)
    raise KeyError(t("engine.recipe.col_not_found", col=name_or_id))


class RecipeRunner:
    """Executes a saved `Recipe` headless on a new input CSV with bounded RAM."""

    @staticmethod
    def _fuse_active_steps(active_steps: list[RecipeStep]) -> list[list[RecipeStep]]:
        """Group consecutive `filter`/`sort` steps so they execute in a single pass."""
        groups: list[list[RecipeStep]] = []
        for step in active_steps:
            if (
                step.kind in ("filter", "sort")
                and groups
                and groups[-1][0].kind in ("filter", "sort")
            ):
                groups[-1].append(step)
            else:
                groups.append([step])
        return groups

    @staticmethod
    def _parse_filter_conditions(
        cols: tuple[Any, ...], raw_filters: list[dict[str, Any]]
    ) -> list[FilterCondition]:
        parsed: list[FilterCondition] = []
        for idx, f in enumerate(raw_filters):
            raw_op = f["op"]
            if not isinstance(raw_op, str) or raw_op not in VALID_FILTER_OPERATORS:
                raise ValueError(f"Unsupported filter operator: {raw_op!r}")
            stage_val = _strict_int(f.get("stage", 0), f"filters[{idx}].stage")
            if stage_val < 0:
                raise ValueError(
                    t(
                        "engine.recipe.err_invalid_field",
                        field=f"filters[{idx}].stage",
                        reason="must be >= 0",
                    )
                )
            comb_val = _strict_choice(
                f.get("combinator", "and"),
                VALID_FILTER_COMBINATORS,
                f"filters[{idx}].combinator",
            )
            parsed.append(
                FilterCondition(
                    col_id=_resolve_col_id(cols, f["col"]),
                    op=raw_op,  # type: ignore[arg-type]
                    value=(
                        set(f["value"])
                        if raw_op in ("in_set", "not_in_set")
                        and isinstance(f.get("value"), list)
                        else f.get("value")
                    ),
                    value2=f.get("value2"),
                    case_sensitive=_strict_bool(
                        f.get("case_sensitive", False), f"filters[{idx}].case_sensitive"
                    ),
                    stage=stage_val,
                    combinator=comb_val,  # type: ignore[arg-type]
                )
            )
        return parsed

    @staticmethod
    def _parse_sort_specs(cols: tuple[Any, ...], raw_sorts: list[dict[str, Any]]) -> list[SortSpec]:
        return [
            SortSpec(
                col_id=_resolve_col_id(cols, s["col"]),
                descending=_strict_bool(s.get("descending", False), f"sorts[{idx}].descending"),
                nulls_last=_strict_bool(s.get("nulls_last", True), f"sorts[{idx}].nulls_last"),
            )
            for idx, s in enumerate(raw_sorts)
        ]

    @staticmethod
    def run(
        recipe: Recipe,
        input_path: Path,
        output_path: Path,
        progress_cb: ProgressCallback | None = None,
        cancel_token: CancelToken | None = None,
        temp_root: Path | None = None,
        allow_code: bool = False,
        memory_mode: MemoryMode = "eco",
        custom_budget_mb: int | None = None,
    ) -> Path:
        """Run `recipe` on `input_path` and stream-export the result to `output_path`."""
        from csv_editor.engine.csv_engine import CsvEngine

        if not allow_code and recipe.contains_code_steps():
            raise RecipeCodeNotAllowedError(
                t(
                    "engine.recipe.err_code_not_allowed",
                    expressions=recipe.format_code_steps_preview(),
                )
            )

        # Upfront strict schema & parameter validation BEFORE opening/importing any CSV (< 1 ms)
        recipe.validate()

        progress = progress_cb if progress_cb is not None else noop_progress
        in_path = Path(input_path)
        out_path = Path(output_path)

        active_steps = [s for s in recipe.steps if s.enabled]
        step_groups = RecipeRunner._fuse_active_steps(active_steps)
        total_stages = 2 + len(step_groups)  # import + fused step groups + export

        def _stage_progress(stage_idx: int, label: str) -> ProgressCallback:
            base = int((stage_idx * 100) // total_stages)
            span = max(1, int(100 // total_stages))

            def _cb(pct: int, msg: str) -> None:
                overall = min(99, base + int((pct * span) // 100))
                progress(overall, f"[{stage_idx + 1}/{total_stages}] {label}: {msg}")

            return _cb

        engine = CsvEngine(
            temp_root=temp_root,
            memory_mode=memory_mode,
            custom_budget_mb=custom_budget_mb,
            enable_undo=False,
        )
        try:
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()

            # 1. Import
            imp = recipe.import_config
            raw_col_types = imp.get("column_types") or {}
            parsed_col_types = {int(k): v for k, v in raw_col_types.items()}
            import_cfg = CsvImportConfig(
                path=in_path,
                encoding=str(imp.get("encoding", "utf-8")),
                delimiter=str(imp.get("delimiter", ";")),
                quote_char=imp.get("quote_char", '"'),
                line_terminator=imp.get("line_terminator", "auto"),
                has_header=_strict_bool(imp.get("has_header", True), "import_config.has_header"),
                skip_rows=_strict_int(imp.get("skip_rows", 0), "import_config.skip_rows"),
                all_as_text=_strict_bool(
                    imp.get("all_as_text", True), "import_config.all_as_text"
                ),
                column_types=parsed_col_types,
                import_date_target_format=str(
                    imp.get("import_date_target_format", "YYYY-MM-DD")
                ),
                trim_whitespace=_strict_bool(
                    imp.get("trim_whitespace", False), "import_config.trim_whitespace"
                ),
                source_format=str(imp.get("source_format", "auto")),
                sheet_name=(
                    str(imp["sheet_name"]) if imp.get("sheet_name") is not None else None
                ),
                json_array_path=(
                    str(imp["json_array_path"])
                    if imp.get("json_array_path") is not None
                    else None
                ),
                json_flatten=_strict_bool(
                    imp.get("json_flatten", True), "import_config.json_flatten"
                ),
                json_flatten_depth=_strict_int(
                    imp.get("json_flatten_depth", 0), "import_config.json_flatten_depth"
                ),
                xml_record_path=(
                    str(imp["xml_record_path"])
                    if imp.get("xml_record_path") is not None
                    else None
                ),
                xml_include_attributes=_strict_bool(
                    imp.get("xml_include_attributes", True),
                    "import_config.xml_include_attributes",
                ),
                xml_strip_namespaces=_strict_bool(
                    imp.get("xml_strip_namespaces", True),
                    "import_config.xml_strip_namespaces",
                ),
            )
            progress(0, t("engine.recipe.importing", name=in_path.name))
            engine.load_csv(
                import_cfg,
                cancel=cancel_token,
                progress=_stage_progress(0, t("engine.recipe.stage_import")),
            )

            # 2. Execute enabled (and fused filter/sort) step groups sequentially
            for idx, group in enumerate(step_groups):
                if cancel_token is not None:
                    cancel_token.raise_if_cancelled()
                if len(group) == 1:
                    step = group[0]
                    cb = _stage_progress(idx + 1, step.label)
                    RecipeRunner._apply_step(engine, step, cancel=cancel_token, progress=cb)
                else:
                    label = " + ".join(s.label for s in group)
                    cb = _stage_progress(idx + 1, label)
                    RecipeRunner._apply_fused_filter_sort(
                        engine, group, cancel=cancel_token, progress=cb
                    )
                engine.clear_history()

            # 3. Export
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            exp = recipe.export_config
            export_cfg = CsvExportConfig(
                path=out_path,
                encoding=str(exp.get("encoding", "utf-8")),
                delimiter=str(exp.get("delimiter", import_cfg.delimiter)),
                quote_char=exp.get("quote_char", '"'),
                line_terminator=exp.get("line_terminator", "\n"),
                include_header=_strict_bool(
                    exp.get("include_header", True), "export_config.include_header"
                ),
                strict_encoding=_strict_bool(
                    exp.get("strict_encoding", True), "export_config.strict_encoding"
                ),
                sanitize_formulas=_strict_bool(
                    exp.get("sanitize_formulas", False), "export_config.sanitize_formulas"
                ),
            )
            only_visible = _strict_bool(
                exp.get("only_visible", False), "export_config.only_visible"
            )
            engine.export_csv(
                export_cfg,
                only_visible=only_visible,
                cancel=cancel_token,
                progress=_stage_progress(total_stages - 1, t("engine.recipe.stage_export")),
            )
            progress(100, t("engine.recipe.done", name=out_path.name))
            return out_path
        finally:
            engine.close()

    @staticmethod
    def _apply_fused_filter_sort(
        engine: Any,
        group: list[RecipeStep],
        cancel: CancelToken | None,
        progress: ProgressCallback,
    ) -> None:
        snap = engine.current_snapshot
        cols = snap.columns
        final_filters: list[FilterCondition] = list(snap.active_filters)
        final_sorts: list[SortSpec] = list(snap.active_sorts)
        for step in group:
            if step.kind == "filter":
                final_filters = RecipeRunner._parse_filter_conditions(
                    cols, step.params.get("filters", [])
                )
            elif step.kind == "sort":
                final_sorts = RecipeRunner._parse_sort_specs(
                    cols, step.params.get("sorts", [])
                )
        engine.apply_filters_and_sort(
            final_filters, final_sorts, cancel=cancel, progress=progress
        )

    @staticmethod
    def _apply_step(
        engine: Any,
        step: RecipeStep,
        cancel: CancelToken | None,
        progress: ProgressCallback,
    ) -> None:
        snap = engine.current_snapshot
        cols = snap.columns
        p = step.params
        kind = step.kind

        if kind == "filter":
            conditions = RecipeRunner._parse_filter_conditions(cols, p.get("filters", []))
            sorts = list(snap.active_sorts)
            engine.apply_filters_and_sort(conditions, sorts, cancel=cancel, progress=progress)

        elif kind == "sort":
            sorts = RecipeRunner._parse_sort_specs(cols, p.get("sorts", []))
            filters = list(snap.active_filters)
            engine.apply_filters_and_sort(filters, sorts, cancel=cancel, progress=progress)

        elif kind == "delete_filtered_rows":
            engine.delete_filtered_rows(
                keep_instead_of_delete=_strict_bool(
                    p.get("keep_instead_of_delete", False), "params.keep_instead_of_delete"
                ),
                cancel=cancel,
                progress=progress,
            )

        elif kind == "delete_every_nth_row":
            engine.delete_every_nth_row(
                n=_strict_int(p.get("n", 2), "params.n"),
                offset=_strict_int(p.get("offset", 0), "params.offset"),
                on_visible_only=_strict_bool(
                    p.get("on_visible_only", False), "params.on_visible_only"
                ),
                cancel=cancel,
                progress=progress,
            )

        elif kind == "deduplicate":
            col_ids = [_resolve_col_id(cols, name) for name in p.get("cols", [])]
            engine.deduplicate(
                subset_col_ids=col_ids,
                keep=p.get("keep", "first"),
                cancel=cancel,
                progress=progress,
            )

        elif kind == "insert_column":
            engine.insert_column(
                _strict_int(p.get("at_idx", len(cols)), "params.at_idx"), str(p["name"])
            )

        elif kind == "rename_column":
            cid = _resolve_col_id(cols, p["old_name"])
            engine.rename_column(cid, str(p["new_name"]))

        elif kind == "promote_row_to_header":
            row_idx = _strict_int(p.get("row_index", 0), "params.row_index")
            del_above = _strict_bool(p.get("delete_above", False), "params.delete_above")
            engine.promote_row_to_header(
                row_idx,
                delete_above=del_above,
                cancel=cancel,
                progress=progress,
            )

        elif kind == "demote_header_to_row":
            engine.demote_header_to_row()

        elif kind == "duplicate_column":
            cid = _resolve_col_id(cols, p["col"])
            raw_idx = p.get("target_idx")
            target_idx = (
                _strict_int(raw_idx, "params.target_idx") if raw_idx is not None else None
            )
            raw_new_name = p.get("new_name")
            engine.duplicate_column(
                cid,
                target_idx=target_idx,
                new_name=str(raw_new_name) if raw_new_name else None,
            )

        elif kind == "drop_column":
            col_ids = [_resolve_col_id(cols, name) for name in p.get("cols", [])]
            engine.delete_columns(col_ids)

        elif kind == "reorder_columns":
            col_ids = [_resolve_col_id(cols, name) for name in p.get("cols", [])]
            engine.reorder_columns(col_ids)

        elif kind == "trim":
            col_ids = [_resolve_col_id(cols, name) for name in p.get("cols", [])]
            engine.transform_text(
                col_ids=col_ids,
                mode=p.get("mode", "trim"),
                cancel=cancel,
                progress=progress,
            )

        elif kind == "find_replace":
            raw_cols = p.get("cols")
            replace_col_ids: list[str] | None = (
                [_resolve_col_id(cols, name) for name in raw_cols]
                if raw_cols is not None
                else None
            )
            engine.replace_all(
                query=str(p["query"]),
                replacement=str(p["replacement"]),
                col_ids=replace_col_ids,
                case_sensitive=_strict_bool(
                    p.get("case_sensitive", False), "params.case_sensitive"
                ),
                regex=_strict_bool(p.get("regex", False), "params.regex"),
                cancel=cancel,
                progress=progress,
            )

        elif kind == "split_text_to_columns":
            cid = _resolve_col_id(cols, p["col"])
            raw_qc = p.get("quote_char", "")
            qc = "" if raw_qc is None else _strict_choice(
                raw_qc, VALID_SPLIT_QUOTE_CHARS, "params.quote_char"
            )
            engine.split_text_to_columns(
                col_id=cid,
                delimiter=str(p["delimiter"]),
                max_splits=_strict_int(p.get("max_splits", 0), "params.max_splits"),
                cancel=cancel,
                progress=progress,
                trim_whitespace=_strict_bool(
                    p.get("trim_whitespace", False), "params.trim_whitespace"
                ),
                quote_char=qc,
            )

        elif kind == "mojibake_repair":
            raw_cols = p.get("cols")
            col_ids = (
                [_resolve_col_id(cols, name) for name in raw_cols]
                if raw_cols is not None
                else [c.col_id for c in cols]
            )
            raw_suffix = _strict_opt_str(
                p.get("new_col_suffix"), "params.new_col_suffix", allow_empty=False
            )
            cfg = MojibakeRepairConfig(
                col_ids=col_ids,
                encode_as=str(p.get("encode_as", "cp1252")),
                decode_as=str(p.get("decode_as", "utf-8")),
                passes=_strict_int(p.get("passes", 1), "params.passes"),
                only_suspicious=_strict_bool(
                    p.get("only_suspicious", True), "params.only_suspicious"
                ),
                target_chars=str(p.get("target_chars", CHARSET_PRESETS["de"])),
                in_place=_strict_bool(p.get("in_place", True), "params.in_place"),
                new_col_suffix=raw_suffix,
            )
            engine.apply_mojibake_repair(cfg, progress_cb=progress, cancel_token=cancel)

        elif kind == "convert_date_format":
            raw_cols = p.get("cols") or []
            col_ids = [_resolve_col_id(cols, name) for name in raw_cols]
            date_cfg = DateConversionConfig(
                col_ids=col_ids,
                source_mode=p.get("source_mode", "auto_dmy"),
                custom_source_format=str(p.get("custom_source_format", "")),
                target_format=str(p.get("target_format", "TT.MM.JJJJ")),
                locale=p.get("locale", "de"),
                keep_unparsed=_strict_bool(
                    p.get("keep_unparsed", True), "params.keep_unparsed"
                ),
                in_place=_strict_bool(p.get("in_place", True), "params.in_place"),
                new_col_name=p.get("new_col_name"),
            )
            engine.convert_date_format(date_cfg, progress_cb=progress, cancel_token=cancel)

        elif kind == "convert_column_type":
            raw_cols = p.get("cols") or []
            col_ids = [_resolve_col_id(cols, name) for name in raw_cols]
            type_cfg = ColumnTypeConversionConfig(
                col_ids=col_ids,
                target_type=p.get("target_type", "number"),
                decimal_separator=p.get("decimal_separator", "auto"),
                on_unparsable=p.get("on_unparsable", "null"),
                in_place=_strict_bool(p.get("in_place", True), "params.in_place"),
                new_col_name=p.get("new_col_name"),
            )
            engine.convert_column_type(type_cfg, progress_cb=progress, cancel_token=cancel)

        elif kind == "auto_fill":
            raw_cols = p.get("cols") or []
            col_ids = [_resolve_col_id(cols, name) for name in raw_cols]
            s_start = _strict_int(p.get("source_start", 0), "params.source_start")
            s_stop = _strict_int(p.get("source_stop", 1), "params.source_stop")
            s_step = _strict_int(p.get("source_step", 1), "params.source_step")
            t_start = _strict_int(p.get("target_start", 1), "params.target_start")
            t_step = _strict_int(p.get("target_step", 1), "params.target_step")
            fill_to_end = _strict_bool(p.get("fill_to_end", False), "params.fill_to_end")
            raw_t_stop = p.get("target_stop")
            t_stop = (
                snap.visible_rows
                if fill_to_end
                else min(
                    _strict_int(raw_t_stop, "params.target_stop")
                    if raw_t_stop is not None
                    else snap.visible_rows,
                    snap.visible_rows,
                )
            )
            raw_src_formulas = p.get("source_formulas") or {}
            active_src_formulas: dict[str, str] = {}
            has_multi_formula_pattern = False
            for cname, raw_f in raw_src_formulas.items():
                if not raw_f:
                    continue
                if isinstance(raw_f, str):
                    active_src_formulas[str(cname)] = raw_f
                elif isinstance(raw_f, list):
                    non_empty = [str(item) for item in raw_f if item]
                    if len(non_empty) == 1:
                        active_src_formulas[str(cname)] = non_empty[0]
                    elif len(non_empty) > 1:
                        active_src_formulas[str(cname)] = non_empty[0]
                        has_multi_formula_pattern = True
            if active_src_formulas:
                is_full_col_from_row0 = (
                    not has_multi_formula_pattern
                    and s_start == 0
                    and s_stop == 1
                    and s_step == 1
                    and t_step == 1
                    and t_start in (0, 1)
                    and (fill_to_end or t_stop >= snap.visible_rows)
                )
                if not is_full_col_from_row0:
                    raise ValueError(
                        t(
                            "engine.recipe.err_legacy_autofill_formula",
                            cols=", ".join(active_src_formulas.keys()),
                        )
                    )
                migrated_cids: set[str] = set()
                for cname, f_str in active_src_formulas.items():
                    cur_cols = engine.current_snapshot.columns
                    target_cid = _resolve_col_id(cur_cols, cname)
                    target_col = next(c for c in cur_cols if c.col_id == target_cid)
                    engine.apply_expression_column(
                        target_col_name=target_col.name,
                        overwrite_col_id=target_cid,
                        expr_text=f_str,
                        mode="calc",
                        only_visible=bool(engine.current_snapshot.active_filters),
                        cancel=cancel,
                        progress=progress,
                    )
                    migrated_cids.add(target_cid)
                remaining_cids = [cid for cid in col_ids if cid not in migrated_cids]
                if remaining_cids:
                    engine.auto_fill(
                        source_rows=slice(s_start, s_stop, s_step),
                        target_rows=slice(t_start, t_stop, t_step),
                        col_ids=remaining_cids,
                        cancel=cancel,
                        progress=progress,
                        copy_only=_strict_bool(p.get("copy_only", False), "params.copy_only"),
                    )
            else:
                engine.auto_fill(
                    source_rows=slice(s_start, s_stop, s_step),
                    target_rows=slice(t_start, t_stop, t_step),
                    col_ids=col_ids,
                    cancel=cancel,
                    progress=progress,
                    copy_only=_strict_bool(p.get("copy_only", False), "params.copy_only"),
                )

        elif kind in ("formula_column", "expression_column"):
            raw_mode = p.get("mode", "calc")
            mode: ExpressionMode = "calc" if raw_mode == "formula" else raw_mode
            raw_err_policy = p.get("error_policy", "null")
            error_policy: ExpressionErrorPolicy = _strict_choice(
                raw_err_policy, VALID_EXPRESSION_ERROR_POLICIES, "params.error_policy"
            )  # type: ignore[assignment]
            target_col_name = str(p["target_col_name"])
            overwrite_name = p.get("overwrite_col")
            overwrite_cid = (
                _resolve_col_id(cols, overwrite_name) if overwrite_name else None
            )
            engine.apply_expression_column(
                target_col_name=target_col_name,
                overwrite_col_id=overwrite_cid,
                expr_text=str(p["expr_text"]),
                mode=mode,
                only_visible=_strict_bool(p.get("only_visible", False), "params.only_visible"),
                cancel=cancel,
                progress=progress,
                error_policy=error_policy,
            )

        else:
            raise ValueError(f"Unsupported recipe step kind: {kind!r}")


# ---------------------------------------------------------------------------
# Compact Human- & AI-Readable Pipeline Specification Export
# ---------------------------------------------------------------------------


def format_recipe_as_prompt(recipe: Recipe) -> str:
    """Format a `Recipe` as a concise Markdown specification & ready-to-use AI prompt."""
    imp = recipe.import_config
    exp = recipe.export_config
    active_steps = [s for s in recipe.steps if s.enabled]

    imp_enc = imp.get("encoding", "utf-8")
    imp_delim = imp.get("delimiter", ";")
    imp_quote = imp.get("quote_char", '"')
    imp_eol = imp.get("line_terminator", "auto")
    imp_header = imp.get("has_header", True)
    imp_skip = imp.get("skip_rows", 0)
    imp_text = imp.get("all_as_text", True)
    imp_trim = bool(imp.get("trim_whitespace", False))

    exp_enc = exp.get("encoding", "utf-8")
    exp_delim = exp.get("delimiter", imp_delim)
    exp_quote = exp.get("quote_char", '"')
    exp_eol = exp.get("line_terminator", "\n")
    exp_header = exp.get("include_header", True)

    lines: list[str] = [
        t("engine.recipe.prompt_title", name=recipe.name),
        "",
        t("engine.recipe.prompt_import_heading"),
        t(
            "engine.recipe.prompt_import_line1",
            encoding=imp_enc,
            delimiter=imp_delim,
            quote=imp_quote,
        ),
        t(
            "engine.recipe.prompt_import_line2",
            eol=imp_eol,
            header=imp_header,
            skip=imp_skip,
            all_text=imp_text,
            trim=imp_trim,
        ),
        "",
        t("engine.recipe.prompt_steps_heading", count=len(active_steps)),
    ]

    if not active_steps:
        lines.append(t("engine.recipe.prompt_no_steps"))
    else:
        for idx, step in enumerate(active_steps, start=1):
            lines.append(f"{idx}. **{step.label}** (`{step.kind}`)")

    lines.extend(
        [
            "",
            t("engine.recipe.prompt_export_heading"),
            t(
                "engine.recipe.prompt_export_line",
                encoding=exp_enc,
                delimiter=exp_delim,
                quote=exp_quote,
                eol=exp_eol,
                header=exp_header,
            ),
            "",
            t("engine.recipe.prompt_json_heading"),
            "```json",
            recipe.to_json(),
            "```",
            "",
        ]
    )
    return "\n".join(lines)
