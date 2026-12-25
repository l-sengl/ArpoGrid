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

from csv_editor.engine.mojibake import CHARSET_PRESETS, MojibakeRepairConfig
from csv_editor.engine.types import (
    CancelToken,
    ColumnTypeConversionConfig,
    CsvExportConfig,
    CsvImportConfig,
    DateConversionConfig,
    ExpressionMode,
    FilterCondition,
    FilterOperator,
    MemoryMode,
    ProgressCallback,
    SortSpec,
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
        return cls(
            kind=raw_kind,  # type: ignore[arg-type]
            params=dict(raw_params),
            label=str(data.get("label", raw_kind)),
            enabled=bool(data.get("enabled", True)),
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "name": self.name,
            "created_at": self.created_at,
            "import_config": dict(self.import_config),
            "steps": [s.to_dict() for s in self.steps],
            "export_config": dict(self.export_config),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Recipe:
        ver = int(data.get("version", RECIPE_SCHEMA_VERSION))
        if ver != RECIPE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported recipe schema version: {ver}")
        raw_steps = data.get("steps", [])
        return cls(
            version=ver,
            name=str(data.get("name", t("engine.recipe.untitled"))),
            created_at=str(
                data.get(
                    "created_at",
                    datetime.datetime.now().isoformat(timespec="seconds"),
                )
            ),
            import_config=dict(data.get("import_config", {})),
            steps=tuple(RecipeStep.from_dict(s) for s in raw_steps),
            export_config=dict(data.get("export_config", {})),
        )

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
        for f in raw_filters:
            raw_op = f["op"]
            if not isinstance(raw_op, str) or raw_op not in VALID_FILTER_OPERATORS:
                raise ValueError(f"Unsupported filter operator: {raw_op!r}")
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
                    case_sensitive=bool(f.get("case_sensitive", False)),
                )
            )
        return parsed

    @staticmethod
    def _parse_sort_specs(cols: tuple[Any, ...], raw_sorts: list[dict[str, Any]]) -> list[SortSpec]:
        return [
            SortSpec(
                col_id=_resolve_col_id(cols, s["col"]),
                descending=bool(s.get("descending", False)),
                nulls_last=bool(s.get("nulls_last", True)),
            )
            for s in raw_sorts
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
                has_header=bool(imp.get("has_header", True)),
                skip_rows=int(imp.get("skip_rows", 0)),
                all_as_text=bool(imp.get("all_as_text", True)),
                column_types=parsed_col_types,
                import_date_target_format=str(
                    imp.get("import_date_target_format", "YYYY-MM-DD")
                ),
                trim_whitespace=bool(imp.get("trim_whitespace", False)),
                source_format=str(imp.get("source_format", "auto")),
                sheet_name=(
                    str(imp["sheet_name"]) if imp.get("sheet_name") is not None else None
                ),
                json_array_path=(
                    str(imp["json_array_path"])
                    if imp.get("json_array_path") is not None
                    else None
                ),
                json_flatten=bool(imp.get("json_flatten", True)),
                json_flatten_depth=int(imp.get("json_flatten_depth", 0)),
                xml_record_path=(
                    str(imp["xml_record_path"])
                    if imp.get("xml_record_path") is not None
                    else None
                ),
                xml_include_attributes=bool(imp.get("xml_include_attributes", True)),
                xml_strip_namespaces=bool(imp.get("xml_strip_namespaces", True)),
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
                include_header=bool(exp.get("include_header", True)),
            )
            only_visible = bool(exp.get("only_visible", False))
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
                keep_instead_of_delete=bool(p.get("keep_instead_of_delete", False)),
                cancel=cancel,
                progress=progress,
            )

        elif kind == "delete_every_nth_row":
            engine.delete_every_nth_row(
                n=int(p.get("n", 2)),
                offset=int(p.get("offset", 0)),
                on_visible_only=bool(p.get("on_visible_only", False)),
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
            engine.insert_column(int(p.get("at_idx", len(cols))), str(p["name"]))

        elif kind == "rename_column":
            cid = _resolve_col_id(cols, p["old_name"])
            engine.rename_column(cid, str(p["new_name"]))

        elif kind == "duplicate_column":
            cid = _resolve_col_id(cols, p["col"])
            raw_idx = p.get("target_idx")
            target_idx = int(raw_idx) if raw_idx is not None else None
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
                case_sensitive=bool(p.get("case_sensitive", False)),
                regex=bool(p.get("regex", False)),
                cancel=cancel,
                progress=progress,
            )

        elif kind == "split_text_to_columns":
            cid = _resolve_col_id(cols, p["col"])
            engine.split_text_to_columns(
                col_id=cid,
                delimiter=str(p["delimiter"]),
                max_splits=int(p.get("max_splits", 0)),
                cancel=cancel,
                progress=progress,
                trim_whitespace=bool(p.get("trim_whitespace", False)),
            )

        elif kind == "mojibake_repair":
            raw_cols = p.get("cols")
            col_ids = (
                [_resolve_col_id(cols, name) for name in raw_cols]
                if raw_cols
                else [c.col_id for c in cols]
            )
            cfg = MojibakeRepairConfig(
                col_ids=col_ids,
                encode_as=str(p.get("encode_as", "cp1252")),
                decode_as=str(p.get("decode_as", "utf-8")),
                passes=int(p.get("passes", 1)),
                only_suspicious=bool(p.get("only_suspicious", True)),
                target_chars=str(p.get("target_chars", CHARSET_PRESETS["de"])),
                in_place=bool(p.get("in_place", True)),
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
                keep_unparsed=bool(p.get("keep_unparsed", True)),
                in_place=bool(p.get("in_place", True)),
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
                in_place=bool(p.get("in_place", True)),
                new_col_name=p.get("new_col_name"),
            )
            engine.convert_column_type(type_cfg, progress_cb=progress, cancel_token=cancel)

        elif kind == "auto_fill":
            raw_cols = p.get("cols") or []
            col_ids = [_resolve_col_id(cols, name) for name in raw_cols]
            s_start = int(p.get("source_start", 0))
            s_stop = int(p.get("source_stop", 1))
            s_step = int(p.get("source_step", 1))
            t_start = int(p.get("target_start", 1))
            t_step = int(p.get("target_step", 1))
            t_stop = (
                snap.visible_rows
                if bool(p.get("fill_to_end", False))
                else min(int(p.get("target_stop", snap.visible_rows)), snap.visible_rows)
            )
            src_formulas = p.get("source_formulas") or {}
            if src_formulas and s_start < snap.visible_rows:
                seed_edits = [
                    (s_start, _resolve_col_id(cols, cname), str(f_str))
                    for cname, f_str in src_formulas.items()
                    if f_str
                ]
                if seed_edits:
                    engine.set_cells(seed_edits)
            engine.auto_fill(
                source_rows=slice(s_start, s_stop, s_step),
                target_rows=slice(t_start, t_stop, t_step),
                col_ids=col_ids,
                cancel=cancel,
                progress=progress,
                copy_only=bool(p.get("copy_only", False)),
            )

        elif kind in ("formula_column", "expression_column"):
            raw_mode = p.get("mode", "calc")
            mode: ExpressionMode = "calc" if raw_mode == "formula" else raw_mode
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
                only_visible=bool(p.get("only_visible", False)),
                cancel=cancel,
                progress=progress,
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
