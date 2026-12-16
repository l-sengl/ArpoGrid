"""Spreadsheet importer (`.xlsx`, `.xlsm`, `.xls`, `.xlsb`, `.ods`) based on `python-calamine`.

Cells are normalised to text rows and streamed through the shared
`importer.import_row_iterator_to_ipc()` pipeline so that all data lands in 65,536-row Arrow IPC
batches inside the `TempStore` (RAM-first + LZ4 spill) exactly like CSV data.

Notes:
- calamine (Rust) decodes one worksheet at a time into memory; the Python side never builds
  the full table, it only iterates and converts row by row.
- No PySide6 imports are permitted in this module.
"""

from __future__ import annotations

import datetime as dt
import math
import threading
from collections.abc import Callable, Iterator
from itertools import islice
from pathlib import Path
from typing import Any

from csv_editor.engine import importer, sniffer
from csv_editor.engine.importers import has_ole2_magic
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    CancelToken,
    CsvImportConfig,
    ImportDiagnostics,
    ProgressCallback,
    SniffResult,
    TableSnapshot,
    noop_progress,
)
from csv_editor.i18n import t

_PREVIEW_CACHE_MIN_ROWS = 2_000
_PREVIEW_CACHE_SLOTS = 4
_SCAN_CANCEL_INTERVAL = 8_192
_MAX_EXACT_INT_FLOAT = 1e15


class SpreadsheetImportError(ValueError):
    """Raised for unreadable, encrypted, corrupt or non-tabular spreadsheet files."""


def _open_workbook(path: Path) -> Any:
    try:
        from python_calamine import CalamineWorkbook
    except ImportError as exc:  # pragma: no cover - dependency is declared in pyproject
        raise SpreadsheetImportError(t("engine.importer.spreadsheet_missing_dep")) from exc

    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix != ".xls" and has_ole2_magic(file_path):
        # OOXML/ODS containers are ZIP files; an OLE2 shell around them means encryption.
        raise SpreadsheetImportError(
            t("engine.importer.spreadsheet_protected", name=file_path.name)
        )
    try:
        return CalamineWorkbook.from_path(str(file_path))
    except Exception as exc:
        key = (
            "engine.importer.spreadsheet_protected"
            if "password" in str(exc).lower() or "encrypt" in str(exc).lower()
            else "engine.importer.spreadsheet_unreadable"
        )
        raise SpreadsheetImportError(t(key, name=file_path.name)) from exc


def list_sheet_names(path: Path) -> list[str]:
    """Return all worksheet names of a workbook."""
    wb = _open_workbook(Path(path))
    try:
        return [str(n) for n in wb.sheet_names]
    finally:
        wb.close()


def _resolve_sheet_name(wb: Any, requested: str | None, *, strict: bool) -> str | None:
    """Pick the requested sheet, else the first non-empty sheet (else the first sheet)."""
    names = [str(n) for n in wb.sheet_names]
    if not names:
        return None
    if requested is not None:
        if requested in names:
            return requested
        if strict:
            raise SpreadsheetImportError(t("engine.importer.sheet_not_found", sheet=requested))
    for name in names:
        try:
            if wb.get_sheet_by_name(name).height > 0:
                return name
        except Exception:  # chart sheets etc. -> skip
            continue
    return names[0]


def _is_empty_cell(v: Any) -> bool:
    return v is None or (type(v) is str and v == "")


def _make_date_formatter(target_format: str) -> Callable[[Any], str]:
    """Return `f(date|datetime|time) -> str` honouring `import_date_target_format`."""
    from csv_editor.engine.dates import translate_calc_date_pattern

    try:
        fmt = translate_calc_date_pattern(target_format)
        dt.datetime(2000, 1, 2, 3, 4, 5).strftime(fmt)
        if "__CSV_ED_Q__" in fmt:
            raise ValueError("unsupported quarter token")
    except Exception:
        fmt = "%Y-%m-%d"
    has_time = any(tok in fmt for tok in ("%H", "%I", "%M", "%S", "%p"))

    def _fmt(v: Any) -> str:
        if isinstance(v, dt.datetime):
            midnight = v.time() == dt.time(0, 0)
            if midnight or has_time:
                return v.strftime(fmt)
            return v.strftime("%Y-%m-%d %H:%M:%S")
        if isinstance(v, dt.date):
            return dt.datetime(v.year, v.month, v.day).strftime(fmt)
        return v.isoformat()

    return _fmt


def _cell_to_str(v: Any, date_fmt: Callable[[Any], str]) -> str:
    """Convert one calamine cell value into the text form used by the row pipeline."""
    if type(v) is str:
        return v
    if v is None:
        return ""
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return ""
        if v.is_integer() and abs(v) < _MAX_EXACT_INT_FLOAT:
            return str(int(v))
        return repr(v)
    if isinstance(v, (dt.datetime, dt.date, dt.time)):
        try:
            return date_fmt(v)
        except (ValueError, OverflowError):
            return v.isoformat()
    if isinstance(v, dt.timedelta):
        total = int(v.total_seconds())
        sign = "-" if total < 0 else ""
        total = abs(total)
        return f"{sign}{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"
    return str(v)


def _row_extent(row: list[Any]) -> tuple[int, int]:
    """Return (first_non_empty, last_non_empty) indices of `row`, or (-1, -1) if blank."""
    n = len(row)
    if n == 0:
        return -1, -1
    last = n - 1
    while last >= 0 and _is_empty_cell(row[last]):
        last -= 1
    if last < 0:
        return -1, -1
    first = 0
    while _is_empty_cell(row[first]):
        first += 1
    return first, last


def _scan_extent(
    sheet: Any, cancel: CancelToken | None
) -> tuple[int, int, int, int]:
    """Find the used data rectangle `(first_row, last_row, first_col, last_col)` (0-based)."""
    first_row = last_row = -1
    first_col = 1 << 30
    last_col = -1
    for r_idx, row in enumerate(sheet.iter_rows()):
        if cancel is not None and r_idx % _SCAN_CANCEL_INTERVAL == 0:
            cancel.raise_if_cancelled()
        f, last = _row_extent(row)
        if f < 0:
            continue
        if first_row < 0:
            first_row = r_idx
        last_row = r_idx
        first_col = min(first_col, f)
        last_col = max(last_col, last)
    if first_row < 0:
        return -1, -1, 0, -1
    return first_row, last_row, first_col, last_col


def _iter_text_rows(
    sheet: Any,
    extent: tuple[int, int, int, int],
    date_fmt: Callable[[Any], str],
    cancel: CancelToken | None,
    progress: ProgressCallback,
) -> Iterator[list[str]]:
    """Yield text rows of the used rectangle (uniform width, no jagged rows)."""
    first_row, last_row, first_col, last_col = extent
    if first_row < 0:
        return
    width = last_col - first_col + 1
    span = max(1, last_row - first_row + 1)
    for r_idx, row in enumerate(sheet.iter_rows()):
        if r_idx < first_row:
            continue
        if r_idx > last_row:
            break
        done = r_idx - first_row
        if done % BATCH_SIZE == 0:
            if cancel is not None:
                cancel.raise_if_cancelled()
            progress(
                min(99, int(done * 100 // span)),
                t("engine.importer.reading_rows", rows=done),
            )
        cells = row[first_col : last_col + 1]
        out = [_cell_to_str(v, date_fmt) for v in cells]
        if len(out) < width:
            out.extend([""] * (width - len(out)))
        yield out


# ----------------------------------------------------------------------------
# Preview (sniff)
# ----------------------------------------------------------------------------

_cache_lock = threading.Lock()
_preview_cache: dict[tuple[str, int, int], dict[str, Any]] = {}


def _read_head(path: Path, sheet_name: str | None, min_rows: int) -> dict[str, Any]:
    """Read (and cache) sheet names plus the first used rows of one sheet as raw values."""
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    with _cache_lock:
        entry = _preview_cache.get(key)
        if entry is not None:
            sheets: dict[str, tuple[list[list[Any]], bool]] = entry["sheets"]
            resolved = (
                sheet_name if sheet_name in entry["names"] else entry["default_sheet"]
            )
            if sheet_name is None:
                resolved = entry["default_sheet"]
            cached = sheets.get(resolved) if resolved is not None else ([], False)
            if cached is not None and (not cached[1] or len(cached[0]) >= min_rows):
                return {
                    "names": entry["names"],
                    "sheet": resolved,
                    "rows": cached[0],
                    "default_sheet": entry["default_sheet"],
                }

    wb = _open_workbook(path)
    try:
        names = [str(n) for n in wb.sheet_names]
        default_sheet = _resolve_sheet_name(wb, None, strict=False)
        resolved = (
            sheet_name
            if sheet_name is not None and sheet_name in names
            else default_sheet
        )
        rows: list[list[Any]] = []
        truncated = False
        if resolved is not None:
            sheet = wb.get_sheet_by_name(resolved)
            limit = max(min_rows, _PREVIEW_CACHE_MIN_ROWS)
            rows = [list(r) for r in islice(sheet.iter_rows(), limit)]
            truncated = sheet.height > len(rows)
    finally:
        wb.close()

    with _cache_lock:
        entry = _preview_cache.get(key)
        if entry is None:
            if len(_preview_cache) >= _PREVIEW_CACHE_SLOTS:
                _preview_cache.pop(next(iter(_preview_cache)))
            entry = {"names": names, "default_sheet": default_sheet, "sheets": {}}
            _preview_cache[key] = entry
        if resolved is not None:
            entry["sheets"][resolved] = (rows, truncated)
    return {"names": names, "sheet": resolved, "rows": rows, "default_sheet": default_sheet}


def clear_preview_cache() -> None:
    """Drop all cached preview rows (used by tests and after file changes)."""
    with _cache_lock:
        _preview_cache.clear()


def _trim_head_rows(raw: list[list[Any]]) -> list[list[Any]]:
    """Drop leading blank rows and trim to the used column rectangle of the head sample."""
    first_row = -1
    first_col = 1 << 30
    last_col = -1
    last_row = -1
    for r_idx, row in enumerate(raw):
        f, last = _row_extent(row)
        if f < 0:
            continue
        if first_row < 0:
            first_row = r_idx
        last_row = r_idx
        first_col = min(first_col, f)
        last_col = max(last_col, last)
    if first_row < 0:
        return []
    return [r[first_col : last_col + 1] for r in raw[first_row : last_row + 1]]


def sniff_spreadsheet(
    path: Path,
    override: CsvImportConfig | None = None,
    preview_limit: int = sniffer.SNIFF_PREVIEW_ROWS,
) -> SniffResult:
    """Build the Import-Wizard preview for a spreadsheet (sheet list + first 100 rows)."""
    file_path = Path(path)
    skip_rows = override.skip_rows if override is not None else 0
    head = _read_head(file_path, override.sheet_name if override is not None else None,
                      skip_rows + preview_limit + 2)
    date_target = override.import_date_target_format if override is not None else "YYYY-MM-DD"
    date_fmt = _make_date_formatter(date_target)

    cfg = CsvImportConfig(
        path=file_path,
        encoding="utf-8",
        delimiter=override.delimiter if override is not None else ";",
        quote_char=override.quote_char if override is not None else '"',
        line_terminator="auto",
        has_header=override.has_header if override is not None else True,
        skip_rows=skip_rows,
        all_as_text=override.all_as_text if override is not None else True,
        column_types=dict(override.column_types) if override is not None else {},
        import_date_target_format=date_target,
        trim_whitespace=override.trim_whitespace if override is not None else False,
        source_format="spreadsheet",
        sheet_name=head["sheet"],
    )

    trimmed = _trim_head_rows(head["rows"])
    text_rows = [[_cell_to_str(v, date_fmt) for v in r] for r in trimmed[skip_rows:]]
    headers, preview_rows = sniffer.build_preview_from_rows(
        text_rows, cfg, preview_limit=preview_limit
    )
    return SniffResult(
        detected_config=cfg,
        detected_eol_display="",
        preview_headers=headers,
        preview_rows=preview_rows,
        had_encoding_replacements=False,
        available_sheets=list(head["names"]),
        source_format="spreadsheet",
    )


# ----------------------------------------------------------------------------
# Import
# ----------------------------------------------------------------------------


def import_spreadsheet_to_ipc(
    cfg: CsvImportConfig,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    batch_size: int = BATCH_SIZE,
    unparsable_overrides_out: dict[str, dict[int, str]] | None = None,
    diagnostics_out: list[ImportDiagnostics] | None = None,
) -> TableSnapshot:
    """Stream one worksheet into 65,536-row Arrow IPC batches inside the `TempStore`."""
    file_path = Path(cfg.path)
    progress(0, t("engine.importer.opening", name=file_path.name))
    wb = _open_workbook(file_path)
    try:
        sheet_name = _resolve_sheet_name(wb, cfg.sheet_name, strict=True)
        if sheet_name is None:
            raise SpreadsheetImportError(
                t("engine.importer.spreadsheet_unreadable", name=file_path.name)
            )
        sheet = wb.get_sheet_by_name(sheet_name)
        if cancel is not None:
            cancel.raise_if_cancelled()
        extent = _scan_extent(sheet, cancel)
        rows = _iter_text_rows(
            sheet, extent, _make_date_formatter(cfg.import_date_target_format), cancel, progress
        )
        return importer.import_row_iterator_to_ipc(
            rows,
            cfg,
            temp_store,
            cancel=cancel,
            progress=progress,
            batch_size=batch_size,
            unparsable_overrides_out=unparsable_overrides_out,
            diagnostics_out=diagnostics_out,
        )
    finally:
        wb.close()
