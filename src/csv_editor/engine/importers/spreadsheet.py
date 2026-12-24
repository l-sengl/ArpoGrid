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
import re
import threading
import zipfile
from collections import OrderedDict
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
    parse_excel_col_name,
)
from csv_editor.i18n import t

_PREVIEW_CACHE_MIN_ROWS = 2_000
_PREVIEW_CACHE_SLOTS = 4
_PREVIEW_CACHE_MAX_CELLS = 50_000
_PREVIEW_CACHE_MAX_BYTES = 8 * 1024 * 1024
_SCAN_CANCEL_INTERVAL = 8_192
_MAX_EXACT_INT_FLOAT = float(1 << 53)

# ZIP-bomb & sparse-matrix DoS guard thresholds (Phase 39a)
MAX_ZIP_ENTRIES = 10_000
MAX_ZIP_ENTRY_BYTES = 512 * 1024 * 1024  # 512 MiB per uncompressed member
MAX_ZIP_TOTAL_BYTES = 1024 * 1024 * 1024  # 1 GiB total uncompressed
MAX_ZIP_COMPRESSION_RATIO = 200.0
_ZIP_RATIO_MIN_UNCOMPRESSED = 10 * 1024 * 1024  # Check ratio above 10 MiB
MAX_SPREADSHEET_CELLS = 50_000_000  # Protects against dense-grid OOM (e.g. A1:XFD1048576)
_SHEET_HEAD_SCAN_BYTES = 65_536
_SHEET_CELL_SCAN_MAX_BYTES = 2 * 1024 * 1024

_DIMENSION_REF_RE = re.compile(
    rb"<(?:[A-Za-z0-9_]+:)?dimension\b[^>]*\bref=[\"']([A-Za-z]{1,4})(\d+)(?::([A-Za-z]{1,4})(\d+))?[\"']"
)
_CELL_REF_RE = re.compile(rb"<(?:[A-Za-z0-9_]+:)?c\b[^>]*\br=[\"']([A-Za-z]{1,4})(\d+)[\"']")
_EXCEL_ERROR_TOKENS: frozenset[str] = frozenset(
    {"#DIV/0!", "#N/A", "#NAME?", "#NULL!", "#NUM!", "#REF!", "#VALUE!", "#GETTING_DATA"}
)
_FORMULA_NO_VALUE_RE = re.compile(rb"<(?:[A-Za-z0-9_]+:)?f\b[^>]*>.*?</(?:[A-Za-z0-9_]+:)?f>")
_OOXML_ZIP_SUFFIXES: frozenset[str] = frozenset({".xlsx", ".xlsm", ".xlsb", ".ods"})


class SpreadsheetImportError(ValueError):
    """Raised for unreadable, encrypted, corrupt or non-tabular spreadsheet files."""


def _validate_zip_spreadsheet_safety(file_path: Path) -> None:
    """Reject ZIP bombs and sparse-matrix bombs before `CalamineWorkbook.from_path()`."""
    try:
        with open(file_path, "rb") as fh:
            magic = fh.read(4)
    except OSError:
        return
    if not magic.startswith(b"PK\x03\x04"):
        return

    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > MAX_ZIP_ENTRIES:
                raise SpreadsheetImportError(
                    t("engine.importer.spreadsheet_unreadable", name=file_path.name)
                )
            total_uncompressed = 0
            for info in infos:
                if info.file_size > MAX_ZIP_ENTRY_BYTES:
                    raise SpreadsheetImportError(
                        t("engine.importer.spreadsheet_unreadable", name=file_path.name)
                    )
                total_uncompressed += info.file_size
                if total_uncompressed > MAX_ZIP_TOTAL_BYTES:
                    raise SpreadsheetImportError(
                        t("engine.importer.spreadsheet_unreadable", name=file_path.name)
                    )
                if info.file_size >= _ZIP_RATIO_MIN_UNCOMPRESSED:
                    comp = max(1, info.compress_size)
                    if (info.file_size / comp) > MAX_ZIP_COMPRESSION_RATIO:
                        raise SpreadsheetImportError(
                            t("engine.importer.spreadsheet_unreadable", name=file_path.name)
                        )

            # Inspect OOXML worksheet dimensions & sparse cell coordinates against OOM bombs
            for info in infos:
                norm_name = info.filename.replace("\\", "/").lower()
                if not (
                    norm_name.startswith("xl/worksheets/sheet") and norm_name.endswith(".xml")
                ):
                    continue
                with zf.open(info, "r") as member:
                    head = member.read(_SHEET_HEAD_SCAN_BYTES)
                m = _DIMENSION_REF_RE.search(head)
                if m is not None:
                    c1 = parse_excel_col_name(m.group(1).decode("ascii"))
                    r1 = int(m.group(2))
                    if m.group(3) is not None and m.group(4) is not None:
                        c2 = parse_excel_col_name(m.group(3).decode("ascii"))
                        r2 = int(m.group(4))
                    else:
                        c2, r2 = c1, r1
                    col_span = max(1, abs(c2 - c1) + 1)
                    row_span = max(1, abs(r2 - r1) + 1)
                    if col_span * row_span > MAX_SPREADSHEET_CELLS:
                        raise SpreadsheetImportError(
                            t("engine.importer.spreadsheet_unreadable", name=file_path.name)
                        )
                elif info.file_size <= _SHEET_CELL_SCAN_MAX_BYTES:
                    # Dimension omitted -> scan bounded XML for extreme sparse coordinates
                    with zf.open(info, "r") as member:
                        data = member.read(_SHEET_CELL_SCAN_MAX_BYTES)
                    min_c = 1 << 30
                    max_c = -1
                    min_r = 1 << 30
                    max_r = -1
                    for cm in _CELL_REF_RE.finditer(data):
                        ci = parse_excel_col_name(cm.group(1).decode("ascii"))
                        ri = int(cm.group(2))
                        if ci < min_c:
                            min_c = ci
                        if ci > max_c:
                            max_c = ci
                        if ri < min_r:
                            min_r = ri
                        if ri > max_r:
                            max_r = ri
                    if max_c >= min_c and max_r >= min_r:
                        span = (max_c - min_c + 1) * (max_r - min_r + 1)
                        if span > MAX_SPREADSHEET_CELLS:
                            raise SpreadsheetImportError(
                                t("engine.importer.spreadsheet_unreadable", name=file_path.name)
                            )
    except SpreadsheetImportError:
        raise
    except (zipfile.BadZipFile, OSError, ValueError):
        # Let calamine produce its standard error message for corrupt archives
        return


def _open_workbook(path: Path) -> Any:
    try:
        from python_calamine import CalamineWorkbook
    except ImportError as exc:  # pragma: no cover - dependency is declared in pyproject
        raise SpreadsheetImportError(t("engine.importer.spreadsheet_missing_dep")) from exc

    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix in _OOXML_ZIP_SUFFIXES and has_ole2_magic(file_path):
        # OOXML/ODS containers are ZIP files; an OLE2 shell around them means encryption.
        raise SpreadsheetImportError(
            t("engine.importer.spreadsheet_protected", name=file_path.name)
        )
    _validate_zip_spreadsheet_safety(file_path)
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


def _resolve_sheet(
    wb: Any, requested: str | None, *, strict: bool
) -> tuple[str | None, Any]:
    """Pick `(sheet_name, decoded_sheet)` in a single decode pass (no double sheet loading)."""
    names = [str(n) for n in wb.sheet_names]
    if not names:
        return None, None
    if requested is not None:
        if requested in names:
            return requested, wb.get_sheet_by_name(requested)
        if strict:
            raise SpreadsheetImportError(t("engine.importer.sheet_not_found", sheet=requested))
    first_sheet = None
    for idx, name in enumerate(names):
        try:
            sheet = wb.get_sheet_by_name(name)
            if idx == 0:
                first_sheet = sheet
            if sheet.height > 0:
                return name, sheet
        except Exception:  # chart sheets etc. -> skip
            continue
    return names[0], first_sheet


def _resolve_sheet_name(wb: Any, requested: str | None, *, strict: bool) -> str | None:
    """Pick the requested sheet, else the first non-empty sheet (else the first sheet)."""
    name, _sheet = _resolve_sheet(wb, requested, strict=strict)
    return name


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
    formula_errors_out: list[int] | None = None,
) -> Iterator[list[str]]:
    """Yield text rows of the used rectangle (uniform width, no jagged rows)."""
    first_row, last_row, first_col, last_col = extent
    if first_row < 0:
        return
    width = last_col - first_col + 1
    span = max(1, last_row - first_row + 1)
    err_count = 0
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
        out: list[str] = []
        for v in cells:
            text = _cell_to_str(v, date_fmt)
            if text in _EXCEL_ERROR_TOKENS:
                err_count += 1
            out.append(text)
        if len(out) < width:
            out.extend([""] * (width - len(out)))
        yield out
    if formula_errors_out is not None:
        formula_errors_out.append(err_count)


# ----------------------------------------------------------------------------
# Preview (sniff)
# ----------------------------------------------------------------------------

_cache_lock = threading.Lock()
_preview_cache: OrderedDict[tuple[str, int, int], dict[str, Any]] = OrderedDict()
_preview_cache_bytes: int = 0


def _estimate_rows_bytes(rows: list[list[Any]]) -> int:
    total = 64
    for r in rows:
        total += 64 + len(r) * 16
        for v in r:
            if isinstance(v, str):
                total += len(v)
    return total


def _read_head(path: Path, sheet_name: str | None, min_rows: int) -> dict[str, Any]:
    """Read (and cache) sheet names plus the first used rows of one sheet as raw values."""
    global _preview_cache_bytes
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    with _cache_lock:
        entry = _preview_cache.get(key)
        if entry is not None:
            _preview_cache.move_to_end(key)
            sheets: dict[str, tuple[list[list[Any]], bool, int]] = entry["sheets"]
            resolved = (
                sheet_name if sheet_name in entry["names"] else entry["default_sheet"]
            )
            if sheet_name is None:
                resolved = entry["default_sheet"]
            cached = sheets.get(resolved) if resolved is not None else ([], False, 0)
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
        if sheet_name is not None and sheet_name in names:
            resolved = sheet_name
            sheet = wb.get_sheet_by_name(resolved)
            default_sheet = resolved if sheet.height > 0 else (names[0] if names else None)
        else:
            default_sheet, sheet = _resolve_sheet(wb, None, strict=False)
            resolved = default_sheet
        rows: list[list[Any]] = []
        truncated = False
        if resolved is not None and sheet is not None:
            limit = max(min_rows, _PREVIEW_CACHE_MIN_ROWS)
            # Cap by total cells as well as rows to prevent wide-sheet preview cache bloat
            width_hint = max(1, int(getattr(sheet, "width", 1) or 1))
            cell_row_cap = max(min_rows, _PREVIEW_CACHE_MAX_CELLS // width_hint)
            eff_limit = min(limit, cell_row_cap)
            rows = [list(r) for r in islice(sheet.iter_rows(), eff_limit)]
            truncated = sheet.height > len(rows)
    finally:
        wb.close()

    est_bytes = _estimate_rows_bytes(rows)
    if est_bytes <= _PREVIEW_CACHE_MAX_BYTES:
        with _cache_lock:
            entry = _preview_cache.get(key)
            if entry is None:
                while len(_preview_cache) >= _PREVIEW_CACHE_SLOTS and _preview_cache:
                    _old_k, old_entry = _preview_cache.popitem(last=False)
                    _preview_cache_bytes = max(
                        0, _preview_cache_bytes - int(old_entry.get("bytes", 0))
                    )
                entry = {
                    "names": names,
                    "default_sheet": default_sheet,
                    "sheets": {},
                    "bytes": 0,
                }
                _preview_cache[key] = entry
            if resolved is not None:
                prev_sheet = entry["sheets"].get(resolved)
                prev_b = prev_sheet[2] if prev_sheet is not None else 0
                delta = est_bytes - prev_b
                while (
                    _preview_cache_bytes + delta > _PREVIEW_CACHE_MAX_BYTES
                    and len(_preview_cache) > 1
                ):
                    oldest_k = next(iter(_preview_cache))
                    if oldest_k == key:
                        break
                    _old_k, old_entry = _preview_cache.popitem(last=False)
                    _preview_cache_bytes = max(
                        0, _preview_cache_bytes - int(old_entry.get("bytes", 0))
                    )
                if _preview_cache_bytes + delta <= _PREVIEW_CACHE_MAX_BYTES:
                    entry["sheets"][resolved] = (rows, truncated, est_bytes)
                    entry["bytes"] = max(0, int(entry.get("bytes", 0)) + delta)
                    _preview_cache_bytes = max(0, _preview_cache_bytes + delta)
            _preview_cache.move_to_end(key)
    return {"names": names, "sheet": resolved, "rows": rows, "default_sheet": default_sheet}


def clear_preview_cache() -> None:
    """Drop all cached preview rows (used by tests and after file changes)."""
    global _preview_cache_bytes
    with _cache_lock:
        _preview_cache.clear()
        _preview_cache_bytes = 0


def _trim_head_rows(raw: list[list[Any]]) -> list[list[Any]]:
    """Drop leading blank rows and trim to a uniform-width used rectangle of the sample."""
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
    width = last_col - first_col + 1
    trimmed: list[list[Any]] = []
    for r in raw[first_row : last_row + 1]:
        sliced = list(r[first_col : last_col + 1])
        if len(sliced) < width:
            sliced.extend([None] * (width - len(sliced)))
        trimmed.append(sliced)
    return trimmed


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
        sheet_name, sheet = _resolve_sheet(wb, cfg.sheet_name, strict=True)
        if sheet_name is None or sheet is None:
            raise SpreadsheetImportError(
                t("engine.importer.spreadsheet_unreadable", name=file_path.name)
            )
        if cancel is not None:
            cancel.raise_if_cancelled()
        extent = _scan_extent(sheet, cancel)
        formula_errs: list[int] = []
        rows = _iter_text_rows(
            sheet,
            extent,
            _make_date_formatter(cfg.import_date_target_format),
            cancel,
            progress,
            formula_errors_out=formula_errs,
        )
        inner_diag: list[ImportDiagnostics] = []
        snap = importer.import_row_iterator_to_ipc(
            rows,
            cfg,
            temp_store,
            cancel=cancel,
            progress=progress,
            batch_size=batch_size,
            unparsable_overrides_out=unparsable_overrides_out,
            diagnostics_out=inner_diag,
        )
        if diagnostics_out is not None:
            base_diag = inner_diag[0] if inner_diag else ImportDiagnostics()
            err_cells = formula_errs[0] if formula_errs else 0
            if err_cells > 0:
                from dataclasses import replace

                base_diag = replace(base_diag, formula_error_cell_count=err_cells)
            diagnostics_out.append(base_diag)
        return snap
    finally:
        wb.close()
