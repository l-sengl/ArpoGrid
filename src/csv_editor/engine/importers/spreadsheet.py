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
import posixpath
import re
import threading
import xml.etree.ElementTree as ET
import zipfile
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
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
_MAX_ODS_EMPTY_ROW_REPEAT = 2_000_000  # Exceeds Calc's 1,048,576 max rows
_MAX_ODS_EMPTY_COL_REPEAT = 100_000  # Exceeds Calc's 16,384 max columns
_SHEET_HEAD_SCAN_BYTES = 65_536
_SHEET_STREAM_CHUNK_BYTES = 256 * 1024

_DIMENSION_REF_RE = re.compile(
    rb"<(?:[A-Za-z0-9_]+:)?dimension\b[^>]*\bref=[\"']([A-Za-z]{1,4})(\d+)(?::([A-Za-z]{1,4})(\d+))?[\"']"
)
_CELL_REF_RE = re.compile(rb'\br=["\']([A-Za-z]{1,4})(\d+)["\']')
_WORKSHEET_ROOT_RE = re.compile(rb"<(?:[A-Za-z0-9_]+:)?worksheet\b")
_RELS_TAG_RE = re.compile(rb"<(?:[A-Za-z0-9_]+:)?Relationship\b[^>]*>")
_RELS_TYPE_RE = re.compile(rb'\bType=["\']([^"\']+)["\']')
_RELS_TARGET_RE = re.compile(rb'\bTarget=["\']([^"\']+)["\']')
_ODS_TABLE_NS = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
_ODS_OFFICE_NS = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
_ODS_TABLE_TAG = f"{{{_ODS_TABLE_NS}}}table"
_ODS_ROW_TAG = f"{{{_ODS_TABLE_NS}}}table-row"
_ODS_CELL_TAGS: frozenset[str] = frozenset(
    {f"{{{_ODS_TABLE_NS}}}table-cell", f"{{{_ODS_TABLE_NS}}}covered-table-cell"}
)
_ODS_ROWS_REPEATED_ATTR = f"{{{_ODS_TABLE_NS}}}number-rows-repeated"
_ODS_COLS_REPEATED_ATTR = f"{{{_ODS_TABLE_NS}}}number-columns-repeated"
_ODS_CELL_VALUE_ATTRS: frozenset[str] = frozenset(
    {
        f"{{{_ODS_OFFICE_NS}}}value-type",
        f"{{{_ODS_OFFICE_NS}}}value",
        f"{{{_ODS_OFFICE_NS}}}date-value",
        f"{{{_ODS_OFFICE_NS}}}string-value",
        f"{{{_ODS_OFFICE_NS}}}boolean-value",
        f"{{{_ODS_OFFICE_NS}}}time-value",
        f"{{{_ODS_TABLE_NS}}}formula",
    }
)
_LEADING_COL_PROBE_ROWS = 1_024
_EXCEL_ERROR_TOKENS: frozenset[str] = frozenset(
    {"#DIV/0!", "#N/A", "#NAME?", "#NULL!", "#NUM!", "#REF!", "#VALUE!", "#GETTING_DATA"}
)
_FORMULA_NO_VALUE_RE = re.compile(rb"<(?:[A-Za-z0-9_]+:)?f\b[^>]*>.*?</(?:[A-Za-z0-9_]+:)?f>")
_OOXML_ZIP_SUFFIXES: frozenset[str] = frozenset({".xlsx", ".xlsm", ".xlsb", ".ods"})


class SpreadsheetImportError(ValueError):
    """Raised for unreadable, encrypted, corrupt or non-tabular spreadsheet files."""


def _collect_rels_worksheet_targets(
    zf: zipfile.ZipFile, infos: list[zipfile.ZipInfo]
) -> set[str]:
    """Collect normalized ZIP member paths referenced as OOXML worksheets in `*.rels`."""
    targets: set[str] = set()
    for info in infos:
        norm = info.filename.replace("\\", "/").lstrip("/")
        if not norm.lower().endswith(".rels"):
            continue
        try:
            with zf.open(info, "r") as member:
                head = member.read(_SHEET_HEAD_SCAN_BYTES)
        except (zipfile.BadZipFile, OSError, ValueError):
            continue
        # Resolve relative targets against the parent of `_rels/`
        # (e.g. `xl/_rels/workbook.xml.rels` -> `xl`)
        rels_dir = posixpath.dirname(norm)
        base_dir = (
            posixpath.dirname(rels_dir)
            if posixpath.basename(rels_dir).lower() == "_rels"
            else rels_dir
        )
        for tag_m in _RELS_TAG_RE.finditer(head):
            tag = tag_m.group(0)
            type_m = _RELS_TYPE_RE.search(tag)
            if type_m is None or not type_m.group(1).lower().endswith(b"/worksheet"):
                continue
            tgt_m = _RELS_TARGET_RE.search(tag)
            if tgt_m is None:
                continue
            raw_tgt = tgt_m.group(1).decode("utf-8", errors="ignore").replace("\\", "/")
            if not raw_tgt:
                continue
            if raw_tgt.startswith("/"):
                resolved = posixpath.normpath(raw_tgt.lstrip("/"))
            elif base_dir:
                resolved = posixpath.normpath(posixpath.join(base_dir, raw_tgt))
            else:
                resolved = posixpath.normpath(raw_tgt)
            targets.add(resolved.lstrip("/").lower())
    return targets


def _validate_ooxml_worksheet_safety(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    head: bytes,
    file_name: str,
) -> None:
    """Reject OOXML worksheets with extreme `<dimension>` or sparse cell-coordinate spans."""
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
                t("engine.importer.spreadsheet_unreadable", name=file_name)
            )
        return

    # Dimension omitted in head -> stream-scan the worksheet XML in bounded chunks with
    # small overlap so sparse-matrix bombs (e.g. A1 + XFD1048576) cannot bypass validation
    # by padding the XML past 2 MiB with comments or whitespace.
    min_c = 1 << 30
    max_c = -1
    min_r = 1 << 30
    max_r = -1
    col_cache: dict[bytes, int] = {}

    def _scan_cell_refs(buf: bytes) -> None:
        nonlocal min_c, max_c, min_r, max_r
        for cm in _CELL_REF_RE.finditer(buf):
            col_raw = cm.group(1)
            ci = col_cache.get(col_raw)
            if ci is None:
                ci = parse_excel_col_name(col_raw.decode("ascii"))
                col_cache[col_raw] = ci
            ri = int(cm.group(2))
            changed = False
            if ci < min_c:
                min_c = ci
                changed = True
            if ci > max_c:
                max_c = ci
                changed = True
            if ri < min_r:
                min_r = ri
                changed = True
            if ri > max_r:
                max_r = ri
                changed = True
            if changed and (max_c - min_c + 1) * (max_r - min_r + 1) > MAX_SPREADSHEET_CELLS:
                raise SpreadsheetImportError(
                    t("engine.importer.spreadsheet_unreadable", name=file_name)
                )

    if info.file_size <= _SHEET_HEAD_SCAN_BYTES:
        _scan_cell_refs(head)
        return

    chunk_size = _SHEET_STREAM_CHUNK_BYTES
    overlap_bytes = 64
    tail = b""
    with zf.open(info, "r") as member:
        while True:
            chunk = member.read(chunk_size)
            if not chunk:
                break
            buf = tail + chunk
            _scan_cell_refs(buf)
            tail = buf[-overlap_bytes:] if len(buf) > overlap_bytes else buf


def _parse_ods_repeat(
    elem: ET.Element, attr_name: str, hard_limit: int, file_name: str
) -> int:
    raw = elem.attrib.get(attr_name)
    if raw is None:
        return 1
    try:
        val = int(raw.strip())
    except ValueError:
        return 1
    if val < 1:
        return 1
    if val > hard_limit:
        raise SpreadsheetImportError(
            t("engine.importer.spreadsheet_unreadable", name=file_name)
        )
    return val


def _validate_ods_content_xml_safety(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    file_name: str,
) -> None:
    """Stream-inspect ODS `content.xml` against `table:number-rows/columns-repeated` bombs."""
    with zf.open(info, "r") as probe:
        head = probe.read(_SHEET_HEAD_SCAN_BYTES)
    if b"<!ENTITY" in head.upper():
        raise SpreadsheetImportError(
            t("engine.importer.spreadsheet_unreadable", name=file_name)
        )

    cur_row = 0
    max_used_row = -1
    max_used_col = -1
    total_non_empty_cells = 0
    row_rep = 1
    cur_col = 0
    row_has_data = False

    try:
        with zf.open(info, "r") as member:
            for event, elem in ET.iterparse(member, events=("start", "end")):
                tag = elem.tag
                if event == "start":
                    if tag == _ODS_TABLE_TAG:
                        cur_row = 0
                        max_used_row = -1
                        max_used_col = -1
                        total_non_empty_cells = 0
                    elif tag == _ODS_ROW_TAG:
                        row_rep = _parse_ods_repeat(
                            elem, _ODS_ROWS_REPEATED_ATTR, _MAX_ODS_EMPTY_ROW_REPEAT, file_name
                        )
                        cur_col = 0
                        row_has_data = False
                else:
                    if tag in _ODS_CELL_TAGS:
                        col_rep = _parse_ods_repeat(
                            elem, _ODS_COLS_REPEATED_ATTR, _MAX_ODS_EMPTY_COL_REPEAT, file_name
                        )
                        has_content = (
                            bool(_ODS_CELL_VALUE_ATTRS.intersection(elem.attrib.keys()))
                            or len(elem) > 0
                            or bool(elem.text and elem.text.strip())
                        )
                        if has_content:
                            row_has_data = True
                            total_non_empty_cells += row_rep * col_rep
                            max_used_col = max(max_used_col, cur_col + col_rep - 1)
                            if total_non_empty_cells > MAX_SPREADSHEET_CELLS:
                                raise SpreadsheetImportError(
                                    t("engine.importer.spreadsheet_unreadable", name=file_name)
                                )
                        cur_col += col_rep
                        elem.clear()
                    elif tag == _ODS_ROW_TAG:
                        if row_has_data:
                            max_used_row = max(max_used_row, cur_row + row_rep - 1)
                            if (
                                max_used_col >= 0
                                and (max_used_row + 1) * (max_used_col + 1)
                                > MAX_SPREADSHEET_CELLS
                            ):
                                raise SpreadsheetImportError(
                                    t("engine.importer.spreadsheet_unreadable", name=file_name)
                                )
                        cur_row += row_rep
                        elem.clear()
                    elif tag == _ODS_TABLE_TAG:
                        elem.clear()
    except ET.ParseError:
        # Let calamine produce its standard unreadable error for malformed XML
        return


def _validate_zip_spreadsheet_safety(file_path: Path) -> None:
    """Reject ZIP bombs, sparse-matrix bombs, and ODS repeat bombs before calamine opens."""
    try:
        if not zipfile.is_zipfile(file_path):
            return
    except OSError:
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

            rels_worksheets = _collect_rels_worksheet_targets(zf, infos)

            # Inspect ALL OOXML worksheet XMLs (including custom rels targets / non-sheet* names)
            # as well as ODS `content.xml` repeat-attribute bombs.
            for info in infos:
                norm_name = info.filename.replace("\\", "/").lstrip("/").lower()
                if not norm_name.endswith(".xml"):
                    continue
                if norm_name == "content.xml" or norm_name.endswith("/content.xml"):
                    _validate_ods_content_xml_safety(zf, info, file_path.name)
                    continue
                with zf.open(info, "r") as member:
                    head = member.read(_SHEET_HEAD_SCAN_BYTES)
                is_worksheet = (
                    norm_name in rels_worksheets
                    or norm_name.startswith("xl/worksheets/")
                    or _WORKSHEET_ROOT_RE.search(head) is not None
                )
                if is_worksheet:
                    _validate_ooxml_worksheet_safety(zf, info, head, file_path.name)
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


class _LeadingColShiftError(Exception):
    """Internal signal when an indented sheet later introduces data left of `first_col`."""

    def __init__(self, new_first_col: int) -> None:
        super().__init__(str(new_first_col))
        self.new_first_col = new_first_col


def _iter_text_rows_single_pass(
    sheet: Any,
    date_fmt: Callable[[Any], str],
    cancel: CancelToken | None,
    progress: ProgressCallback,
    formula_errors_out: list[int] | None = None,
    *,
    forced_first_col: int | None = None,
) -> Iterator[list[str]]:
    """Stream text rows of the used rectangle in a single `sheet.iter_rows()` pass.

    - Leading blank rows are skipped on the fly.
    - Trailing blank rows are withheld via a counter and discarded at EOF (interior blanks kept).
    - Leading blank columns (`first_col == 0` in 99.9% of sheets) stream immediately; indented
      tables (`first_col > 0`) probe up to `_LEADING_COL_PROBE_ROWS` rows before streaming.
    - Late-widening rows are handled cleanly by `importer.import_row_iterator_to_ipc()`.
    """
    est_rows = max(1, int(getattr(sheet, "height", 0) or 1))
    first_col: int | None = forced_first_col
    cur_width = 0
    started = False
    pending_blanks = 0
    err_count = 0
    emitted_rows = 0
    lead_buf: list[tuple[int, int, list[Any]]] = []
    lead_flushed = forced_first_col == 0

    def _convert_slice(row: Sequence[Any], fc: int, last_c: int) -> list[str]:
        nonlocal err_count, cur_width
        row_w = last_c - fc + 1
        if row_w > cur_width:
            cur_width = row_w
        out: list[str] = []
        for v in row[fc : last_c + 1]:
            text = _cell_to_str(v, date_fmt)
            if text in _EXCEL_ERROR_TOKENS:
                err_count += 1
            out.append(text)
        if len(out) < cur_width:
            out.extend([""] * (cur_width - len(out)))
        return out

    def _flush_lead_buf() -> Iterator[list[str]]:
        nonlocal lead_flushed, emitted_rows, cur_width
        assert first_col is not None
        fc = first_col
        max_w = max((last_c - fc + 1 for _b, last_c, _r in lead_buf), default=0)
        if max_w > cur_width:
            cur_width = max_w
        for blanks_before, last_c, buf_row in lead_buf:
            for _ in range(blanks_before):
                emitted_rows += 1
                yield [""] * cur_width
            emitted_rows += 1
            yield _convert_slice(buf_row, fc, last_c)
        lead_buf.clear()
        lead_flushed = True

    for r_idx, row in enumerate(sheet.iter_rows()):
        if (r_idx & 4095) == 0:
            if cancel is not None:
                cancel.raise_if_cancelled()
            progress(
                min(99, int(r_idx * 99 // est_rows)),
                t("engine.importer.reading_rows", rows=emitted_rows),
            )

        f, last = _row_extent(row)
        if f < 0:
            if started:
                pending_blanks += 1
            continue

        if not started:
            started = True
            if first_col is None:
                first_col = f
                if first_col == 0:
                    lead_flushed = True

        assert first_col is not None
        if lead_flushed:
            if f < first_col:
                raise _LeadingColShiftError(f)
            if pending_blanks > 0:
                for _ in range(pending_blanks):
                    emitted_rows += 1
                    yield [""] * cur_width
                pending_blanks = 0
            emitted_rows += 1
            yield _convert_slice(row, first_col, last)
        else:
            if f < first_col:
                first_col = f
            lead_buf.append((pending_blanks, last, list(row)))
            pending_blanks = 0
            if first_col == 0 or len(lead_buf) >= _LEADING_COL_PROBE_ROWS:
                yield from _flush_lead_buf()

    if lead_buf:
        yield from _flush_lead_buf()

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
        date_fmt = _make_date_formatter(cfg.import_date_target_format)
        forced_fc: int | None = None
        while True:
            formula_errs: list[int] = []
            inner_diag: list[ImportDiagnostics] = []
            rows = _iter_text_rows_single_pass(
                sheet,
                date_fmt,
                cancel,
                progress,
                formula_errors_out=formula_errs,
                forced_first_col=forced_fc,
            )
            try:
                snap = importer.import_row_iterator_to_ipc(
                    rows,
                    cfg,
                    temp_store,
                    short_row_fill="",
                    cancel=cancel,
                    progress=progress,
                    batch_size=batch_size,
                    unparsable_overrides_out=unparsable_overrides_out,
                    diagnostics_out=inner_diag,
                )
                break
            except _LeadingColShiftError as shift_exc:
                if unparsable_overrides_out is not None:
                    unparsable_overrides_out.clear()
                forced_fc = shift_exc.new_first_col
        if diagnostics_out is not None:
            from dataclasses import replace

            base_diag = inner_diag[0] if inner_diag else ImportDiagnostics()
            err_cells = formula_errs[0] if formula_errs else 0
            n_cols = len(snap.columns)
            base_diag = replace(
                base_diag,
                header_col_count=n_cols,
                max_col_count=n_cols,
                too_long_row_count=0,
                too_short_row_count=0,
                formula_error_cell_count=err_cells,
            )
            diagnostics_out.append(base_diag)
        return snap
    finally:
        wb.close()
