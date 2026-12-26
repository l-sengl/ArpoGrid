"""Extensible multi-format importer layer (Phase 35+).

`detect_source_format()` classifies a file as `"csv"` or `"spreadsheet"` from the explicit
`CsvImportConfig.source_format` request, the file extension, or magic bytes. Heavy format
back-ends (e.g. `spreadsheet.py` -> `python-calamine`) are imported lazily by the engine.

IMPORTANT: No PySide6 imports are permitted in this package.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from csv_editor.engine.types import (
    BATCH_SIZE,
    OVERLAY_PROMOTION_THRESHOLD,
    CancelToken,
    CsvImportConfig,
    ImportDiagnostics,
    MemoryMode,
    ProgressCallback,
    TableSnapshot,
    noop_progress,
)

if TYPE_CHECKING:
    from csv_editor.engine.temp_store import TempStore

SOURCE_FORMAT_AUTO = "auto"
SOURCE_FORMAT_CSV = "csv"
SOURCE_FORMAT_SPREADSHEET = "spreadsheet"
SOURCE_FORMAT_JSON = "json"
SOURCE_FORMAT_XML = "xml"

# JSON (`.json`) and JSON Lines / NDJSON (`.jsonl`, `.ndjson`).
JSON_EXTENSIONS: frozenset[str] = frozenset({".json", ".jsonl", ".ndjson"})

# XML (`.xml`).
XML_EXTENSIONS: frozenset[str] = frozenset({".xml"})

# Excel (.xlsx/.xlsm/.xls/.xlsb) and OpenDocument / LibreOffice Calc (.ods) workbooks.
SPREADSHEET_EXTENSIONS: frozenset[str] = frozenset({".xlsx", ".xlsm", ".xls", ".xlsb", ".ods"})

_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def unique_headers(keys: Sequence[str]) -> list[str]:
    """Replace empty names and de-duplicate so imported tables never get clashing headers."""
    seen: set[str] = set()
    out: list[str] = []
    for i, k in enumerate(keys):
        name = k if k else f"col_{i + 1}"
        base, n = name, 2
        while name in seen:
            name = f"{base}_{n}"
            n += 1
        seen.add(name)
        out.append(name)
    return out


def is_spreadsheet_extension(path: Path | str) -> bool:
    """Return True if `path` has a known spreadsheet-workbook extension."""
    return Path(path).suffix.lower() in SPREADSHEET_EXTENSIONS


def is_json_extension(path: Path | str) -> bool:
    """Return True if `path` has a JSON / JSON-Lines extension."""
    return Path(path).suffix.lower() in JSON_EXTENSIONS


def is_xml_extension(path: Path | str) -> bool:
    """Return True if `path` has an XML extension."""
    return Path(path).suffix.lower() in XML_EXTENSIONS


def has_ole2_magic(path: Path | str) -> bool:
    """Return True if the file starts with the legacy OLE2 compound-document signature."""
    try:
        with open(path, "rb") as fh:
            return fh.read(len(_OLE2_MAGIC)) == _OLE2_MAGIC
    except OSError:
        return False


def detect_source_format(path: Path | str, requested: str = SOURCE_FORMAT_AUTO) -> str:
    """Resolve the effective source format (`"csv"` or `"spreadsheet"`) for `path`.

    An explicit `requested` format wins; otherwise the extension decides, and files with an
    unknown extension are treated as spreadsheets only if they carry the OLE2 magic bytes.
    """
    if requested in (
        SOURCE_FORMAT_CSV,
        SOURCE_FORMAT_SPREADSHEET,
        SOURCE_FORMAT_JSON,
        SOURCE_FORMAT_XML,
    ):
        return requested
    if is_spreadsheet_extension(path):
        return SOURCE_FORMAT_SPREADSHEET
    if is_json_extension(path):
        return SOURCE_FORMAT_JSON
    if is_xml_extension(path):
        return SOURCE_FORMAT_XML
    if Path(path).suffix.lower() in (".csv", ".tsv", ".txt", ".dat", ".tab"):
        return SOURCE_FORMAT_CSV
    if has_ole2_magic(path):
        return SOURCE_FORMAT_SPREADSHEET
    return SOURCE_FORMAT_CSV


def is_non_csv_source(path: Path | str, requested: str = SOURCE_FORMAT_AUTO) -> bool:
    """Return True if opening `path` yields a non-CSV source that must not be overwritten."""
    return detect_source_format(path, requested) != SOURCE_FORMAT_CSV


def import_to_ipc(
    cfg: CsvImportConfig,
    temp_store: TempStore,
    *,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    batch_size: int = BATCH_SIZE,
    memory_mode: MemoryMode = "eco",
    unparsable_overrides_out: dict[str, dict[int, str]] | None = None,
    unparsable_overlay_limit: int = OVERLAY_PROMOTION_THRESHOLD,
    diagnostics_out: list[ImportDiagnostics] | None = None,
) -> TableSnapshot:
    """Dispatch `cfg` to the matching format importer and return its `TableSnapshot`."""
    if detect_source_format(cfg.path, cfg.source_format) == SOURCE_FORMAT_SPREADSHEET:
        from csv_editor.engine.importers import spreadsheet

        return spreadsheet.import_spreadsheet_to_ipc(
            cfg,
            temp_store,
            cancel=cancel,
            progress=progress,
            batch_size=batch_size,
            unparsable_overrides_out=unparsable_overrides_out,
            diagnostics_out=diagnostics_out,
        )
    if detect_source_format(cfg.path, cfg.source_format) == SOURCE_FORMAT_JSON:
        from csv_editor.engine.importers import json_importer

        return json_importer.import_json_to_ipc(
            cfg,
            temp_store,
            cancel=cancel,
            progress=progress,
            batch_size=batch_size,
            unparsable_overrides_out=unparsable_overrides_out,
            diagnostics_out=diagnostics_out,
        )
    if detect_source_format(cfg.path, cfg.source_format) == SOURCE_FORMAT_XML:
        from csv_editor.engine.importers import xml_importer

        return xml_importer.import_xml_to_ipc(
            cfg,
            temp_store,
            cancel=cancel,
            progress=progress,
            batch_size=batch_size,
            unparsable_overrides_out=unparsable_overrides_out,
            diagnostics_out=diagnostics_out,
        )
    from csv_editor.engine import importer

    return importer.import_csv_to_ipc(
        cfg,
        temp_store,
        cancel=cancel,
        progress=progress,
        batch_size=batch_size,
        memory_mode=memory_mode,
        unparsable_overrides_out=unparsable_overrides_out,
        unparsable_overlay_limit=unparsable_overlay_limit,
        diagnostics_out=diagnostics_out,
    )
