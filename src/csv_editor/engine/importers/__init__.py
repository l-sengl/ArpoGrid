"""Extensible multi-format importer layer (Phase 35+).

`detect_source_format()` classifies a file as `"csv"` or `"spreadsheet"` from the explicit
`CsvImportConfig.source_format` request, the file extension, or magic bytes. Heavy format
back-ends (e.g. `spreadsheet.py` -> `python-calamine`) are imported lazily by the engine.

IMPORTANT: No PySide6 imports are permitted in this package.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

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


class SafeExpatXMLParser:
    """Expat-backed ElementTree parser compatible with `ET.iterparse` that forbids DTDs/entities.

    Unlike CPython's C `_elementtree.XMLParser` (which exposes no `.parser` attribute and
    therefore silently drops custom Expat DTD handlers), this class binds directly to
    `xml.parsers.expat.ParserCreate()` so `<!DOCTYPE>` and `<!ENTITY>` declarations are
    deterministically rejected on every platform and Python implementation.
    """

    def __init__(
        self,
        *,
        on_forbidden_dtd: Callable[[], NoReturn],
        target: Any = None,
        encoding: str | None = None,
    ) -> None:
        from xml.parsers import expat

        parser = expat.ParserCreate(encoding, "}")
        if target is None:
            target = ET.TreeBuilder()
        self.parser: Any = parser
        self._parser: Any = parser
        self.target: Any = target
        self._target: Any = target
        self._error = expat.error
        self._names: dict[str, str] = {}
        self._on_forbidden_dtd = on_forbidden_dtd
        self.entity: dict[str, str] = {}

        def _forbid(*_args: Any) -> Any:
            self._on_forbidden_dtd()

        parser.StartDoctypeDeclHandler = _forbid
        parser.EntityDeclHandler = _forbid
        parser.UnparsedEntityDeclHandler = _forbid
        parser.ExternalEntityRefHandler = _forbid
        parser.NotationDeclHandler = _forbid

        parser.DefaultHandlerExpand = self._default
        if hasattr(target, "start"):
            parser.StartElementHandler = self._start
        if hasattr(target, "end"):
            parser.EndElementHandler = self._end
        if hasattr(target, "start_ns"):
            parser.StartNamespaceDeclHandler = self._start_ns
        if hasattr(target, "end_ns"):
            parser.EndNamespaceDeclHandler = self._end_ns
        if hasattr(target, "data"):
            parser.CharacterDataHandler = target.data
        if hasattr(target, "comment"):
            parser.CommentHandler = target.comment
        if hasattr(target, "pi"):
            parser.ProcessingInstructionHandler = target.pi
        parser.buffer_text = True
        parser.ordered_attributes = True

    def _setevents(self, events_queue: Any, events_to_report: Sequence[str]) -> None:
        parser = self._parser
        append = events_queue.append
        for event_name in events_to_report:
            if event_name == "start":
                parser.ordered_attributes = True

                def _start_handler(
                    tag: str,
                    attrib_in: list[str],
                    event: str = event_name,
                    _append: Any = append,
                    _start: Any = self._start,
                ) -> None:
                    _append((event, _start(tag, attrib_in)))

                parser.StartElementHandler = _start_handler
            elif event_name == "end":

                def _end_handler(
                    tag: str,
                    event: str = event_name,
                    _append: Any = append,
                    _end: Any = self._end,
                ) -> None:
                    _append((event, _end(tag)))

                parser.EndElementHandler = _end_handler
            elif event_name == "start-ns":
                if hasattr(self.target, "start_ns"):

                    def _start_ns_handler(
                        prefix: str | None,
                        uri: str | None,
                        event: str = event_name,
                        _append: Any = append,
                        _start_ns: Any = self._start_ns,
                    ) -> None:
                        _append((event, _start_ns(prefix, uri)))

                    parser.StartNamespaceDeclHandler = _start_ns_handler
                else:

                    def _start_ns_plain(
                        prefix: str | None,
                        uri: str | None,
                        event: str = event_name,
                        _append: Any = append,
                    ) -> None:
                        _append((event, (prefix or "", uri or "")))

                    parser.StartNamespaceDeclHandler = _start_ns_plain
            elif event_name == "end-ns":
                if hasattr(self.target, "end_ns"):

                    def _end_ns_handler(
                        prefix: str | None,
                        event: str = event_name,
                        _append: Any = append,
                        _end_ns: Any = self._end_ns,
                    ) -> None:
                        _append((event, _end_ns(prefix)))

                    parser.EndNamespaceDeclHandler = _end_ns_handler
                else:

                    def _end_ns_plain(
                        _prefix: str | None,
                        event: str = event_name,
                        _append: Any = append,
                    ) -> None:
                        _append((event, None))

                    parser.EndNamespaceDeclHandler = _end_ns_plain
            elif event_name == "comment":

                def _comment_handler(
                    text: str,
                    event: str = event_name,
                    _append: Any = append,
                    _self: SafeExpatXMLParser = self,
                ) -> None:
                    _append((event, _self.target.comment(text)))

                parser.CommentHandler = _comment_handler
            elif event_name == "pi":

                def _pi_handler(
                    pi_target: str,
                    data: str,
                    event: str = event_name,
                    _append: Any = append,
                    _self: SafeExpatXMLParser = self,
                ) -> None:
                    _append((event, _self.target.pi(pi_target, data)))

                parser.ProcessingInstructionHandler = _pi_handler
            else:
                raise ValueError(f"unknown event {event_name!r}")

    def _raiseerror(self, value: Any) -> NoReturn:
        err = ET.ParseError(value)
        err.code = value.code
        err.position = (value.lineno, value.offset)
        raise err from value

    def _fixname(self, key: str) -> str:
        name = self._names.get(key)
        if name is None:
            name = "{" + key if "}" in key else key
            if len(self._names) < 8_192:
                self._names[key] = name
        return name

    def _start_ns(self, prefix: str | None, uri: str | None) -> Any:
        return self.target.start_ns(prefix or "", uri or "")

    def _end_ns(self, prefix: str | None) -> Any:
        return self.target.end_ns(prefix or "")

    def _start(self, tag: str, attr_list: list[str]) -> Any:
        fixname = self._fixname
        tag = fixname(tag)
        attrib: dict[str, str] = {}
        if attr_list:
            for i in range(0, len(attr_list), 2):
                attrib[fixname(attr_list[i])] = attr_list[i + 1]
        return self.target.start(tag, attrib)

    def _end(self, tag: str) -> Any:
        return self.target.end(self._fixname(tag))

    def _default(self, text: str) -> None:
        if text[:1] == "&":
            data_handler = getattr(self.target, "data", None)
            if data_handler is None:
                return
            ent_name = text[1:-1]
            if ent_name in self.entity:
                data_handler(self.entity[ent_name])
                return
            from xml.parsers import expat

            err = expat.error(
                f"undefined entity {text}: line {self.parser.ErrorLineNumber}, "
                f"column {self.parser.ErrorColumnNumber}"
            )
            err.code = 11  # XML_ERROR_UNDEFINED_ENTITY
            err.lineno = self.parser.ErrorLineNumber
            err.offset = self.parser.ErrorColumnNumber
            raise err

    def feed(self, data: bytes | str) -> None:
        try:
            self.parser.Parse(data, False)
        except self._error as exc:
            self._raiseerror(exc)

    def close(self) -> Any:
        try:
            self.parser.Parse(b"", True)
        except self._error as exc:
            self._raiseerror(exc)
        try:
            close_handler = getattr(self.target, "close", None)
            if close_handler is not None:
                return close_handler()
            return None
        finally:
            self.parser = None
            self._parser = None
            self.target = None
            self._target = None

    def __del__(self) -> None:
        # Break pyexpat callback reference cycles if aborted before close().
        self.parser = None
        self._parser = None
        self.target = None
        self._target = None

    def flush(self) -> None:
        get_defer = getattr(self.parser, "GetReparseDeferralEnabled", None)
        set_defer = getattr(self.parser, "SetReparseDeferralEnabled", None)
        was_enabled = get_defer() if callable(get_defer) else None
        try:
            if callable(set_defer):
                set_defer(False)
            self.parser.Parse(b"", False)
        except self._error as exc:
            self._raiseerror(exc)
        finally:
            if callable(set_defer) and was_enabled is not None:
                set_defer(was_enabled)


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
    fmt = detect_source_format(cfg.path, cfg.source_format)
    if fmt == SOURCE_FORMAT_SPREADSHEET:
        from csv_editor.engine.importers import spreadsheet

        return spreadsheet.import_spreadsheet_to_ipc(
            cfg,
            temp_store,
            cancel=cancel,
            progress=progress,
            batch_size=batch_size,
            unparsable_overrides_out=unparsable_overrides_out,
            unparsable_overlay_limit=unparsable_overlay_limit,
            diagnostics_out=diagnostics_out,
        )
    if fmt == SOURCE_FORMAT_JSON:
        from csv_editor.engine.importers import json_importer

        return json_importer.import_json_to_ipc(
            cfg,
            temp_store,
            cancel=cancel,
            progress=progress,
            batch_size=batch_size,
            unparsable_overrides_out=unparsable_overrides_out,
            unparsable_overlay_limit=unparsable_overlay_limit,
            diagnostics_out=diagnostics_out,
        )
    if fmt == SOURCE_FORMAT_XML:
        from csv_editor.engine.importers import xml_importer

        return xml_importer.import_xml_to_ipc(
            cfg,
            temp_store,
            cancel=cancel,
            progress=progress,
            batch_size=batch_size,
            unparsable_overrides_out=unparsable_overrides_out,
            unparsable_overlay_limit=unparsable_overlay_limit,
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
