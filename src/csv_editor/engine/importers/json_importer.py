"""JSON / NDJSON importer (`.json`, `.jsonl`, `.ndjson`) with true streaming.

Layouts (auto-detected from the first 256 KB):

- **NDJSON / JSON Lines:** one JSON value per line, parsed line by line (fault tolerant: broken
  lines are skipped and counted, invalid bytes become U+FFFD).
- **Standard JSON:** a top-level array of records or a nested array such as `data.items`,
  streamed event-by-event with `ijson` (never a monolithic `json.loads()` of the whole file).

Records are flattened (`customer.address.city`), lists are serialised as compact JSON text and
the union of all keys (schema drift!) is discovered in a first streaming pass. The second pass
feeds text rows into the shared `importer.import_row_iterator_to_ipc()` pipeline, so everything
lands in 65,536-row Arrow IPC batches inside the `TempStore` exactly like CSV data.

No PySide6 imports are permitted in this module.
"""

from __future__ import annotations

import codecs
import dataclasses
import io
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

from csv_editor.engine import importer, sniffer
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

JSON_SAMPLE_BYTES = 256 * 1024
JSON_PATH_ROOT_OBJECT = "$"  # whole top-level object is exactly one record
KIND_NDJSON = "ndjson"
KIND_JSON = "json"

_CANCEL_INTERVAL = 1_024
_READ_CHUNK = 256 * 1024
_MAX_PATH_CANDIDATES = 24
_SCAN_PROGRESS_SHARE = 45  # % of the progress bar used by the schema-scan pass
_NDJSON_EXTENSIONS = (".jsonl", ".ndjson")
_BOMS: tuple[tuple[bytes, str], ...] = (
    (codecs.BOM_UTF8, "utf-8"),
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


class JsonImportError(ValueError):
    """Raised for syntactically broken, empty or non-tabular JSON files."""


def _require_ijson() -> Any:
    try:
        import ijson
    except ImportError as exc:  # pragma: no cover - dependency is declared in pyproject
        raise JsonImportError(t("engine.importer.json_missing_dep")) from exc
    return ijson


# ----------------------------------------------------------------------------
# Low-level reading
# ----------------------------------------------------------------------------


def _detect_encoding(head: bytes) -> str:
    for bom, enc in _BOMS:
        if head.startswith(bom):
            return "utf-8-sig" if enc == "utf-8" else enc
    return "utf-8"


class _Utf8Reader(io.RawIOBase):
    """Binary stream that yields clean UTF-8 (BOM stripped, invalid bytes -> U+FFFD, no NULs)."""

    def __init__(self, fh: Any, encoding: str) -> None:
        self._fh = fh
        self._decoder = codecs.getincrementaldecoder(encoding)(errors="replace")
        self._pending = b""
        self._eof = False

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = 1 << 62
        while len(self._pending) < size and not self._eof:
            raw = self._fh.read(_READ_CHUNK)
            text = self._decoder.decode(raw, final=not raw)
            if not raw:
                self._eof = True
            if text:
                self._pending += text.replace("\x00", "").encode("utf-8")
        out, self._pending = self._pending[:size], self._pending[size:]
        return out

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def _open_file(path: Path) -> tuple[Any, str]:
    fh = open(path, "rb")  # noqa: SIM115 - closed by callers via try/finally
    head = fh.read(4)
    fh.seek(0)
    return fh, _detect_encoding(head)


def _parse_line(text: str) -> Any:
    """Parse one NDJSON line; raises `ValueError` for broken lines."""
    return json.loads(text.replace("\x00", ""), strict=False)


# ----------------------------------------------------------------------------
# Layout detection (sniffing)
# ----------------------------------------------------------------------------


@dataclass(slots=True)
class JsonLayout:
    """Detected JSON layout: kind (`ndjson`|`json`), array path and discoverable paths."""

    kind: str
    array_path: str
    available_paths: list[str]


def _read_sample(path: Path) -> tuple[str, bool]:
    """Return (decoded 256 KB sample, was_truncated)."""
    fh, enc = _open_file(path)
    try:
        raw = fh.read(JSON_SAMPLE_BYTES + 1)
    finally:
        fh.close()
    truncated = len(raw) > JSON_SAMPLE_BYTES
    raw = raw[:JSON_SAMPLE_BYTES]
    dec = codecs.getincrementaldecoder(enc)(errors="replace")
    return dec.decode(raw, final=False).replace("\x00", ""), truncated


def _sample_is_ndjson(sample: str, truncated: bool, path: Path) -> bool:
    lines = [ln for ln in sample.splitlines() if ln.strip()]
    if truncated and len(lines) > 1:
        lines = lines[:-1]  # last line may be cut in the middle
    if not lines:
        return path.suffix.lower() in _NDJSON_EXTENSIONS
    first = lines[0].lstrip("\ufeff").strip()
    if not first.startswith(("{", "[")):
        return False
    try:
        _parse_line(first)
    except ValueError:
        return False
    if path.suffix.lower() in _NDJSON_EXTENSIONS:
        return True
    if len(lines) < 2 or not first.startswith("{"):
        return False
    try:
        return isinstance(_parse_line(lines[1].strip()), dict)
    except ValueError:
        return False


def _discover_array_paths(sample_bytes: bytes) -> tuple[list[str], bool]:
    """Return (paths of record arrays outside other arrays, root_is_object) from a sample."""
    ijson = _require_ijson()
    paths: list[str] = []
    root_is_object = False
    depth = 0
    pending: str | None = None
    try:
        for prefix, event, _value in ijson.parse(io.BytesIO(sample_bytes), use_float=True):
            if pending is not None:
                if event == "start_map" and pending not in paths:
                    paths.append(pending)
                pending = None
            if event == "start_map" and prefix == "" and depth == 0:
                root_is_object = True
            elif event == "start_array":
                if depth == 0:
                    pending = prefix
                depth += 1
            elif event == "end_array":
                depth -= 1
            if len(paths) >= _MAX_PATH_CANDIDATES:
                break
    except Exception:  # noqa: BLE001 - truncated sample ends mid-document
        pass
    return paths, root_is_object


def detect_layout(path: Path, requested_path: str | None = None) -> JsonLayout:
    """Detect NDJSON vs. standard JSON and the record-array path from the first 256 KB."""
    file_path = Path(path)
    sample, truncated = _read_sample(file_path)
    stripped = sample.lstrip("\ufeff \t\r\n")
    if not stripped:
        raise JsonImportError(t("engine.importer.json_empty", name=file_path.name))

    if _sample_is_ndjson(sample, truncated, file_path):
        return JsonLayout(KIND_NDJSON, "", [])

    if stripped[0] not in "[{":
        raise JsonImportError(t("engine.importer.json_invalid", name=file_path.name))

    if stripped[0] == "[":
        paths, root_is_object = [""], False
    else:
        paths, root_is_object = _discover_array_paths(stripped.encode("utf-8"))
    available = list(paths)
    if root_is_object or stripped[0] == "{":
        available.append(JSON_PATH_ROOT_OBJECT)

    if requested_path is not None:
        chosen = requested_path.strip()
    elif paths:
        chosen = paths[0]
    elif root_is_object:
        chosen = JSON_PATH_ROOT_OBJECT
    else:
        raise JsonImportError(t("engine.importer.json_not_tabular", name=file_path.name))
    if chosen not in available:
        available.append(chosen)
    return JsonLayout(KIND_JSON, chosen, available)


# ----------------------------------------------------------------------------
# Flattening
# ----------------------------------------------------------------------------

_COMPACT = {"separators": (",", ":"), "ensure_ascii": False}


def _flatten_into(
    out: dict[str, Any], prefix: str, value: Any, sep: str, level: int, max_depth: int
) -> None:
    if isinstance(value, dict) and value and (max_depth <= 0 or level < max_depth):
        for key, sub in value.items():
            name = f"{prefix}{sep}{key}" if prefix else str(key)
            _flatten_into(out, name, sub, sep, level + 1, max_depth)
    else:
        out[prefix] = value


def flatten_record(
    record: Any, *, flatten: bool = True, max_depth: int = 0, separator: str = "."
) -> dict[str, Any]:
    """Flatten one record into `{column: leaf}`; non-object records become a `value` column."""
    if not isinstance(record, dict):
        return {"value": record}
    if not flatten:
        return {str(k): v for k, v in record.items()}
    out: dict[str, Any] = {}
    for key, sub in record.items():
        _flatten_into(out, str(key), sub, separator, 1, max_depth)
    return out


def _to_text(v: Any) -> str:
    if v is None:
        return ""
    if type(v) is str:
        return v
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, (list, dict)):
        return json.dumps(v, **_COMPACT)  # type: ignore[arg-type]
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return f"{v:.1f}"
    return str(v)


# ----------------------------------------------------------------------------
# Record streams
# ----------------------------------------------------------------------------


class _Stats:
    """Mutable counters shared between the record iterator and the importer."""

    __slots__ = ("skipped",)

    def __init__(self) -> None:
        self.skipped = 0


def _iter_ndjson(
    path: Path, stats: _Stats, cancel: CancelToken | None, position_cb: Any
) -> Iterator[Any]:
    fh, enc = _open_file(path)
    try:
        wrapper = io.TextIOWrapper(fh, encoding=enc, errors="replace", newline=None)
        for n, line in enumerate(wrapper):
            if n % _CANCEL_INTERVAL == 0:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                position_cb(fh.tell())
            text = line.strip()
            if not text:
                continue
            try:
                value = _parse_line(text)
            except ValueError:
                stats.skipped += 1
                continue
            if isinstance(value, list) and value and all(isinstance(x, dict) for x in value):
                yield from value  # a whole record array on a single line
            else:
                yield value
    finally:
        fh.close()


def _iter_json(
    path: Path,
    array_path: str,
    name: str,
    cancel: CancelToken | None,
    position_cb: Any,
) -> Iterator[Any]:
    ijson = _require_ijson()
    fh, enc = _open_file(path)
    try:
        stream = io.BufferedReader(_Utf8Reader(fh, enc))
        if array_path == JSON_PATH_ROOT_OBJECT:
            prefix = ""
        elif array_path:
            prefix = f"{array_path}.item"
        else:
            prefix = "item"
        try:
            for n, rec in enumerate(ijson.items(stream, prefix, use_float=True)):
                if n % _CANCEL_INTERVAL == 0:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    position_cb(fh.tell())
                yield rec
        except ijson.JSONError as exc:
            raise JsonImportError(
                t("engine.importer.json_invalid_detail", name=name, error=str(exc))
            ) from exc
    finally:
        fh.close()


def _iter_records(
    path: Path,
    layout: JsonLayout,
    stats: _Stats,
    cancel: CancelToken | None,
    position_cb: Any,
) -> Iterator[Any]:
    if layout.kind == KIND_NDJSON:
        return _iter_ndjson(path, stats, cancel, position_cb)
    return _iter_json(path, layout.array_path, path.name, cancel, position_cb)


# ----------------------------------------------------------------------------
# Preview (sniff)
# ----------------------------------------------------------------------------


def _sample_records(path: Path, layout: JsonLayout, limit: int) -> list[Any]:
    sample, truncated = _read_sample(path)
    if layout.kind == KIND_NDJSON:
        lines = [ln for ln in sample.splitlines() if ln.strip()]
        if truncated and len(lines) > 1:
            lines = lines[:-1]
        records: list[Any] = []
        for ln in lines:
            try:
                value = _parse_line(ln.strip())
            except ValueError:
                continue
            records.append(value)
            if len(records) >= limit:
                break
        return records
    ijson = _require_ijson()
    ap = layout.array_path
    prefix = "" if ap == JSON_PATH_ROOT_OBJECT else (f"{ap}.item" if ap else "item")
    records = []
    data = io.BytesIO(sample.lstrip("\ufeff").encode("utf-8"))
    try:
        for rec in islice(ijson.items(data, prefix, use_float=True), limit):
            records.append(rec)
    except Exception:  # noqa: BLE001 - truncated sample ends mid-document
        pass
    return records


def sniff_json(
    path: Path,
    override: CsvImportConfig | None = None,
    preview_limit: int = sniffer.SNIFF_PREVIEW_ROWS,
) -> SniffResult:
    """Build the Import-Wizard preview for a JSON/NDJSON file (columns + first 100 rows)."""
    file_path = Path(path)
    layout = detect_layout(
        file_path, override.json_array_path if override is not None else None
    )
    flatten = override.json_flatten if override is not None else True
    depth = override.json_flatten_depth if override is not None else 0
    records = _sample_records(file_path, layout, preview_limit)

    flat_rows = [flatten_record(r, flatten=flatten, max_depth=depth) for r in records]
    keys: dict[str, None] = {}
    for row in flat_rows:
        for k in row:
            keys.setdefault(k, None)
    headers = _unique_headers(list(keys))
    text_rows: list[list[str]] = []
    if headers:
        text_rows.append(headers)
        text_rows.extend([_to_text(row.get(k)) for k in keys] for row in flat_rows)

    cfg = CsvImportConfig(
        path=file_path,
        encoding="utf-8",
        delimiter=override.delimiter if override is not None else ";",
        quote_char=override.quote_char if override is not None else '"',
        line_terminator="auto",
        has_header=True,
        skip_rows=0,
        all_as_text=override.all_as_text if override is not None else True,
        column_types=dict(override.column_types) if override is not None else {},
        import_date_target_format=(
            override.import_date_target_format if override is not None else "YYYY-MM-DD"
        ),
        trim_whitespace=override.trim_whitespace if override is not None else False,
        source_format="json",
        json_array_path=layout.array_path if layout.kind == KIND_JSON else None,
        json_flatten=flatten,
        json_flatten_depth=depth,
    )
    out_headers, preview_rows = sniffer.build_preview_from_rows(
        text_rows, cfg, preview_limit=preview_limit
    )
    return SniffResult(
        detected_config=cfg,
        detected_eol_display="",
        preview_headers=out_headers,
        preview_rows=preview_rows,
        had_encoding_replacements=False,
        source_format="json",
        available_json_paths=list(layout.available_paths),
        json_layout=layout.kind,
    )


def _unique_headers(keys: list[str]) -> list[str]:
    """Replace empty names and de-duplicate so the table never gets clashing headers."""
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


# ----------------------------------------------------------------------------
# Import
# ----------------------------------------------------------------------------


def import_json_to_ipc(
    cfg: CsvImportConfig,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    batch_size: int = BATCH_SIZE,
    unparsable_overrides_out: dict[str, dict[int, str]] | None = None,
    diagnostics_out: list[ImportDiagnostics] | None = None,
) -> TableSnapshot:
    """Stream a JSON/NDJSON file into 65,536-row Arrow IPC batches inside the `TempStore`."""
    file_path = Path(cfg.path)
    progress(0, t("engine.importer.opening", name=file_path.name))
    layout = detect_layout(file_path, cfg.json_array_path)
    total_bytes = max(1, os.path.getsize(file_path))
    flatten, depth = cfg.json_flatten, cfg.json_flatten_depth

    # Pass 1: discover the union of all keys (schema drift) without keeping any record.
    keys: dict[str, None] = {}
    scan_stats = _Stats()
    record_count = 0

    def _scan_pos(pos: int) -> None:
        pct = min(_SCAN_PROGRESS_SHARE - 1, int(pos * _SCAN_PROGRESS_SHARE // total_bytes))
        progress(pct, t("engine.importer.json_scanning", rows=record_count))

    for rec in _iter_records(file_path, layout, scan_stats, cancel, _scan_pos):
        record_count += 1
        for k in flatten_record(rec, flatten=flatten, max_depth=depth):
            if k not in keys:
                keys[k] = None
    if record_count == 0 or not keys:
        raise JsonImportError(t("engine.importer.json_no_records", name=file_path.name))
    key_list = list(keys)
    headers = _unique_headers(key_list)

    # Pass 2: emit text rows in stable column order.
    row_stats = _Stats()
    emitted = 0

    def _row_pos(pos: int) -> None:
        pct = _SCAN_PROGRESS_SHARE + int(pos * (99 - _SCAN_PROGRESS_SHARE) // total_bytes)
        progress(min(99, pct), t("engine.importer.json_reading", rows=emitted))

    def _rows() -> Iterator[list[str]]:
        nonlocal emitted
        yield headers
        for rec in _iter_records(file_path, layout, row_stats, cancel, _row_pos):
            flat = flatten_record(rec, flatten=flatten, max_depth=depth)
            get = flat.get
            emitted += 1
            yield [_to_text(get(k)) for k in key_list]

    local_diag: list[ImportDiagnostics] = []
    snapshot = importer.import_row_iterator_to_ipc(
        _rows(),
        dataclasses.replace(cfg, has_header=True, skip_rows=0),
        temp_store,
        cancel=cancel,
        progress=progress,
        batch_size=batch_size,
        unparsable_overrides_out=unparsable_overrides_out,
        diagnostics_out=local_diag,
    )
    if diagnostics_out is not None:
        diag = local_diag[-1] if local_diag else ImportDiagnostics()
        diagnostics_out.append(
            dataclasses.replace(diag, skipped_record_count=row_stats.skipped)
        )
    return snapshot
