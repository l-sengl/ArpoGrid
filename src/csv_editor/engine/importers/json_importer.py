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
import re
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal
from itertools import islice
from pathlib import Path
from typing import Any

from csv_editor.engine import importer, sniffer
from csv_editor.engine.importers import unique_headers
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    OVERLAY_PROMOTION_THRESHOLD,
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
MAX_FLATTEN_DEPTH = 128
MAX_RECORD_FIELDS = 16_384
MAX_TOTAL_COLUMNS = 16_384
MAX_NDJSON_LINE_BYTES = 64 * 1024 * 1024
MAX_ROOT_OBJECT_BYTES = 64 * 1024 * 1024
_JSON_DECODE_HANDLER = "csv_editor_json_count_replace"
_json_decode_tls = threading.local()


def _json_decode_error_handler(exc: UnicodeError) -> tuple[str | bytes, int]:
    replacement, next_pos = codecs.replace_errors(exc)
    if isinstance(exc, UnicodeDecodeError):
        counter = getattr(_json_decode_tls, "counter", None)
        if counter is not None:
            counter.decoding_error_count += 1
    return replacement, next_pos


codecs.register_error(_JSON_DECODE_HANDLER, _json_decode_error_handler)
_BOMS: tuple[tuple[bytes, str], ...] = (
    (codecs.BOM_UTF8, "utf-8"),
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


class JsonImportError(ValueError):
    """Raised for syntactically broken, empty or non-tabular JSON files."""


class _JsonIntegerOverflowError(Exception):
    """Internal signal to retry `ijson` with `use_float=False` for >64-bit JSON integers."""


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

    def __init__(self, fh: Any, encoding: str, stats: _Stats | None = None) -> None:
        self._fh = fh
        self._stats = stats
        self._decoder = codecs.getincrementaldecoder(encoding)(
            errors=_JSON_DECODE_HANDLER if stats is not None else "replace"
        )
        self._pending = bytearray()
        self._offset = 0
        self._eof = False

    def readable(self) -> bool:
        return True

    def _refill(self, min_bytes: int) -> None:
        prev = getattr(_json_decode_tls, "counter", None)
        _json_decode_tls.counter = self._stats
        try:
            while (len(self._pending) - self._offset) < min_bytes and not self._eof:
                raw = self._fh.read(_READ_CHUNK)
                text = self._decoder.decode(raw, final=not raw)
                if not raw:
                    self._eof = True
                if text:
                    if "\x00" in text:
                        if self._stats is not None:
                            self._stats.nul_byte_count += text.count("\x00")
                        text = text.replace("\x00", "\ufffd")
                    self._pending.extend(text.encode("utf-8"))
        finally:
            _json_decode_tls.counter = prev

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = _READ_CHUNK
        self._refill(size)
        avail = len(self._pending) - self._offset
        take = min(size, avail)
        out = bytes(self._pending[self._offset : self._offset + take])
        self._offset += take
        if self._offset >= len(self._pending):
            self._pending.clear()
            self._offset = 0
        elif self._offset >= _READ_CHUNK:
            del self._pending[: self._offset]
            self._offset = 0
        return out

    def readinto(self, buffer: Any) -> int:
        mv_dst = memoryview(buffer).cast("B")
        want = len(mv_dst)
        if want == 0:
            return 0
        avail = len(self._pending) - self._offset
        if avail == 0 and not self._eof:
            self._refill(min(want, _READ_CHUNK))
            avail = len(self._pending) - self._offset
        if avail <= 0:
            return 0
        take = min(want, avail)
        with memoryview(self._pending) as mv_src:
            mv_dst[:take] = mv_src[self._offset : self._offset + take]
        self._offset += take
        if self._offset >= len(self._pending):
            self._pending.clear()
            self._offset = 0
        elif self._offset >= _READ_CHUNK:
            del self._pending[: self._offset]
            self._offset = 0
        return take


_NDJSON_DECODER = json.JSONDecoder(strict=False)


def _open_file(path: Path) -> tuple[Any, str]:
    fh = open(path, "rb", buffering=_READ_CHUNK)  # noqa: SIM115 - closed by callers via try/finally
    head = fh.read(4)
    fh.seek(0)
    return fh, _detect_encoding(head)


def _parse_line(text: str) -> Any:
    """Parse one NDJSON line; raises `ValueError` for broken lines."""
    if "\x00" in text:
        text = text.replace("\x00", "\ufffd")
    return _NDJSON_DECODER.decode(text)


# ----------------------------------------------------------------------------
# Layout detection (sniffing)
# ----------------------------------------------------------------------------


@dataclass(slots=True)
class JsonLayout:
    """Detected JSON layout: kind (`ndjson`|`json`), array path and discoverable paths."""

    kind: str
    array_path: str
    available_paths: list[str]


def _read_sample(path: Path) -> tuple[str, bool, bool]:
    """Return (decoded 256 KB sample, was_truncated, had_encoding_replacements)."""
    fh, enc = _open_file(path)
    try:
        raw = fh.read(JSON_SAMPLE_BYTES + 1)
    finally:
        fh.close()
    truncated = len(raw) > JSON_SAMPLE_BYTES
    raw = raw[:JSON_SAMPLE_BYTES]
    sample_stats = _Stats()
    prev = getattr(_json_decode_tls, "counter", None)
    _json_decode_tls.counter = sample_stats
    try:
        dec = codecs.getincrementaldecoder(enc)(errors=_JSON_DECODE_HANDLER)
        text = dec.decode(raw, final=not truncated)
    finally:
        _json_decode_tls.counter = prev
    return text.replace("\x00", "\ufffd"), truncated, sample_stats.decoding_error_count > 0


def _is_ndjson_dict_array(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(x, dict) for x in value)


_TRUNCATED_JSON_TAIL_RE = re.compile(
    r"(?:(?<!\\)(?:\\\\)*\\(?:u[0-9a-fA-F]{0,3})?"
    r"|(?:^|[\s,:\[{])(?:t|tr|tru|f|fa|fal|fals|n|nu|nul|-|-?\d+\.|-?\d+(?:\.\d+)?[eE][+-]?))$"
)


def _starts_as_valid_standard_json(sample: str, truncated: bool) -> bool:
    """Return True if a multi-line sample beginning with `{`/`[` is valid standard JSON."""
    stripped = sample.lstrip("\ufeff \t\r\n")
    if not stripped or stripped[0] not in "[{":
        return False
    if not truncated:
        try:
            _NDJSON_DECODER.decode(stripped)
            return True
        except ValueError:
            return False
    ijson = _require_ijson()
    try:
        for _ in ijson.parse(io.BytesIO(stripped.encode("utf-8")), use_float=True):
            pass
        return True
    except Exception as exc:  # noqa: BLE001
        msg = str(exc).lower()
        if "premature eof" in msg or "incomplete" in msg or "unexpected end" in msg:
            return True
        if (
            "invalid number" in msg
            or "invalid string" in msg
            or "invalid json" in msg
            or "lexical error" in msg
        ):
            m = _TRUNCATED_JSON_TAIL_RE.search(stripped)
            if m is not None:
                trimmed = stripped[: m.start()].rstrip()
                if trimmed and trimmed[0] in "[{":
                    try:
                        for _ in ijson.parse(io.BytesIO(trimmed.encode("utf-8")), use_float=True):
                            pass
                        return True
                    except Exception as exc2:  # noqa: BLE001
                        msg2 = str(exc2).lower()
                        return (
                            "premature eof" in msg2
                            or "incomplete" in msg2
                            or "unexpected end" in msg2
                        )
        return False


def _sample_is_ndjson(sample: str, truncated: bool, path: Path) -> bool:
    lines = [ln for ln in sample.splitlines() if ln.strip()]
    if truncated and len(lines) > 1:
        lines = lines[:-1]  # last line may be cut in the middle
    is_ndjson_ext = path.suffix.lower() in _NDJSON_EXTENSIONS
    if not lines:
        return is_ndjson_ext

    if not is_ndjson_ext:
        first_line = lines[0].lstrip("\ufeff").strip()
        first_parses = False
        if first_line.startswith(("{", "[")):
            try:
                _parse_line(first_line)
                first_parses = True
            except ValueError:
                first_parses = False
        if not first_parses and _starts_as_valid_standard_json(sample, truncated):
            return False

    valid_any = 0
    valid_record_lines = 0
    for idx, raw_line in enumerate(lines):
        line = raw_line.lstrip("\ufeff").strip() if idx == 0 else raw_line.strip()
        if not line.startswith(("{", "[")):
            continue
        try:
            parsed = _parse_line(line)
        except ValueError:
            continue
        valid_any += 1
        if isinstance(parsed, dict) or _is_ndjson_dict_array(parsed):
            valid_record_lines += 1
            if is_ndjson_ext or valid_record_lines >= 2:
                return True
        elif is_ndjson_ext:
            return True

    if is_ndjson_ext:
        return valid_any >= 1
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
    sample, truncated, _had_repl = _read_sample(file_path)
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


def _json_dumps_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        if obj.is_finite():
            if obj == obj.to_integral_value():
                return int(obj)
            return float(obj)
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _insert_unique(out: dict[str, Any], name: str, value: Any) -> None:
    """Store `value` under `name`, disambiguating flatten collisions (e.g. `a.b` vs `a:{b}`)."""
    if name not in out:
        out[name] = value
        return
    n = 2
    candidate = f"{name}_{n}"
    while candidate in out:
        n += 1
        candidate = f"{name}_{n}"
    out[candidate] = value


def flatten_record(
    record: Any, *, flatten: bool = True, max_depth: int = 0, separator: str = "."
) -> dict[str, Any]:
    """Iteratively flatten one record into `{column: leaf}` with depth & collision protection."""
    if not isinstance(record, dict):
        return {"value": record}
    if not flatten:
        return {str(k): v for k, v in record.items()}
    effective_max = (
        min(max_depth, MAX_FLATTEN_DEPTH) if max_depth > 0 else MAX_FLATTEN_DEPTH
    )
    out: dict[str, Any] = {}
    stack: list[tuple[str, Any, int]] = [
        (str(k), sub, 1) for k, sub in reversed(list(record.items()))
    ]
    while stack:
        prefix, value, level = stack.pop()
        if isinstance(value, dict) and value and level < effective_max:
            for key, sub in reversed(list(value.items())):
                name = f"{prefix}{separator}{key}" if prefix else str(key)
                stack.append((name, sub, level + 1))
        else:
            if len(out) >= MAX_RECORD_FIELDS:
                raise JsonImportError(
                    t(
                        "engine.importer.json_invalid_detail",
                        name="",
                        error=f"Record exceeds {MAX_RECORD_FIELDS} flattened fields",
                    )
                )
            _insert_unique(out, prefix, value)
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
        return json.dumps(v, default=_json_dumps_default, **_COMPACT)  # type: ignore[arg-type]
    if isinstance(v, Decimal):
        return str(v)
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return f"{v:.1f}"
    return str(v)


# ----------------------------------------------------------------------------
# Record streams
# ----------------------------------------------------------------------------


class _Stats:
    """Mutable counters shared between the record iterator and the importer."""

    __slots__ = ("skipped", "decoding_error_count", "nul_byte_count")

    def __init__(self) -> None:
        self.skipped = 0
        self.decoding_error_count = 0
        self.nul_byte_count = 0


def _iter_ndjson(
    path: Path, stats: _Stats, cancel: CancelToken | None, position_cb: Any
) -> Iterator[Any]:
    fh, enc = _open_file(path)
    try:
        wrapper = io.TextIOWrapper(
            fh, encoding=enc, errors=_JSON_DECODE_HANDLER, newline=None
        )
        n = 0
        while True:
            if n % _CANCEL_INTERVAL == 0:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                position_cb(fh.tell())
            prev = getattr(_json_decode_tls, "counter", None)
            _json_decode_tls.counter = stats
            try:
                line = wrapper.readline(MAX_NDJSON_LINE_BYTES + 1)
            finally:
                _json_decode_tls.counter = prev
            if not line:
                break
            if len(line) > MAX_NDJSON_LINE_BYTES and not line.endswith(("\n", "\r")):
                raise JsonImportError(
                    t(
                        "engine.importer.json_invalid_detail",
                        name=path.name,
                        error=f"NDJSON line exceeds {MAX_NDJSON_LINE_BYTES // (1024 * 1024)} MiB",
                    )
                )
            n += 1
            if "\x00" in line:
                stats.nul_byte_count += line.count("\x00")
            text = line.strip()
            if not text:
                continue
            try:
                value = _parse_line(text)
            except ValueError:
                stats.skipped += 1
                continue
            if _is_ndjson_dict_array(value):
                yield from value  # a whole record array on a single line
            else:
                yield value
    finally:
        fh.close()


def _iter_json(
    path: Path,
    array_path: str,
    name: str,
    stats: _Stats,
    cancel: CancelToken | None,
    position_cb: Any,
    *,
    use_float: bool = True,
) -> Iterator[Any]:
    ijson = _require_ijson()
    if array_path == JSON_PATH_ROOT_OBJECT:
        file_size = os.path.getsize(path)
        if file_size > MAX_ROOT_OBJECT_BYTES:
            raise JsonImportError(
                t(
                    "engine.importer.json_invalid_detail",
                    name=name,
                    error=f"Root object exceeds {MAX_ROOT_OBJECT_BYTES // (1024 * 1024)} MiB limit",
                )
            )
    fh, enc = _open_file(path)
    try:
        stream = io.BufferedReader(_Utf8Reader(fh, enc, stats=stats), buffer_size=_READ_CHUNK)
        if array_path == JSON_PATH_ROOT_OBJECT:
            prefix = ""
        elif array_path:
            prefix = f"{array_path}.item"
        else:
            prefix = "item"
        try:
            for n, rec in enumerate(ijson.items(stream, prefix, use_float=use_float)):
                if n % _CANCEL_INTERVAL == 0:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    position_cb(fh.tell())
                yield rec
        except ijson.JSONError as exc:
            if use_float and "integer overflow" in str(exc).lower():
                raise _JsonIntegerOverflowError from exc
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
    *,
    use_float: bool = True,
) -> Iterator[Any]:
    if layout.kind == KIND_NDJSON:
        return _iter_ndjson(path, stats, cancel, position_cb)
    return _iter_json(
        path, layout.array_path, path.name, stats, cancel, position_cb, use_float=use_float
    )


# ----------------------------------------------------------------------------
# Preview (sniff)
# ----------------------------------------------------------------------------


def _sample_records(path: Path, layout: JsonLayout, limit: int) -> tuple[list[Any], bool]:
    sample, truncated, had_repl = _read_sample(path)
    if layout.kind == KIND_NDJSON:
        lines = [ln for ln in sample.splitlines() if ln.strip()]
        if truncated and len(lines) > 1:
            lines = lines[:-1]
        records: list[Any] = []
        for idx, ln in enumerate(lines):
            text = ln.lstrip("\ufeff").strip() if idx == 0 else ln.strip()
            try:
                value = _parse_line(text)
            except ValueError:
                continue
            if _is_ndjson_dict_array(value):
                for item in value:
                    records.append(item)
                    if len(records) >= limit:
                        break
            else:
                records.append(value)
            if len(records) >= limit:
                break
        return records, had_repl
    ijson = _require_ijson()
    ap = layout.array_path
    prefix = "" if ap == JSON_PATH_ROOT_OBJECT else (f"{ap}.item" if ap else "item")
    records = []
    raw_bytes = sample.lstrip("\ufeff").encode("utf-8")
    try:
        for rec in islice(ijson.items(io.BytesIO(raw_bytes), prefix, use_float=True), limit):
            records.append(rec)
    except Exception as exc:  # noqa: BLE001 - truncated sample or >64-bit int overflow
        if "integer overflow" in str(exc).lower():
            records = []
            try:
                for rec in islice(
                    ijson.items(io.BytesIO(raw_bytes), prefix, use_float=False), limit
                ):
                    records.append(rec)
            except Exception:  # noqa: BLE001 - truncated sample ends mid-document
                pass
    return records, had_repl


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
    records, had_repl = _sample_records(file_path, layout, preview_limit)

    flat_rows = [flatten_record(r, flatten=flatten, max_depth=depth) for r in records]
    keys: dict[str, None] = {}
    for row in flat_rows:
        for k in row:
            keys.setdefault(k, None)
    headers = unique_headers(list(keys))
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
        had_encoding_replacements=had_repl,
        source_format="json",
        available_json_paths=list(layout.available_paths),
        json_layout=layout.kind,
    )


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
    unparsable_overlay_limit: int = OVERLAY_PROMOTION_THRESHOLD,
    diagnostics_out: list[ImportDiagnostics] | None = None,
) -> TableSnapshot:
    """Single-pass stream a JSON/NDJSON file into 65,536-row Arrow IPC batches via `TempStore`.

    Schema drift (keys appearing in later batches) is handled dynamically via the overhang sidecar
    mechanism in `importer.import_row_iterator_to_ipc()` — no second file pass is required.
    """
    file_path = Path(cfg.path)
    progress(0, t("engine.importer.opening", name=file_path.name))
    layout = detect_layout(file_path, cfg.json_array_path)
    total_bytes = max(1, os.path.getsize(file_path))
    flatten, depth = cfg.json_flatten, cfg.json_flatten_depth

    def _run_single_pass(*, use_float: bool) -> TableSnapshot:
        key_to_idx: dict[str, int] = {}
        ordered_keys: list[str] = []
        row_stats = _Stats()
        emitted = 0

        def _row_pos(pos: int) -> None:
            pct = min(99, int(pos * 99 // total_bytes))
            progress(pct, t("engine.importer.json_reading", rows=emitted))

        def _rows() -> Iterator[list[str]]:
            nonlocal emitted
            for rec in _iter_records(
                file_path, layout, row_stats, cancel, _row_pos, use_float=use_float
            ):
                flat = flatten_record(rec, flatten=flatten, max_depth=depth)
                for k in flat:
                    if k not in key_to_idx:
                        if len(ordered_keys) >= MAX_TOTAL_COLUMNS:
                            raise JsonImportError(
                                t(
                                    "engine.importer.json_invalid_detail",
                                    name=file_path.name,
                                    error=f"Schema exceeds {MAX_TOTAL_COLUMNS} columns",
                                )
                            )
                        key_to_idx[k] = len(ordered_keys)
                        ordered_keys.append(k)
                row = [""] * len(ordered_keys)
                for k, v in flat.items():
                    row[key_to_idx[k]] = _to_text(v)
                emitted += 1
                yield row
            if emitted == 0 or not ordered_keys:
                raise JsonImportError(t("engine.importer.json_no_records", name=file_path.name))

        local_diag: list[ImportDiagnostics] = []
        snapshot = importer.import_row_iterator_to_ipc(
            _rows(),
            dataclasses.replace(cfg, has_header=False, skip_rows=0),
            temp_store,
            consume_header_and_skip=False,
            short_row_fill="",
            cancel=cancel,
            progress=progress,
            batch_size=batch_size,
            unparsable_overrides_out=unparsable_overrides_out,
            unparsable_overlay_limit=unparsable_overlay_limit,
            diagnostics_out=local_diag,
        )
        headers = unique_headers(ordered_keys)
        named_cols = tuple(
            dataclasses.replace(col, name=headers[idx])
            if idx < len(headers)
            else col
            for idx, col in enumerate(snapshot.columns)
        )
        snapshot = dataclasses.replace(snapshot, columns=named_cols)

        if diagnostics_out is not None:
            diag = local_diag[-1] if local_diag else ImportDiagnostics()
            n_cols = len(named_cols)
            diagnostics_out.append(
                dataclasses.replace(
                    diag,
                    header_col_count=n_cols,
                    max_col_count=n_cols,
                    too_long_row_count=0,
                    too_short_row_count=0,
                    skipped_record_count=row_stats.skipped,
                    decoding_error_count=diag.decoding_error_count + row_stats.decoding_error_count,
                    nul_byte_count=diag.nul_byte_count + row_stats.nul_byte_count,
                )
            )
        return snapshot

    try:
        return _run_single_pass(use_float=True)
    except _JsonIntegerOverflowError:
        if unparsable_overrides_out is not None:
            unparsable_overrides_out.clear()
        return _run_single_pass(use_float=False)
