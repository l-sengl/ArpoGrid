"""Streaming XML importer (`.xml`) using constant-memory `iterparse`.

Streams tabular XML files via `xml.etree.ElementTree.iterparse` while immediately clearing and
detaching finished elements so memory usage stays O(tree depth) regardless of file size.

Key features:
- Auto-detection of repeating record-element candidates (e.g. `Export/Item`, `Catalog/Product`)
  over an initial sample, with non-tabular / prose XML detection.
- Optional attribute columns (`@attr`, `child@attr`), nested element path flattening
  (`address/city`), deterministic joining (`; `) of repeated child tags within a record, and
  optional XML namespace stripping (`{http://...}Tag` -> `Tag`).
- Encoding auto-detection (BOM + `<?xml ... encoding="..."?>` + UTF-8 fallback) with
  fault-tolerant `errors="replace"` decoding and NUL stripping.
- Two-pass streaming into 65,536-row Arrow IPC batches via `TempStore` (Pass 1: schema discovery
  for optional tags / schema drift; Pass 2: batch import through the shared row-iterator pipeline).

No PySide6 imports are permitted in this module.
"""

from __future__ import annotations

import codecs
import dataclasses
import io
import os
import re
import threading
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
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

XML_SAMPLE_BYTES = 512 * 1024
_SAMPLE_MAX_ELEMENTS = 4_000
_READ_CHUNK = 256 * 1024
_CANCEL_INTERVAL = 1_024
_END_EVENT_CANCEL_INTERVAL = 4_096
_MAX_PATH_CANDIDATES = 24
_SCAN_PROGRESS_SHARE = 45
_REPEAT_SEP = "; "
MAX_XML_DEPTH = 256
MAX_XML_RECORD_NODES = 100_000
MAX_XML_COLUMNS = 16_384
_XML_DECODE_HANDLER = "csv_editor_xml_count_replace"
_xml_decode_tls = threading.local()


def _xml_decode_error_handler(exc: UnicodeError) -> tuple[str | bytes, int]:
    replacement, next_pos = codecs.replace_errors(exc)
    if isinstance(exc, UnicodeDecodeError):
        reader = getattr(_xml_decode_tls, "reader", None)
        if reader is not None:
            reader.decoding_error_count += 1
            reader.had_replacements = True
    return replacement, next_pos


codecs.register_error(_XML_DECODE_HANDLER, _xml_decode_error_handler)

_BOMS: tuple[tuple[bytes, str], ...] = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)

_XML_DECL_ENCODING_BYTES_RE = re.compile(
    rb"""^\s*<\?xml\b[^>]*?\bencoding\s*=\s*["']([^"']+)["']""",
    re.IGNORECASE,
)
_XML_DECL_RE = re.compile(r"^(\s*<\?xml\b)([^?]*?)(\?>)", re.IGNORECASE)
_XML_ENC_ATTR_RE = re.compile(r"""(\bencoding\s*=\s*)(["'])[^"']*\2""", re.IGNORECASE)


class XmlImportError(ValueError):
    """Raised for malformed, empty, or non-tabular XML files."""


# ----------------------------------------------------------------------------
# Low-level fault-tolerant streaming reader
# ----------------------------------------------------------------------------


def _detect_encoding(head: bytes) -> str:
    for bom, enc in _BOMS:
        if head.startswith(bom):
            return enc
    match = _XML_DECL_ENCODING_BYTES_RE.search(head)
    if match:
        declared = match.group(1).decode("ascii", errors="ignore").strip()
        if declared:
            try:
                codecs.lookup(declared)
                return declared
            except LookupError:
                pass
    return "utf-8"


def _rewrite_xml_decl_to_utf8(text: str) -> str:
    """Rewrite `encoding="..."` in a leading `<?xml ...?>` declaration to UTF-8."""
    match = _XML_DECL_RE.match(text)
    if not match:
        return text
    prefix, attrs, suffix = match.groups()
    new_attrs = _XML_ENC_ATTR_RE.sub(r'\1"utf-8"', attrs, count=1)
    return f"{prefix}{new_attrs}{suffix}{text[match.end():]}"


def _create_safe_xml_parser(file_name: str) -> ET.XMLParser:
    """Create an Expat-backed XMLParser that strictly rejects DTD and entity declarations."""
    parser = ET.XMLParser()
    expat = getattr(parser, "parser", None)
    if expat is not None:
        def _forbid_dtd(*_args: Any) -> None:
            raise XmlImportError(
                t(
                    "engine.importer.xml_invalid_detail",
                    name=file_name,
                    error="DTD and XML entity declarations are forbidden",
                )
            )

        expat.StartDoctypeDeclHandler = _forbid_dtd
        expat.EntityDeclHandler = _forbid_dtd
        expat.UnparsedEntityDeclHandler = _forbid_dtd
        expat.ExternalEntityRefHandler = _forbid_dtd
        expat.NotationDeclHandler = _forbid_dtd
    return parser


class _XmlUtf8Reader(io.RawIOBase):
    """Binary stream producing clean UTF-8 for Expat (BOM stripped, invalid bytes -> U+FFFD)."""

    def __init__(self, fh: Any, encoding: str) -> None:
        self._fh = fh
        self._encoding = encoding
        self._decoder = codecs.getincrementaldecoder(encoding)(errors=_XML_DECODE_HANDLER)
        self._pending = bytearray()
        self._offset = 0
        self._eof = False
        self._first_chunk = True
        self.had_replacements = False
        self.decoding_error_count = 0
        self.nul_byte_count = 0

    def readable(self) -> bool:
        return True

    def _refill(self, min_bytes: int) -> None:
        prev = getattr(_xml_decode_tls, "reader", None)
        _xml_decode_tls.reader = self
        try:
            while (len(self._pending) - self._offset) < min_bytes and not self._eof:
                raw = self._fh.read(_READ_CHUNK)
                text = self._decoder.decode(raw, final=not raw)
                if not raw:
                    self._eof = True
                if text:
                    if self._first_chunk:
                        text = text.lstrip("\ufeff")
                        text = _rewrite_xml_decl_to_utf8(text)
                        self._first_chunk = False
                    if "\x00" in text:
                        self.nul_byte_count += text.count("\x00")
                        text = text.replace("\x00", "")
                    self._pending.extend(text.encode("utf-8"))
        finally:
            _xml_decode_tls.reader = prev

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


def _open_xml_stream(path: Path) -> tuple[Any, _XmlUtf8Reader, io.BufferedReader]:
    fh = open(path, "rb")  # noqa: SIM115 - closed by callers via try/finally
    try:
        head = fh.read(512)
        fh.seek(0)
        enc = _detect_encoding(head)
        reader = _XmlUtf8Reader(fh, enc)
        return fh, reader, io.BufferedReader(reader, buffer_size=_READ_CHUNK)
    except Exception:
        fh.close()
        raise


# ----------------------------------------------------------------------------
# Tag, namespace, and path utilities
# ----------------------------------------------------------------------------


def _format_tag(raw_tag: str, strip_namespaces: bool) -> str:
    if strip_namespaces and raw_tag.startswith("{"):
        end = raw_tag.find("}")
        if end != -1:
            return raw_tag[end + 1 :]
    return raw_tag


def _split_xml_path(path: str) -> list[str]:
    """Split a `/`-separated XML path without splitting inside `{namespace-uri}` braces."""
    parts: list[str] = []
    buf: list[str] = []
    in_brace = False
    for ch in path.strip():
        if ch == "{":
            in_brace = True
            buf.append(ch)
        elif ch == "}":
            in_brace = False
            buf.append(ch)
        elif ch == "/" and not in_brace:
            if buf:
                parts.append("".join(buf))
                buf.clear()
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf))
    return parts


def _normalize_record_path(path: str) -> str:
    return "/".join(_split_xml_path(path))


def _path_matches(path_parts: list[str], target_parts: list[str]) -> bool:
    if not target_parts:
        return False
    if len(target_parts) == 1:
        return path_parts[-1] == target_parts[0]
    return path_parts == target_parts


# ----------------------------------------------------------------------------
# Layout & record-candidate detection (sample scan)
# ----------------------------------------------------------------------------


@dataclass(slots=True)
class XmlLayout:
    """Detected XML record-element path and candidate paths from the initial sample."""

    record_path: str
    available_paths: list[str]
    has_namespaces: bool = False
    had_encoding_replacements: bool = False


@dataclass(slots=True)
class _PathStats:
    path_str: str
    depth: int
    first_order: int
    count: int = 0
    max_siblings: int = 0
    has_children: bool = False
    has_attrs: bool = False
    has_text: bool = False
    has_mixed_content: bool = False
    child_tags: set[str] = field(default_factory=set)
    attr_names: set[str] = field(default_factory=set)


@dataclass(slots=True)
class _OpenNode:
    elem: ET.Element
    tag: str
    path_str: str
    depth: int
    child_counts: Counter[str] = field(default_factory=Counter)
    pending_child: ET.Element | None = None
    has_mixed: bool = False


def _rank_candidates(
    stats: dict[str, _PathStats],
    parent_child_tags: dict[str, set[str]],
) -> list[str]:
    """Rank discovered XML element paths to find the best tabular record candidates."""
    # Tier 1: repeating structured elements (children or attributes, no mixed prose content).
    tier1 = [
        s
        for s in stats.values()
        if s.depth >= 2
        and s.max_siblings >= 2
        and (s.has_children or s.has_attrs)
        and not s.has_mixed_content
    ]
    if tier1:
        tier1_paths = {s.path_str for s in tier1}

        def _has_tier1_ancestor(path_str: str) -> bool:
            parts = _split_xml_path(path_str)
            for i in range(1, len(parts)):
                if "/".join(parts[:i]) in tier1_paths:
                    return True
            return False

        def _tier1_key(s: _PathStats) -> tuple[int, int, int, int, int, int]:
            field_richness = len(s.child_tags) + len(s.attr_names)
            return (
                1 if _has_tier1_ancestor(s.path_str) else 0,
                0 if field_richness >= 2 else 1,
                -s.count,
                -field_richness,
                s.depth,
                s.first_order,
            )

        tier1.sort(key=_tier1_key)
        return [s.path_str for s in tier1[:_MAX_PATH_CANDIDATES]]

    # Tier 2: single structured record inside a homogeneous container (1-row export).
    tier2: list[_PathStats] = []
    for s in stats.values():
        if s.depth < 2 or s.has_mixed_content:
            continue
        field_richness = len(s.child_tags) + len(s.attr_names)
        if field_richness < 2:
            continue
        parts = _split_xml_path(s.path_str)
        parent_path = "/".join(parts[:-1])
        if len(parent_child_tags.get(parent_path, set())) == 1:
            tier2.append(s)
    if tier2:
        tier2.sort(
            key=lambda s: (-(len(s.child_tags) + len(s.attr_names)), s.depth, s.first_order)
        )
        return [s.path_str for s in tier2[:_MAX_PATH_CANDIDATES]]

    # Tier 3: repeating scalar leaf elements (e.g. <Items><Item>A</Item><Item>B</Item></Items>).
    tier3 = [
        s
        for s in stats.values()
        if s.depth >= 2
        and s.max_siblings >= 2
        and s.has_text
        and not s.has_children
        and not s.has_mixed_content
    ]
    if tier3:
        tier3.sort(key=lambda s: (-s.count, s.depth, s.first_order))
        return [s.path_str for s in tier3[:_MAX_PATH_CANDIDATES]]

    return []


def detect_layout(
    path: Path,
    requested_path: str | None = None,
    *,
    strip_namespaces: bool = True,
) -> XmlLayout:
    """Inspect an initial streaming sample of an XML file and detect record-tag candidates."""
    file_path = Path(path)
    try:
        file_size = os.path.getsize(file_path)
    except OSError as exc:
        raise XmlImportError(
            t("engine.importer.xml_invalid_detail", name=file_path.name, error=str(exc))
        ) from exc
    if file_size == 0:
        raise XmlImportError(t("engine.importer.xml_empty", name=file_path.name))

    stats: dict[str, _PathStats] = {}
    parent_child_tags: dict[str, set[str]] = {}
    stack: list[_OpenNode] = []
    path_parts: list[str] = []
    has_namespaces = False
    elements_ended = 0
    order_seq = 0

    fh, reader, stream = _open_xml_stream(file_path)
    try:
        try:
            xml_parser = _create_safe_xml_parser(file_path.name)
            for event, elem in ET.iterparse(stream, events=("start", "end"), parser=xml_parser):
                if event == "start":
                    if len(path_parts) >= MAX_XML_DEPTH:
                        raise XmlImportError(
                            t(
                                "engine.importer.xml_invalid_detail",
                                name=file_path.name,
                                error=f"XML nesting exceeds {MAX_XML_DEPTH} levels",
                            )
                        )
                    if elem.tag.startswith("{") or any(k.startswith("{") for k in elem.attrib):
                        has_namespaces = True
                    tag = _format_tag(elem.tag, strip_namespaces)
                    if stack:
                        parent = stack[-1]
                        if parent.pending_child is not None:
                            if parent.pending_child.tail and parent.pending_child.tail.strip():
                                parent.has_mixed = True
                            parent.pending_child.clear()
                            parent.elem.remove(parent.pending_child)
                            parent.pending_child = None
                        if parent.elem.text and parent.elem.text.strip():
                            parent.has_mixed = True
                        parent.child_counts[tag] += 1
                        parent_child_tags.setdefault(parent.path_str, set()).add(tag)

                    path_parts.append(tag)
                    path_str = "/".join(path_parts)
                    if path_str not in stats:
                        stats[path_str] = _PathStats(
                            path_str=path_str,
                            depth=len(path_parts),
                            first_order=order_seq,
                        )
                        order_seq += 1
                    stack.append(
                        _OpenNode(
                            elem=elem,
                            tag=tag,
                            path_str=path_str,
                            depth=len(path_parts),
                        )
                    )
                else:  # "end"
                    node = stack.pop()
                    if node.pending_child is not None:
                        if node.pending_child.tail and node.pending_child.tail.strip():
                            node.has_mixed = True
                        node.pending_child.clear()
                        node.elem.remove(node.pending_child)
                        node.pending_child = None

                    st = stats[node.path_str]
                    st.count += 1
                    if node.child_counts:
                        st.has_children = True
                        if len(st.child_tags) < 64:
                            st.child_tags.update(node.child_counts.keys())
                    if node.elem.attrib:
                        st.has_attrs = True
                        if len(st.attr_names) < 64:
                            for raw_attr in node.elem.attrib:
                                st.attr_names.add(_format_tag(raw_attr, strip_namespaces))
                    if node.elem.text and node.elem.text.strip():
                        st.has_text = True
                    if node.has_mixed:
                        st.has_mixed_content = True

                    if stack:
                        parent = stack[-1]
                        sib_count = parent.child_counts[node.tag]
                        if sib_count > st.max_siblings:
                            st.max_siblings = sib_count
                        # Keep only the bare element stub so its `.tail` can be inspected once.
                        node.elem.attrib.clear()
                        node.elem.text = None
                        parent.pending_child = node.elem
                    else:
                        node.elem.clear()

                    path_parts.pop()
                    elements_ended += 1
                    if elements_ended >= _SAMPLE_MAX_ELEMENTS and fh.tell() >= XML_SAMPLE_BYTES:
                        break
                    if fh.tell() >= XML_SAMPLE_BYTES * 2:
                        break
        except ET.ParseError as exc:
            if not stats and "no element found" in str(exc).lower():
                raise XmlImportError(
                    t("engine.importer.xml_empty", name=file_path.name)
                ) from exc
            raise XmlImportError(
                t("engine.importer.xml_invalid_detail", name=file_path.name, error=str(exc))
            ) from exc
    finally:
        fh.close()

    if not stats:
        raise XmlImportError(t("engine.importer.xml_empty", name=file_path.name))

    candidates = _rank_candidates(stats, parent_child_tags)
    available = list(candidates)

    if requested_path is not None and requested_path.strip():
        chosen = _normalize_record_path(requested_path)
        if chosen and chosen not in available:
            available.append(chosen)
    elif candidates:
        chosen = candidates[0]
    else:
        raise XmlImportError(t("engine.importer.xml_not_tabular", name=file_path.name))

    return XmlLayout(
        record_path=chosen,
        available_paths=available,
        has_namespaces=has_namespaces,
        had_encoding_replacements=reader.had_replacements,
    )


# ----------------------------------------------------------------------------
# Element flattening
# ----------------------------------------------------------------------------


def _append_part(parts: dict[str, list[str]], key: str, value: str) -> None:
    parts.setdefault(key, []).append(value)


def flatten_element(
    elem: ET.Element,
    *,
    include_attributes: bool = True,
    strip_namespaces: bool = True,
    tag_cache: dict[str, str] | None = None,
) -> dict[str, str]:
    """Iteratively flatten a single XML record element into `{column: text}`.

    Preserves mixed-content `child.tail` text and empty positional slots in repeated sibling tags
    (e.g. `<Tag>a</Tag><Tag/><Tag>b</Tag>` -> `"a; ; b"`).
    """
    parts: dict[str, list[str]] = {}
    # Stack items: ("node", elem, prefix, depth) or ("tail", text_col, tail_str, 0)
    stack: list[tuple[str, Any, str, int]] = [("node", elem, "", 0)]
    visited_nodes = 0
    cache = tag_cache if tag_cache is not None else {}

    def _fmt(raw_tag: str) -> str:
        if not strip_namespaces:
            return raw_tag
        cached = cache.get(raw_tag)
        if cached is not None:
            return cached
        formatted = _format_tag(raw_tag, True)
        if len(cache) < 4096:
            cache[raw_tag] = formatted
        return formatted

    while stack:
        kind, payload, prefix, depth = stack.pop()
        if kind == "tail":
            _append_part(parts, prefix, payload)
            continue

        cur: ET.Element = payload
        visited_nodes += 1
        if visited_nodes > MAX_XML_RECORD_NODES:
            raise XmlImportError(
                t(
                    "engine.importer.xml_invalid_detail",
                    name="",
                    error=f"XML record exceeds {MAX_XML_RECORD_NODES} elements",
                )
            )
        if depth > MAX_XML_DEPTH:
            raise XmlImportError(
                t(
                    "engine.importer.xml_invalid_detail",
                    name="",
                    error=f"XML nesting exceeds {MAX_XML_DEPTH} levels",
                )
            )

        if include_attributes and cur.attrib:
            for raw_attr, val in cur.attrib.items():
                attr_name = _fmt(raw_attr)
                col = f"{prefix}@{attr_name}" if prefix else f"@{attr_name}"
                _append_part(parts, col, val)

        if len(cur):
            text_col = f"{prefix}/#text" if prefix else "#text"
            direct_text = (cur.text or "").strip()
            if direct_text:
                _append_part(parts, text_col, direct_text)
            # Push in reverse order so children & their tails are visited in exact document order
            for child in reversed(cur):
                tail_text = (child.tail or "").strip()
                if tail_text:
                    stack.append(("tail", tail_text, text_col, 0))
                child_tag = _fmt(child.tag)
                child_prefix = f"{prefix}/{child_tag}" if prefix else child_tag
                stack.append(("node", child, child_prefix, depth + 1))
        else:
            text = cur.text or ""
            if prefix:
                if not (include_attributes and cur.attrib) or text.strip():
                    _append_part(parts, prefix, text)
            elif include_attributes and cur.attrib:
                if text.strip():
                    _append_part(parts, "#text", text)
            elif not cur.attrib or text:
                tag_name = _fmt(cur.tag)
                _append_part(parts, tag_name, text)

    out: dict[str, str] = {}
    for key, vals in parts.items():
        if len(vals) == 1:
            out[key] = vals[0]
        elif any(vals):
            out[key] = _REPEAT_SEP.join(vals)
        else:
            out[key] = ""
    return out


# ----------------------------------------------------------------------------
# Streaming record iterator (constant O(depth) memory)
# ----------------------------------------------------------------------------


def _iter_records(
    path: Path,
    record_path: str,
    *,
    strip_namespaces: bool,
    cancel: CancelToken | None,
    position_cb: Any,
    max_bytes: int | None = None,
    reader_stats_out: dict[str, int] | None = None,
) -> Iterator[ET.Element]:
    """Yield each matching record element and immediately clear & detach it afterwards."""
    target_parts = _split_xml_path(record_path)
    if not target_parts:
        return

    fh, reader, stream = _open_xml_stream(path)
    outer_stack: list[ET.Element] = []
    path_parts: list[str] = []
    tag_cache: dict[str, str] = {}
    inside_depth = 0
    record_idx = 0
    ended_idx = 0

    try:
        try:
            xml_parser = _create_safe_xml_parser(path.name)
            for event, elem in ET.iterparse(stream, events=("start", "end"), parser=xml_parser):
                if event == "start":
                    if len(path_parts) + inside_depth >= MAX_XML_DEPTH:
                        raise XmlImportError(
                            t(
                                "engine.importer.xml_invalid_detail",
                                name=path.name,
                                error=f"XML nesting exceeds {MAX_XML_DEPTH} levels",
                            )
                        )
                    if inside_depth > 0:
                        inside_depth += 1
                        continue
                    raw_tag = elem.tag
                    if strip_namespaces:
                        tag = tag_cache.get(raw_tag)
                        if tag is None:
                            tag = _format_tag(raw_tag, True)
                            if len(tag_cache) < 4096:
                                tag_cache[raw_tag] = tag
                    else:
                        tag = raw_tag
                    path_parts.append(tag)
                    if _path_matches(path_parts, target_parts):
                        inside_depth = 1
                    else:
                        outer_stack.append(elem)
                else:  # "end"
                    ended_idx += 1
                    if cancel is not None and (ended_idx & (_END_EVENT_CANCEL_INTERVAL - 1)) == 0:
                        cancel.raise_if_cancelled()

                    if inside_depth > 1:
                        inside_depth -= 1
                        continue

                    if inside_depth == 1:
                        inside_depth = 0
                        path_parts.pop()
                        if record_idx % _CANCEL_INTERVAL == 0:
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            position_cb(fh.tell())
                        record_idx += 1
                        yield elem
                        elem.clear()
                        if outer_stack:
                            outer_stack[-1].remove(elem)
                    else:
                        outer_stack.pop()
                        path_parts.pop()
                        elem.clear()
                        if outer_stack:
                            outer_stack[-1].remove(elem)
                        if (
                            max_bytes is not None
                            and (ended_idx & 255) == 0
                            and fh.tell() >= max_bytes
                        ):
                            break
        except ET.ParseError as exc:
            raise XmlImportError(
                t("engine.importer.xml_invalid_detail", name=path.name, error=str(exc))
            ) from exc
    finally:
        if reader_stats_out is not None:
            reader_stats_out["decoding_error_count"] = reader.decoding_error_count
            reader_stats_out["nul_byte_count"] = reader.nul_byte_count
        fh.close()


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
# Preview (sniff)
# ----------------------------------------------------------------------------


def _sample_flat_records(
    path: Path,
    record_path: str,
    *,
    include_attributes: bool,
    strip_namespaces: bool,
    limit: int,
) -> list[dict[str, str]]:
    """Collect up to `limit` flattened records from the beginning of the XML file."""
    rows: list[dict[str, str]] = []
    gen = _iter_records(
        path,
        record_path,
        strip_namespaces=strip_namespaces,
        cancel=None,
        position_cb=lambda _pos: None,
        max_bytes=XML_SAMPLE_BYTES * 2,
    )
    try:
        for elem in islice(gen, limit):
            rows.append(
                flatten_element(
                    elem,
                    include_attributes=include_attributes,
                    strip_namespaces=strip_namespaces,
                )
            )
    finally:
        close_fn = getattr(gen, "close", None)
        if callable(close_fn):
            close_fn()
    return rows


def sniff_xml(
    path: Path,
    override: CsvImportConfig | None = None,
    preview_limit: int = sniffer.SNIFF_PREVIEW_ROWS,
) -> SniffResult:
    """Build the Import-Wizard preview for an XML file (candidate paths + first 100 rows)."""
    file_path = Path(path)
    include_attributes = override.xml_include_attributes if override is not None else True
    strip_namespaces = override.xml_strip_namespaces if override is not None else True
    requested_path = override.xml_record_path if override is not None else None

    layout = detect_layout(
        file_path,
        requested_path=requested_path,
        strip_namespaces=strip_namespaces,
    )
    flat_rows = _sample_flat_records(
        file_path,
        layout.record_path,
        include_attributes=include_attributes,
        strip_namespaces=strip_namespaces,
        limit=preview_limit,
    )

    keys: dict[str, None] = {}
    for row in flat_rows:
        for k in row:
            keys.setdefault(k, None)
    headers = _unique_headers(list(keys))
    text_rows: list[list[str]] = []
    if headers:
        text_rows.append(headers)
        text_rows.extend([row.get(k, "") for k in keys] for row in flat_rows)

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
        source_format="xml",
        xml_record_path=layout.record_path,
        xml_include_attributes=include_attributes,
        xml_strip_namespaces=strip_namespaces,
    )
    out_headers, preview_rows = sniffer.build_preview_from_rows(
        text_rows, cfg, preview_limit=preview_limit
    )
    return SniffResult(
        detected_config=cfg,
        detected_eol_display="",
        preview_headers=out_headers,
        preview_rows=preview_rows,
        had_encoding_replacements=layout.had_encoding_replacements,
        source_format="xml",
        available_xml_paths=list(layout.available_paths),
    )


# ----------------------------------------------------------------------------
# Import (two-pass streaming into 65,536-row Arrow IPC batches)
# ----------------------------------------------------------------------------


def import_xml_to_ipc(
    cfg: CsvImportConfig,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    batch_size: int = BATCH_SIZE,
    unparsable_overrides_out: dict[str, dict[int, str]] | None = None,
    diagnostics_out: list[ImportDiagnostics] | None = None,
) -> TableSnapshot:
    """Single-pass stream an XML file into 65,536-row Arrow IPC batches inside the `TempStore`.

    Schema drift (optional tags appearing in later batches) is handled dynamically via overhang
    sidecar columns in `importer.import_row_iterator_to_ipc()` — no second XML pass is needed.
    """
    file_path = Path(cfg.path)
    progress(0, t("engine.importer.opening", name=file_path.name))
    include_attributes = cfg.xml_include_attributes
    strip_namespaces = cfg.xml_strip_namespaces
    layout = detect_layout(
        file_path,
        requested_path=cfg.xml_record_path,
        strip_namespaces=strip_namespaces,
    )
    total_bytes = max(1, os.path.getsize(file_path))

    key_to_idx: dict[str, int] = {}
    ordered_keys: list[str] = []
    emitted = 0
    stream_diag: dict[str, int] = {}
    flatten_tag_cache: dict[str, str] = {}

    def _row_pos(pos: int) -> None:
        pct = min(99, int(pos * 99 // total_bytes))
        progress(pct, t("engine.importer.xml_reading", rows=emitted))

    def _rows() -> Iterator[list[str]]:
        nonlocal emitted
        for elem in _iter_records(
            file_path,
            layout.record_path,
            strip_namespaces=strip_namespaces,
            cancel=cancel,
            position_cb=_row_pos,
            reader_stats_out=stream_diag,
        ):
            flat = flatten_element(
                elem,
                include_attributes=include_attributes,
                strip_namespaces=strip_namespaces,
                tag_cache=flatten_tag_cache,
            )
            for k in flat:
                if k not in key_to_idx:
                    if len(ordered_keys) >= MAX_XML_COLUMNS:
                        raise XmlImportError(
                            t(
                                "engine.importer.xml_invalid_detail",
                                name=file_path.name,
                                error=f"XML schema exceeds {MAX_XML_COLUMNS} columns",
                            )
                        )
                    key_to_idx[k] = len(ordered_keys)
                    ordered_keys.append(k)
            row = [""] * len(ordered_keys)
            for k, v in flat.items():
                row[key_to_idx[k]] = v
            emitted += 1
            yield row
        if emitted == 0 or not ordered_keys:
            raise XmlImportError(t("engine.importer.xml_no_records", name=file_path.name))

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
        diagnostics_out=local_diag,
    )
    headers = _unique_headers(ordered_keys)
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
                decoding_error_count=(
                    diag.decoding_error_count + stream_diag.get("decoding_error_count", 0)
                ),
                nul_byte_count=diag.nul_byte_count + stream_diag.get("nul_byte_count", 0),
            )
        )
    return snapshot
