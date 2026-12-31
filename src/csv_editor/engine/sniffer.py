"""Fault-tolerant CSV dialect, encoding, and line-ending sniffer.

Inspects at most the first 256 KB of a CSV file to detect encoding, line endings,
delimiter, and quote character, and produces a 100-row preview for the Import Wizard.
"""

from __future__ import annotations

import codecs
import csv
import io
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal, overload

from charset_normalizer import from_bytes as cn_from_bytes

from csv_editor.engine._giant_cell_guards import build_row_memory_limit_error, utf8_byte_len
from csv_editor.engine.importers import (
    SOURCE_FORMAT_JSON,
    SOURCE_FORMAT_SPREADSHEET,
    SOURCE_FORMAT_XML,
    detect_source_format,
)
from csv_editor.engine.types import (
    CancelToken,
    CsvImportConfig,
    LineTerminatorOption,
    SniffResult,
)
from csv_editor.i18n import t

# Windows-safe CSV field size limit (C long is 32-bit on 64-bit Windows).
csv.field_size_limit(min(sys.maxsize, 2_147_483_647))

SNIFF_SAMPLE_BYTES: int = 256 * 1024
SNIFF_SCORE_ROWS: int = 150
SNIFF_PREVIEW_ROWS: int = 100

CANDIDATE_DELIMITERS: tuple[str, ...] = (";", ",", "\t", "|")
CANDIDATE_QUOTES: tuple[str | None, ...] = ('"', "'", None)

_WESTERN_EXT_RE = re.compile(rb"[\x80-\x9f]")
_WESTERN_CP1252_CANDIDATES = frozenset(
    {
        "cp1252",
        "windows_1252",
        "windows-1252",
        "latin_1",
        "latin-1",
        "iso8859_1",
        "iso-8859-1",
        "iso8859_15",
        "iso-8859-15",
    }
)
_WESTERN_LANGUAGES = frozenset(
    {
        "German",
        "English",
        "French",
        "Spanish",
        "Italian",
        "Dutch",
        "Portuguese",
        "Swedish",
        "Danish",
        "Norwegian",
        "Finnish",
        "Icelandic",
        "Unknown",
    }
)
_DISTINCT_SINGLE_BYTE_ENCODINGS = frozenset(
    {
        "cp1250",
        "cp1251",
        "cp1253",
        "cp1254",
        "cp1255",
        "cp1256",
        "cp1257",
        "cp1258",
        "koi8-r",
        "koi8-u",
        "iso-8859-2",
        "iso-8859-5",
        "iso-8859-7",
        "iso-8859-8",
        "iso-8859-9",
        "mac-cyrillic",
        "mac-greek",
        "mac-turkish",
    }
)


def _normalize_encoding_name(enc: str) -> str:
    lower = enc.strip().lower().replace("_", "-")
    if lower in {"utf8", "utf-8"}:
        return "utf-8"
    if lower in {"utf-8-sig", "utf8-sig"}:
        return "utf-8-sig"
    if lower in {"utf-16-le", "utf16-le", "utf-16le"}:
        return "utf-16-le"
    if lower in {"utf-16-be", "utf16-be", "utf-16be"}:
        return "utf-16-be"
    if lower in {"cp1252", "windows-1252"}:
        return "cp1252"
    return lower


def _detect_bomless_utf16_or_utf32(raw: bytes, *, is_truncated: bool = False) -> str | None:
    """Detect BOM-less UTF-32 / UTF-16 (including pure-ASCII) before UTF-8 decode.

    UTF-8 accepts NUL (0x00) bytes as U+0000, so BOM-less ASCII UTF-16/UTF-32 would
    otherwise decode cleanly as UTF-8 and get corrupted into U+FFFD replacement runs.
    """
    if b"\x00" not in raw:
        return None

    sample = raw[:4096]

    # 1. Check UTF-32-LE / UTF-32-BE first (each ASCII/BMP char has >= 2 zero bytes per 4 bytes)
    n4 = (len(sample) // 4) * 4
    if n4 >= 8 or (n4 == 4 and not is_truncated and len(raw) == 4):
        s4 = sample[:n4]
        quads = n4 // 4
        z0 = s4[0::4].count(0)
        z1 = s4[1::4].count(0)
        z2 = s4[2::4].count(0)
        z3 = s4[3::4].count(0)
        if z2 == quads and z3 == quads and (z1 / quads) >= 0.7 and (z0 / quads) <= 0.1:
            if is_truncated or (len(raw) % 4 == 0):
                try:
                    codecs.getincrementaldecoder("utf-32-le")().decode(
                        raw, final=not is_truncated
                    )
                    return "utf-32-le"
                except UnicodeDecodeError:
                    pass
        if z0 == quads and z1 == quads and (z2 / quads) >= 0.7 and (z3 / quads) <= 0.1:
            if is_truncated or (len(raw) % 4 == 0):
                try:
                    codecs.getincrementaldecoder("utf-32-be")().decode(
                        raw, final=not is_truncated
                    )
                    return "utf-32-be"
                except UnicodeDecodeError:
                    pass

    # 2. Check UTF-16-LE / UTF-16-BE (ASCII/Latin-1 chars have alternating 0x00 bytes)
    n2 = (len(sample) // 2) * 2
    if n2 >= 4:
        s2 = sample[:n2]
        pairs = n2 // 2
        even_zeros = s2[0::2].count(0)
        odd_zeros = s2[1::2].count(0)
        if (odd_zeros / pairs) >= 0.6 and (even_zeros / pairs) <= 0.1:
            if is_truncated or (len(raw) % 2 == 0):
                try:
                    codecs.getincrementaldecoder("utf-16-le")().decode(
                        raw, final=not is_truncated
                    )
                    return "utf-16-le"
                except UnicodeDecodeError:
                    pass
        if (even_zeros / pairs) >= 0.6 and (odd_zeros / pairs) <= 0.1:
            if is_truncated or (len(raw) % 2 == 0):
                try:
                    codecs.getincrementaldecoder("utf-16-be")().decode(
                        raw, final=not is_truncated
                    )
                    return "utf-16-be"
                except UnicodeDecodeError:
                    pass

    return None


def _detect_encoding(raw: bytes, *, is_truncated: bool = False) -> str:
    """Detect encoding using BOM, NUL-byte UTF-16/32 heuristic, UTF-8, and charset-normalizer."""
    if not raw:
        return "utf-8"

    # 1. Explicit BOM checks (longest first where applicable)
    if raw.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    if raw.startswith(codecs.BOM_UTF32_LE):
        return "utf-32-le"
    if raw.startswith(codecs.BOM_UTF32_BE):
        return "utf-32-be"
    if raw.startswith(codecs.BOM_UTF16_LE):
        return "utf-16-le"
    if raw.startswith(codecs.BOM_UTF16_BE):
        return "utf-16-be"

    # 1b. BOM-less UTF-16 / UTF-32 heuristic before UTF-8 (which treats 0x00 as valid U+0000)
    bomless_utf = _detect_bomless_utf16_or_utf32(raw, is_truncated=is_truncated)
    if bomless_utf is not None:
        return bomless_utf

    # 2. Incremental UTF-8 check (final=False only when truncated at the sample boundary)
    try:
        codecs.getincrementaldecoder("utf-8")().decode(raw, final=not is_truncated)
        return "utf-8"
    except UnicodeDecodeError:
        pass

    # 3. Fallback to charset-normalizer without overwriting confident Central/Eastern encodings
    has_western_ext = _WESTERN_EXT_RE.search(raw) is not None
    matches = cn_from_bytes(raw[:65_536])
    best = matches.best()
    if best is None:
        return "cp1252"

    best_norm = _normalize_encoding_name(best.encoding)
    if best_norm in {"utf-16-le", "utf-16-be", "utf-16", "utf-32-le", "utf-32-be", "utf-32"}:
        return best_norm

    if best_norm in _DISTINCT_SINGLE_BYTE_ENCODINGS and (
        best.language != "Unknown" or best.coherence > 0.0
    ):
        # German/Western CP1252 bytes (äöüß€) overlap heavily with CP1250; prefer CP1252 when
        # charset-normalizer picks CP1250 for a Western language or when CP1252 has lower chaos.
        if best_norm == "cp1250":
            cp1252_match = next(
                (m for m in matches if _normalize_encoding_name(m.encoding) == "cp1252"),
                None,
            )
            if cp1252_match is not None and (
                best.language in _WESTERN_LANGUAGES
                or (
                    cp1252_match.chaos <= best.chaos
                    and cp1252_match.coherence >= best.coherence
                )
                or (
                    cp1252_match.chaos < best.chaos
                    and cp1252_match.coherence >= best.coherence - 0.05
                )
            ):
                return "cp1252"
        return best_norm

    if best_norm in _WESTERN_CP1252_CANDIDATES or best.encoding in _WESTERN_CP1252_CANDIDATES:
        return "cp1252"

    if has_western_ext and best.language == "Unknown" and best.coherence == 0.0:
        # Short Western snippets with 0x80-0x9F (e.g. '€') often yield 0-coherence cp775/cp850
        multibyte_prefixes = ("utf", "gb", "big5", "shift_jis", "euc_", "cp932", "cp949")
        if not best.encoding.startswith(multibyte_prefixes):
            return "cp1252"

    return best_norm


def _decode_sample(raw: bytes, encoding: str, is_truncated: bool) -> tuple[str, bool]:
    """Decode raw sample bytes fault-tolerantly, returning (text, had_encoding_replacements)."""
    if not raw:
        return "", False

    norm_enc = _normalize_encoding_name(encoding)
    try:
        decoder = codecs.getincrementaldecoder(norm_enc)(errors="replace")
        text = decoder.decode(raw, final=not is_truncated)
    except LookupError:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        text = decoder.decode(raw, final=not is_truncated)

    # Strip leading BOM character when UTF-8 / UTF-16 / UTF-32 is used
    if text.startswith("\ufeff") and norm_enc in {
        "utf-8",
        "utf-8-sig",
        "utf-16-le",
        "utf-16-be",
        "utf-32-le",
        "utf-32-be",
    }:
        text = text[1:]

    had_replacements = "\ufffd" in text
    if "\x00" in text:
        text = text.replace("\x00", "\ufffd")
    return text, had_replacements


def _detect_eol(text: str, quote_char: str | None = '"') -> tuple[LineTerminatorOption, str]:
    """Detect line endings outside quoted fields."""
    crlf = 0
    lf = 0
    cr = 0
    in_quotes = False
    n = len(text)
    i = 0
    field_boundary_chars = frozenset({";", ",", "\t", "|", "\n", "\r"})

    while i < n:
        ch = text[i]
        if quote_char is not None and ch == quote_char:
            if not in_quotes:
                # Only enter quotes at a field boundary (prevents 24" Monitor from toggling)
                if i == 0 or text[i - 1] in field_boundary_chars:
                    in_quotes = True
            else:
                if i + 1 < n and text[i + 1] == quote_char:
                    i += 2
                    continue
                in_quotes = False
            i += 1
            continue

        if not in_quotes:
            if ch == "\r":
                if i + 1 < n and text[i + 1] == "\n":
                    crlf += 1
                    i += 2
                    continue
                cr += 1
            elif ch == "\n":
                lf += 1
        i += 1

    nonzero = (crlf > 0) + (lf > 0) + (cr > 0)
    if nonzero > 1:
        return "auto", t("engine.sniffer.eol_mixed")
    if crlf > 0:
        return "\r\n", r"CRLF (\r\n)"
    if lf > 0:
        return "\n", r"LF (\n)"
    if cr > 0:
        return "\r", r"CR (\r)"
    return "auto", r"LF (\n)"


def _eol_display_for_option(opt: LineTerminatorOption, detected_display: str) -> str:
    if opt == "\r\n":
        return r"CRLF (\r\n)"
    if opt == "\n":
        return r"LF (\n)"
    if opt == "\r":
        return r"CR (\r)"
    return detected_display


def _parse_csv_record_with_strict_flag(
    record: str,
    delimiter: str,
    quote_char: str | None,
) -> tuple[list[str], bool]:
    """Parse a single CSV record and report whether strict RFC-4180 quoting failed."""
    if not record:
        return [], False
    if quote_char is None or quote_char not in record:
        return record.split(delimiter), False

    fields: list[str] = []
    had_quote_error = False
    n = len(record)
    i = 0
    while True:
        if i < n and record[i] == quote_char:
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                q_pos = record.find(quote_char, i)
                if q_pos == -1:
                    buf.append(record[i:])
                    i = n
                    break
                if q_pos > i:
                    buf.append(record[i:q_pos])
                if q_pos + 1 < n and record[q_pos + 1] == quote_char:
                    buf.append(quote_char)
                    i = q_pos + 2
                    continue
                i = q_pos + 1
                closed = True
                break
            if not closed:
                had_quote_error = True
            if i < n and record[i] != delimiter:
                had_quote_error = True
                next_delim = record.find(delimiter, i)
                if next_delim == -1:
                    buf.append(record[i:])
                    i = n
                else:
                    buf.append(record[i:next_delim])
                    i = next_delim
            fields.append(buf[0] if len(buf) == 1 else "".join(buf))
        else:
            next_delim = record.find(delimiter, i)
            if next_delim == -1:
                field_txt = record[i:]
                if quote_char in field_txt:
                    had_quote_error = True
                fields.append(field_txt)
                break
            field_txt = record[i:next_delim]
            if quote_char in field_txt:
                had_quote_error = True
            fields.append(field_txt)
            i = next_delim

        if i < n and record[i] == delimiter:
            i += 1
            if i == n:
                fields.append("")
                break
        else:
            break
    return fields, had_quote_error


parse_csv_record_with_strict_flag = _parse_csv_record_with_strict_flag


def _parse_csv_record(record: str, delimiter: str, quote_char: str | None) -> list[str]:
    """Parse a single CSV record string into fields (RFC-4180 + fault-tolerant unescaped quotes)."""
    fields, _had_err = _parse_csv_record_with_strict_flag(record, delimiter, quote_char)
    return fields


def advance_quote_state(
    text: str,
    delimiter: str,
    quote_char: str,
    in_quotes: bool = False,
    at_field_start: bool = True,
    *,
    line_terminator: str = "auto",
) -> tuple[bool, bool]:
    """Advance RFC-4180 quote state across `text`, returning `(in_quotes, at_field_start)`."""
    n = len(text)
    if n == 0:
        return in_quotes, at_field_start
    is_auto = line_terminator == "auto"
    eol_len = len(line_terminator) if not is_auto else 0
    i = 0

    while i < n:
        pos = text.find(quote_char, i)
        if in_quotes:
            if pos == -1:
                return True, False
            if pos + 1 < n and text[pos + 1] == quote_char:
                i = pos + 2
                continue
            in_quotes = False
            at_field_start = False
            i = pos + 1
            continue

        if pos == -1:
            last_ch = text[-1]
            if last_ch == delimiter:
                at_field_start = True
            elif is_auto:
                at_field_start = last_ch == "\n" or last_ch == "\r"
            else:
                at_field_start = (
                    eol_len > 0 and (n - i) >= eol_len and text.endswith(line_terminator)
                )
            return False, at_field_start

        if pos == i:
            is_start = at_field_start
        else:
            prev_ch = text[pos - 1]
            if prev_ch == delimiter:
                is_start = True
            elif is_auto:
                is_start = prev_ch == "\n" or prev_ch == "\r"
            else:
                is_start = (
                    eol_len > 0
                    and (pos - i) >= eol_len
                    and text.startswith(line_terminator, pos - eol_len)
                )

        if is_start:
            in_quotes = True
        at_field_start = False
        i = pos + 1

    return in_quotes, at_field_start


def _record_ends_in_quotes(
    record: str,
    delimiter: str,
    quote_char: str,
    *,
    line_terminator: str = "auto",
) -> bool:
    """Return True if `record` ends inside an unclosed quoted field."""
    in_quotes, _ = advance_quote_state(
        record, delimiter, quote_char, line_terminator=line_terminator
    )
    return in_quotes


@overload
def iter_csv_rows_explicit_eol(
    chunks: Iterator[str],
    delimiter: str,
    quote_char: str | None,
    line_terminator: str,
    cancel: CancelToken | None = None,
    *,
    on_unclosed_quote: Callable[[], None] | None = None,
    yield_raw: Literal[False] = False,
    record_char_limit: int | None = None,
) -> Iterator[list[str]]: ...


@overload
def iter_csv_rows_explicit_eol(
    chunks: Iterator[str],
    delimiter: str,
    quote_char: str | None,
    line_terminator: str,
    cancel: CancelToken | None = None,
    *,
    on_unclosed_quote: Callable[[], None] | None = None,
    yield_raw: Literal[True],
    max_unclosed_bytes: int | None = None,
    record_char_limit: int | None = None,
) -> Iterator[tuple[list[str], str, bool]]: ...


def iter_csv_rows_explicit_eol(
    chunks: Iterator[str],
    delimiter: str,
    quote_char: str | None,
    line_terminator: str,
    cancel: CancelToken | None = None,
    *,
    on_unclosed_quote: Callable[[], None] | None = None,
    yield_raw: bool = False,
    max_unclosed_bytes: int | None = None,
    record_char_limit: int | None = None,
) -> Iterator[list[str]] | Iterator[tuple[list[str], str, bool]]:
    """Stream-parse CSV rows splitting strictly on `line_terminator` (e.g. '\\r', '\\n', '\\r\\n').

    Other newline characters (such as '\\n' when `line_terminator == '\\r'`) are preserved
    as literal characters inside cells instead of terminating rows.
    When `yield_raw=True`, yields `(parsed_row, raw_record, had_quote_error)` tuples.
    When `max_unclosed_bytes` is set, flushes unclosed multiline quote buffers exceeding that
    character limit with `force_quote_error=True` to guarantee bounded RAM.
    When `record_char_limit` is set (in UTF-8 bytes), raises `RowMemoryLimitError` before
    unbounded single-row or unclosed-quote accumulation can exhaust RAM.
    """
    buf_parts: list[str] = []
    buf_bytes = 0
    pending_parts: list[str] = []
    pending_bytes = 0
    pending_in_quotes = False
    pending_at_start = False
    row_count = 0
    eol_first = line_terminator[0]
    eol_bytes = utf8_byte_len(line_terminator)
    unclosed_cap = (
        max(1024, int(max_unclosed_bytes)) if max_unclosed_bytes is not None else None
    )

    def _check_record_limit(accum_bytes: int, *, suspected_unclosed: bool) -> None:
        if record_char_limit is not None and accum_bytes > record_char_limit:
            raise build_row_memory_limit_error(
                accum_bytes,
                record_char_limit,
                suspected_unclosed_quote=suspected_unclosed,
            )

    def _emit_record(
        raw_rec: str, *, force_quote_error: bool = False
    ) -> list[str] | tuple[list[str], str, bool]:
        if yield_raw:
            fields, had_err = _parse_csv_record_with_strict_flag(
                raw_rec, delimiter, quote_char
            )
            return fields, raw_rec, (had_err or force_quote_error)
        return _parse_csv_record(raw_rec, delimiter, quote_char)

    for chunk in chunks:
        if cancel is not None:
            cancel.raise_if_cancelled()
        if not chunk:
            continue
        # Only join buffered chunks when the terminator can actually appear
        if not buf_parts and line_terminator not in chunk:
            buf_parts.append(chunk)
            buf_bytes += utf8_byte_len(chunk)
            _check_record_limit(
                buf_bytes + pending_bytes, suspected_unclosed=bool(pending_parts)
            )
            continue
        if (
            buf_parts
            and line_terminator not in chunk
            and not (
                len(line_terminator) == 2
                and buf_parts[-1].endswith(eol_first)
                and chunk.startswith(line_terminator[1])
            )
        ):
            buf_parts.append(chunk)
            buf_bytes += utf8_byte_len(chunk)
            _check_record_limit(
                buf_bytes + pending_bytes, suspected_unclosed=bool(pending_parts)
            )
            continue

        buf = ("".join(buf_parts) + chunk) if buf_parts else chunk
        buf_parts.clear()
        buf_bytes = 0
        if line_terminator not in buf:
            buf_parts.append(buf)
            buf_bytes = utf8_byte_len(buf)
            _check_record_limit(
                buf_bytes + pending_bytes, suspected_unclosed=bool(pending_parts)
            )
            continue

        parts = buf.split(line_terminator)
        rem = parts.pop()
        if rem:
            buf_parts.append(rem)
            buf_bytes = utf8_byte_len(rem)

        seg_queue = list(parts)
        q_idx = 0
        while q_idx < len(seg_queue):
            seg = seg_queue[q_idx]
            q_idx += 1
            if (row_count & 4095) == 0 and cancel is not None:
                cancel.raise_if_cancelled()

            if pending_parts:
                pending_parts.append(seg)
                pending_bytes += utf8_byte_len(seg) + eol_bytes
                _check_record_limit(pending_bytes, suspected_unclosed=True)
                if quote_char is not None:
                    pending_in_quotes, pending_at_start = advance_quote_state(
                        seg,
                        delimiter,
                        quote_char,
                        pending_in_quotes,
                        pending_at_start,
                        line_terminator=line_terminator,
                    )
                    if pending_in_quotes:
                        if unclosed_cap is not None and pending_bytes > unclosed_cap:
                            if on_unclosed_quote is not None:
                                on_unclosed_quote()
                            first_seg = pending_parts[0]
                            if len(pending_parts) > 1:
                                seg_queue[q_idx:q_idx] = pending_parts[1:]
                            pending_parts.clear()
                            pending_bytes = 0
                            pending_in_quotes = False
                            pending_at_start = False
                            row_count += 1
                            yield _emit_record(first_seg, force_quote_error=True)
                        continue
                full_record = line_terminator.join(pending_parts)
                pending_parts.clear()
                pending_bytes = 0
                row_count += 1
                yield _emit_record(full_record)
                continue

            seg_bytes = utf8_byte_len(seg) if record_char_limit is not None else 0
            _check_record_limit(seg_bytes, suspected_unclosed=False)
            if quote_char is not None and quote_char in seg:
                in_q, at_start = advance_quote_state(
                    seg, delimiter, quote_char, False, True, line_terminator=line_terminator
                )
                if in_q:
                    pending_parts.append(seg)
                    pending_bytes = (
                        seg_bytes
                        if record_char_limit is not None
                        else utf8_byte_len(seg)
                    )
                    pending_in_quotes = True
                    pending_at_start = at_start
                    continue
                row_count += 1
                yield _emit_record(seg)
            else:
                row_count += 1
                if yield_raw:
                    yield ([] if not seg else seg.split(delimiter), seg, False)
                else:
                    yield [] if not seg else seg.split(delimiter)

        if buf_bytes > 0:
            _check_record_limit(
                buf_bytes + pending_bytes, suspected_unclosed=bool(pending_parts)
            )

    # Flush remaining tail at EOF
    tail_buf = "".join(buf_parts)
    if pending_parts:
        if tail_buf:
            pending_parts.append(tail_buf)
            pending_bytes += utf8_byte_len(tail_buf) + eol_bytes
            _check_record_limit(pending_bytes, suspected_unclosed=True)
            if quote_char is not None:
                pending_in_quotes, pending_at_start = advance_quote_state(
                    tail_buf,
                    delimiter,
                    quote_char,
                    pending_in_quotes,
                    pending_at_start,
                    line_terminator=line_terminator,
                )
        is_unclosed = quote_char is not None and pending_in_quotes
        if on_unclosed_quote is not None and is_unclosed:
            on_unclosed_quote()
        yield _emit_record(
            line_terminator.join(pending_parts), force_quote_error=is_unclosed
        )
    elif tail_buf:
        if record_char_limit is not None:
            _check_record_limit(utf8_byte_len(tail_buf), suspected_unclosed=False)
        is_unclosed = quote_char is not None and _record_ends_in_quotes(
            tail_buf, delimiter, quote_char, line_terminator=line_terminator
        )
        if on_unclosed_quote is not None and is_unclosed:
            on_unclosed_quote()
        yield _emit_record(tail_buf, force_quote_error=is_unclosed)


def _make_csv_reader(
    text: str,
    delimiter: str,
    quote_char: str | None,
    line_terminator: LineTerminatorOption,
) -> Iterator[list[str]]:
    """Create a fault-tolerant CSV row iterator respecting explicit `line_terminator`."""
    if line_terminator != "auto":
        return iter_csv_rows_explicit_eol(
            iter((text,)),
            delimiter=delimiter,
            quote_char=quote_char,
            line_terminator=line_terminator,
        )
    stream = io.StringIO(text, newline="")
    if quote_char is None:
        return csv.reader(stream, delimiter=delimiter, quoting=csv.QUOTE_NONE, strict=False)
    return csv.reader(
        stream,
        delimiter=delimiter,
        quotechar=quote_char,
        quoting=csv.QUOTE_MINIMAL,
        strict=False,
    )


def _trim_incomplete_last_line(
    text: str,
    is_truncated: bool,
    line_terminator: LineTerminatorOption = "auto",
) -> str:
    """Drop the final potentially truncated line when only a 256 KB prefix was read."""
    if not is_truncated or not text:
        return text
    if line_terminator != "auto":
        cut = text.rfind(line_terminator)
        if cut > 0:
            return text[: cut + len(line_terminator)]
        return text
    # A trailing bare '\r' right at the 256 KB truncation boundary may be half of a split '\r\n'.
    work = text[:-1] if text.endswith("\r") else text
    last_lf = work.rfind("\n")
    last_cr = work.rfind("\r")
    cut = max(last_lf, last_cr)
    if cut > 0:
        return work[: cut + 1]
    return work


def _count_quoted_field_hits(text: str, delimiter: str, quote_char: str) -> int:
    """Count occurrences of fields starting with quote_char right after delimiter or line start."""
    hits = 0
    n = len(text)
    for idx, ch in enumerate(text):
        if ch != quote_char:
            continue
        if idx == 0 or text[idx - 1] in (delimiter, "\n", "\r"):
            # Look ahead briefly for a closing quote before end of sample
            if idx + 1 < n:
                hits += 1
    return hits


def _score_dialect(
    text: str,
    delimiter: str,
    quote_char: str | None,
    line_terminator: LineTerminatorOption,
    skip_rows: int = 0,
) -> float:
    """Score a (delimiter, quote_char) candidate based on column count consistency."""
    try:
        reader = _make_csv_reader(text, delimiter, quote_char, line_terminator)
        rows: list[list[str]] = []
        skipped = 0
        for row in reader:
            if skipped < skip_rows:
                skipped += 1
                continue
            if not row or (len(row) == 1 and row[0] == ""):
                continue
            rows.append(row)
            if len(rows) >= SNIFF_SCORE_ROWS:
                break
    except csv.Error:
        return -1e9

    if not rows:
        return -1e9

    lengths = [len(r) for r in rows]
    counts = Counter(lengths)
    mode_cols, mode_freq = counts.most_common(1)[0]
    consistency = mode_freq / len(lengths)

    if mode_cols < 2:
        # Heavily penalize single-column results (delimiter likely absent)
        return -1000.0 + consistency

    # Mean absolute deviation from mode column count
    mad = sum(abs(length - mode_cols) for length in lengths) / len(lengths)

    # Penalize unclosed-quote runaway cells
    max_cell_len = max((len(cell) for row in rows for cell in row), default=0)
    runaway_penalty = 50.0 if max_cell_len > 16_384 else 0.0

    # Mild bonus for more columns (capped) so true multi-col delimiters beat accidental splits
    col_bonus = min(mode_cols, 40) * 0.4

    # Quote-char preference: reward quotes that actually wrap fields cleanly, else prefer '"'
    quote_bonus = 0.0
    if quote_char is not None:
        hits = _count_quoted_field_hits(text[:16_384], delimiter, quote_char)
        if hits >= 2:
            quote_bonus = 2.0
        elif quote_char == '"':
            quote_bonus = 0.2
        elif quote_char == "'":
            quote_bonus = 0.05
    else:
        quote_bonus = 0.0

    return (consistency * 100.0) - (mad * 15.0) + col_bonus + quote_bonus - runaway_penalty


def _detect_delimiter_and_quote(
    text: str,
    line_terminator: LineTerminatorOption,
    fixed_delimiter: str | None = None,
    fixed_quote: tuple[bool, str | None] = (False, None),
    skip_rows: int = 0,
) -> tuple[str, str | None]:
    """Select the best (delimiter, quote_char) pair over the first 150 rows."""
    delims = (fixed_delimiter,) if fixed_delimiter is not None else CANDIDATE_DELIMITERS
    quotes: tuple[str | None, ...] = (fixed_quote[1],) if fixed_quote[0] else CANDIDATE_QUOTES

    best_score = -1e12
    best_pair: tuple[str, str | None] = (delims[0], quotes[0])

    for delim in delims:
        for quote in quotes:
            score = _score_dialect(text, delim, quote, line_terminator, skip_rows=skip_rows)
            if score > best_score:
                best_score = score
                best_pair = (delim, quote)

    return best_pair


def _build_preview(
    text: str,
    cfg: CsvImportConfig,
    preview_limit: int = SNIFF_PREVIEW_ROWS,
) -> tuple[list[str], list[list[str]]]:
    """Parse header and up to `preview_limit` preview rows using the effective config."""
    if not text:
        return [], []

    reader = _make_csv_reader(text, cfg.delimiter, cfg.quote_char, cfg.line_terminator)
    raw_rows: list[list[str]] = []
    skipped = 0
    target_rows = preview_limit + (1 if cfg.has_header else 0)

    try:
        for row in reader:
            if skipped < cfg.skip_rows:
                skipped += 1
                continue
            raw_rows.append(row)
            if len(raw_rows) >= target_rows:
                break
    except csv.Error:
        pass

    return build_preview_from_rows(raw_rows, cfg, preview_limit=preview_limit)


def build_preview_from_rows(
    raw_rows: list[list[str]],
    cfg: CsvImportConfig,
    preview_limit: int = SNIFF_PREVIEW_ROWS,
) -> tuple[list[str], list[list[str]]]:
    """Build (headers, preview_rows) from already-skipped raw rows (shared by all formats)."""
    if not raw_rows:
        return [], []

    if cfg.has_header:
        header_row = raw_rows[0]
        data_rows = raw_rows[1 : preview_limit + 1]
    else:
        header_row = []
        data_rows = raw_rows[:preview_limit]

    max_cols = max(
        [len(header_row), *(len(r) for r in data_rows)],
        default=0,
    )
    if max_cols == 0:
        return [], []

    col_prefix = t("common.column_prefix")
    if cfg.has_header:
        headers: list[str] = []
        for idx in range(max_cols):
            val = header_row[idx].strip() if idx < len(header_row) else ""
            headers.append(val if val else f"{col_prefix}_{idx + 1}")
    else:
        headers = [f"{col_prefix}_{idx + 1}" for idx in range(max_cols)]

    preview_rows: list[list[str]] = []
    for row in data_rows:
        if len(row) < max_cols:
            padded = row + [""] * (max_cols - len(row))
        elif len(row) > max_cols:
            padded = row[:max_cols]
        else:
            padded = list(row)
        if cfg.trim_whitespace:
            padded = [cell.strip() for cell in padded]
        preview_rows.append(padded)

    # Apply optional per-column date / numeric normalization to the preview rows
    if preview_rows and cfg.column_types:
        import polars as pl

        from csv_editor.engine.dates import (
            convert_series_date_format,
            import_column_type_to_date_mode,
        )
        from csv_editor.engine.numbers import (
            detect_column_decimal_separator,
            parse_int_scalar,
            parse_number_scalar,
        )

        for col_idx, col_type in cfg.column_types.items():
            if not (0 <= col_idx < max_cols):
                continue
            if col_type == "integer":
                eff_sep = detect_column_decimal_separator(
                    [r[col_idx] for r in preview_rows], "auto"
                )
                for row_i in range(len(preview_rows)):
                    raw_cell = preview_rows[row_i][col_idx]
                    if not raw_cell.strip():
                        preview_rows[row_i][col_idx] = ""
                        continue
                    iv = parse_int_scalar(raw_cell, decimal_separator=eff_sep)
                    preview_rows[row_i][col_idx] = raw_cell if iv is None else str(iv)
                continue
            if col_type in ("number", "float"):
                eff_sep = detect_column_decimal_separator(
                    [r[col_idx] for r in preview_rows], "auto"
                )
                for row_i in range(len(preview_rows)):
                    raw_cell = preview_rows[row_i][col_idx]
                    if not raw_cell.strip():
                        preview_rows[row_i][col_idx] = ""
                        continue
                    nv = parse_number_scalar(raw_cell, decimal_separator=eff_sep)
                    if nv is None:
                        preview_rows[row_i][col_idx] = raw_cell
                    elif col_type == "float":
                        preview_rows[row_i][col_idx] = str(float(nv))
                    else:
                        preview_rows[row_i][col_idx] = str(nv)
                continue
            date_mode = import_column_type_to_date_mode(col_type)
            if date_mode is None:
                continue
            col_vals = [r[col_idx] for r in preview_rows]
            converted, _ = convert_series_date_format(
                pl.Series("_p", col_vals, dtype=pl.String),
                source_mode=date_mode,
                target_format=cfg.import_date_target_format,
                keep_unparsed=True,
            )
            for row_i, new_val in enumerate(converted.to_list()):
                preview_rows[row_i][col_idx] = "" if new_val is None else str(new_val)

    return headers, preview_rows


def sniff_csv(
    path: Path,
    override: CsvImportConfig | None = None,
    sample_bytes: int = SNIFF_SAMPLE_BYTES,
    preview_limit: int = SNIFF_PREVIEW_ROWS,
    *,
    raw_sample: tuple[bytes, int] | None = None,
) -> SniffResult:
    """Auto-detect encoding, EOL, delimiter, and quote char on the first 256 KB.

    Any parameter supplied via `override` takes precedence over auto-detection.
    """
    file_path = Path(path)
    source_kind = detect_source_format(
        file_path, override.source_format if override is not None else "auto"
    )
    if source_kind == SOURCE_FORMAT_JSON:
        from csv_editor.engine.importers import json_importer

        return json_importer.sniff_json(file_path, override, preview_limit=preview_limit)
    if source_kind == SOURCE_FORMAT_XML:
        from csv_editor.engine.importers import xml_importer

        return xml_importer.sniff_xml(file_path, override, preview_limit=preview_limit)
    if source_kind == SOURCE_FORMAT_SPREADSHEET:
        from csv_editor.engine.importers import spreadsheet

        return spreadsheet.sniff_spreadsheet(file_path, override, preview_limit=preview_limit)

    if raw_sample is not None:
        raw, file_size = raw_sample
    else:
        with open(file_path, "rb") as f:
            raw = f.read(sample_bytes)
        file_size = file_path.stat().st_size
    is_truncated = file_size > len(raw)

    # 1. Encoding
    if override is not None and override.encoding and override.encoding.lower() != "auto":
        encoding = _normalize_encoding_name(override.encoding)
    else:
        encoding = _detect_encoding(raw, is_truncated=is_truncated)

    decoded_text, had_replacements = _decode_sample(raw, encoding, is_truncated=is_truncated)
    trim_eol: LineTerminatorOption = override.line_terminator if override is not None else "auto"
    scoring_text = _trim_incomplete_last_line(
        decoded_text, is_truncated=is_truncated, line_terminator=trim_eol
    )

    # 2. EOL detection (quote-aware)
    eol_quote = override.quote_char if override is not None else '"'
    detected_eol_opt, detected_eol_display = _detect_eol(scoring_text, quote_char=eol_quote)

    if override is not None:
        effective_eol: LineTerminatorOption = override.line_terminator
    else:
        effective_eol = detected_eol_opt

    # 3. Delimiter & Quote-Char
    skip_rows = override.skip_rows if override is not None else 0
    if override is not None:
        fixed_delim = (
            override.delimiter
            if override.delimiter and override.delimiter.lower() != "auto"
            else None
        )
        delimiter, quote_char = _detect_delimiter_and_quote(
            scoring_text,
            line_terminator=effective_eol,
            fixed_delimiter=fixed_delim,
            fixed_quote=(True, override.quote_char),
            skip_rows=skip_rows,
        )
        has_header = override.has_header
        all_as_text = override.all_as_text
    else:
        delimiter, quote_char = _detect_delimiter_and_quote(
            scoring_text,
            line_terminator=effective_eol,
            skip_rows=skip_rows,
        )
        # Re-check EOL with the detected quote char in case quote_char wasn't '"'
        if quote_char != '"':
            detected_eol_opt, detected_eol_display = _detect_eol(
                scoring_text, quote_char=quote_char
            )
            effective_eol = detected_eol_opt
        has_header = True
        all_as_text = True

    effective_cfg = CsvImportConfig(
        path=file_path,
        encoding=encoding,
        delimiter=delimiter,
        quote_char=quote_char,
        line_terminator=effective_eol,
        has_header=has_header,
        skip_rows=skip_rows,
        all_as_text=all_as_text,
        column_types=dict(override.column_types) if override is not None else {},
        import_date_target_format=(
            override.import_date_target_format if override is not None else "YYYY-MM-DD"
        ),
        trim_whitespace=override.trim_whitespace if override is not None else False,
    )

    preview_headers, preview_rows = _build_preview(
        scoring_text,
        effective_cfg,
        preview_limit=preview_limit,
    )

    return SniffResult(
        detected_config=effective_cfg,
        detected_eol_display=_eol_display_for_option(
            detected_eol_opt if override is None else effective_eol,
            detected_eol_display,
        ),
        preview_headers=preview_headers,
        preview_rows=preview_rows,
        had_encoding_replacements=had_replacements,
    )
