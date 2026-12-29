"""Surgical quote repair engine for Weg 2 (`strict=True` streaming trigger & span parser).

100% Qt-free internal module used exclusively by `jagged_repair.py` (never touches Gang 1 or
standard Gang 2). Provides:
- Single `csv.reader(..., strict=True)` streaming loop with O(1) RAM line recording and
  Eco-safe byte guards against unclosed quotes (`MAX_RAW_RECORD_BYTES = 256 KB`).
- Unified cold-path span parser (`parse_record_with_spans`) invoked ONLY on `csv.Error` or
  `M != N` records (zero extra allocations on clean `M == N` rows).
- Conservative outer-quote reconstruction (`try_strip_broken_outer_quotes`) with strict
  envelope, mixed-escaping, backslash-dialect, and inverted-quote ambiguity guards.
"""

from __future__ import annotations

import csv
import io
import sys
from collections import deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from csv_editor.engine.importer import RawCsvStreamStats
from csv_editor.engine.sniffer import (
    advance_quote_state,
    iter_csv_rows_explicit_eol,
    parse_csv_record_with_strict_flag,
)
from csv_editor.engine.types import CancelToken, CsvImportConfig, ProgressCallback, noop_progress

MAX_RAW_RECORD_BYTES: int = 256 * 1024
MAX_UNCLOSED_QUOTE_BUFFER_BYTES: int = 4 * 1024 * 1024
_RECORDER_TRIM_INTERVAL: int = 4_096
_SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD: int = 5
_EBCDIC_ENCODINGS: frozenset[str] = frozenset(
    {
        "cp037",
        "cp273",
        "cp424",
        "cp500",
        "cp875",
        "cp1026",
        "cp1140",
        "ibm037",
        "ibm500",
        "ibm1026",
        "ibm1140",
        "ebcdic-cp-be",
        "ebcdic-cp-ch",
        "ebcdic-cp-us",
        "ebcdic-cp-wt",
    }
)

QuoteFlag = Literal["OK", "TRAILING_WS", "UNESCAPED_QUOTE", "UNCLOSED_QUOTE"]


@dataclass(frozen=True, slots=True)
class ParsedFieldSpan:
    """Span metadata for a single field parsed in the cold-path quote analyzer."""

    parsed_value: str
    raw_start: int
    raw_end: int
    was_quoted: bool
    end_was_quoted: bool
    quote_flag: QuoteFlag
    trailing_ws: str = ""


@dataclass(slots=True)
class QuoteStreamStats:
    """Lightweight diagnostics collected during Weg-2 streaming/preview scans."""

    unclosed_quote_detected: bool = False
    suspicious_multiline_count: int = 0
    quote_error_row_count: int = 0


class _UnclosedQuoteGuardError(Exception):
    """Raised internally when a single record exceeds the Eco RAM unclosed-quote byte cap."""


def _is_ascii_compatible_encoding(encoding: str) -> bool:
    norm = encoding.strip().lower().replace("_", "-")
    if norm.startswith(("utf-16", "utf-32", "utf16", "utf32")):
        return False
    if norm.startswith(("iso-2022", "iso2022", "utf-7", "utf7", "hz-gb", "hz")):
        return False
    if norm in _EBCDIC_ENCODINGS:
        return False
    return True


def _strip_record_eol(raw_text: str) -> str:
    if raw_text.endswith("\r\n"):
        return raw_text[:-2]
    if raw_text.endswith("\n") or raw_text.endswith("\r"):
        return raw_text[:-1]
    return raw_text


# ---------------------------------------------------------------------------
# Cold-Path Span Parser
# ---------------------------------------------------------------------------


def parse_record_with_spans(
    raw_record: str,
    delimiter: str,
    quote_char: str | None,
) -> list[ParsedFieldSpan]:
    """Parse ALL fields of `raw_record` preserving exact raw slice bounds & quote diagnostics.

    Always walks the entire record (never aborts after the first defective field) so combined
    rows like `"Cat_Space" ,"Cafe "De Tuin" Amsterdam"` (217) are analyzed completely.
    Preserves trailing whitespace after a closing quote (`TRAILING_WS`, e.g. 207) in
    `parsed_value` so `trim_whitespace=False` matches Gang-2 parity.
    """
    n = len(raw_record)
    if n == 0:
        return []

    if not quote_char:
        spans: list[ParsedFieldSpan] = []
        pos = 0
        while True:
            sep = raw_record.find(delimiter, pos)
            if sep < 0:
                val = raw_record[pos:n]
                spans.append(
                    ParsedFieldSpan(
                        parsed_value=val,
                        raw_start=pos,
                        raw_end=n,
                        was_quoted=False,
                        end_was_quoted=False,
                        quote_flag="OK",
                    )
                )
                break
            val = raw_record[pos:sep]
            spans.append(
                ParsedFieldSpan(
                    parsed_value=val,
                    raw_start=pos,
                    raw_end=sep,
                    was_quoted=False,
                    end_was_quoted=False,
                    quote_flag="OK",
                )
            )
            pos = sep + len(delimiter)
        return spans

    q = quote_char
    d_len = len(delimiter)
    spans = []
    pos = 0
    while True:
        raw_start = pos
        if pos < n and raw_record[pos] == q:
            # Field starts with quote_char
            pos += 1
            buf: list[str] = []
            in_quotes = True
            flag: QuoteFlag = "OK"
            end_was_quoted = False
            trailing_ws = ""

            while pos < n:
                ch = raw_record[pos]
                if in_quotes:
                    if ch == q:
                        if pos + 1 < n and raw_record[pos + 1] == q:
                            # RFC 4180 escaped quote `""`
                            buf.append(q)
                            pos += 2
                            continue
                        # Closing quote candidate: inspect what follows up to delimiter/EOL
                        next_pos = pos + 1
                        if next_pos == n or raw_record.startswith(delimiter, next_pos):
                            in_quotes = False
                            end_was_quoted = True
                            pos = next_pos
                            break
                        # Check if only horizontal whitespace precedes the delimiter / EOL (207)
                        ws_end = next_pos
                        while ws_end < n and raw_record[ws_end] in (" ", "\t"):
                            ws_end += 1
                        if ws_end == n or raw_record.startswith(delimiter, ws_end):
                            trailing_ws = raw_record[next_pos:ws_end]
                            buf.append(trailing_ws)
                            in_quotes = False
                            end_was_quoted = True
                            flag = "TRAILING_WS"
                            pos = ws_end
                            break
                        # Non-whitespace after quote (201-206, 208, 213, 216-218, 114):
                        # Mirror CPython strict=False field splitting: leave quoted state and keep
                        # scanning literally up to the next delimiter while marking UNESCAPED_QUOTE.
                        in_quotes = False
                        flag = "UNESCAPED_QUOTE"
                        pos = next_pos
                        continue
                    buf.append(ch)
                    pos += 1
                else:
                    if raw_record.startswith(delimiter, pos):
                        break
                    buf.append(ch)
                    pos += 1

            raw_end = pos
            if in_quotes:
                flag = "UNCLOSED_QUOTE"
                end_was_quoted = False

            spans.append(
                ParsedFieldSpan(
                    parsed_value="".join(buf),
                    raw_start=raw_start,
                    raw_end=raw_end,
                    was_quoted=True,
                    end_was_quoted=end_was_quoted,
                    quote_flag=flag,
                    trailing_ws=trailing_ws,
                )
            )
        else:
            # Unquoted field: scan literally to next delimiter
            sep = raw_record.find(delimiter, pos)
            if sep < 0:
                raw_end = n
                pos = n
            else:
                raw_end = sep
                pos = sep
            val = raw_record[raw_start:raw_end]
            spans.append(
                ParsedFieldSpan(
                    parsed_value=val,
                    raw_start=raw_start,
                    raw_end=raw_end,
                    was_quoted=False,
                    end_was_quoted=False,
                    quote_flag="OK",
                )
            )

        if pos < n and raw_record.startswith(delimiter, pos):
            pos += d_len
            if pos == n:
                # Trailing empty field after final delimiter
                spans.append(
                    ParsedFieldSpan(
                        parsed_value="",
                        raw_start=n,
                        raw_end=n,
                        was_quoted=False,
                        end_was_quoted=False,
                        quote_flag="OK",
                    )
                )
                break
        else:
            break

    return spans


# ---------------------------------------------------------------------------
# Surgical Outer-Quote Reconstruction (with Strict Ambiguity Guards)
# ---------------------------------------------------------------------------


def _has_inverted_quote_pair(inner: str, quote_char: str) -> bool:
    """Detect inverted naive-unquoted wraps like `"Alpha" vs "Beta"` -> inner `Alpha" vs "Beta`.

    Returns True when the first internal quote closes a word after an alphabetic character
    followed by whitespace (not a digit like `24"`), and a later quote opens after whitespace
    before a word character — indicating the outer quotes belonged to inner quoted words rather
    than a broken RFC-4180 wrapper.
    """
    n = len(inner)
    q_positions = [i for i, ch in enumerate(inner) if ch == quote_char]
    if len(q_positions) < 2:
        return False

    first_q = q_positions[0]
    if first_q == 0 or first_q >= n - 1:
        return False

    # Closing quote after an alphabetic letter (excludes digit measurements like `24"`)
    # followed by whitespace (excludes glued words like `er sagte"Hallo`)
    prev_ch = inner[first_q - 1]
    next_ch = inner[first_q + 1]
    if not (prev_ch.isalpha() and next_ch.isspace()):
        return False

    # Look for a subsequent opening quote preceded by whitespace and followed by a word char
    for q_pos in q_positions[1:]:
        if q_pos > first_q + 1 and q_pos < n - 1:
            if inner[q_pos - 1].isspace() and inner[q_pos + 1].isalnum():
                return True
    return False


def try_strip_broken_outer_quotes(raw_slice: str, quote_char: str | None) -> str | None:
    """Attempt surgical stripping of ONE outer quote pair from a defective raw field/span.

    Returns the reconstructed cell text when unambiguous, or `None` (caller must mark
    `ambiguous`) when any safety guard trips:
    1. Envelope check: `raw_slice` must both start and end with `quote_char` (guards `218`).
    2. Strip exactly one outer pair: `inner = raw_slice[1:-1]`.
    3. Mixed-escaping guard AFTER strip: `q + q in inner` -> ambiguous (allows `206`, guards `216`).
    4. Backslash-dialect guard: `\\ + q in inner` -> ambiguous (guards `114`; legal `118` never
       enters the cold path).
    5. Inverted-quote guard: `"Alpha" vs "Beta"` (`213`) -> ambiguous.
    """
    if not quote_char or len(raw_slice) < 2:
        return None
    q = quote_char
    if not (raw_slice.startswith(q) and raw_slice.endswith(q)):
        return None

    inner = raw_slice[1:-1]
    if (q + q) in inner:
        return None
    if ("\\" + q) in inner:
        return None
    if _has_inverted_quote_pair(inner, q):
        return None
    return inner


def merge_spans_across_newline(
    left_spans: Sequence[ParsedFieldSpan],
    left_raw: str,
    right_spans: Sequence[ParsedFieldSpan],
    right_raw: str,
) -> tuple[list[ParsedFieldSpan], str]:
    """Concatenate two raw records with `\\n` and merge boundary spans at the line break."""
    combined_raw = f"{left_raw}\n{right_raw}"
    shift = len(left_raw) + 1

    if not left_spans:
        shifted_r = [
            ParsedFieldSpan(
                parsed_value=sp.parsed_value,
                raw_start=sp.raw_start + shift,
                raw_end=sp.raw_end + shift,
                was_quoted=sp.was_quoted,
                end_was_quoted=sp.end_was_quoted,
                quote_flag=sp.quote_flag,
                trailing_ws=sp.trailing_ws,
            )
            for sp in right_spans
        ]
        return shifted_r, combined_raw

    if not right_spans:
        return list(left_spans), combined_raw

    out: list[ParsedFieldSpan] = list(left_spans[:-1])
    left = left_spans[-1]
    right = right_spans[0]

    merged_flag: QuoteFlag = "OK"
    if left.quote_flag == "UNCLOSED_QUOTE" or right.quote_flag == "UNCLOSED_QUOTE":
        merged_flag = "UNCLOSED_QUOTE"
    elif left.quote_flag == "UNESCAPED_QUOTE" or right.quote_flag == "UNESCAPED_QUOTE":
        merged_flag = "UNESCAPED_QUOTE"
    elif right.quote_flag != "OK":
        merged_flag = right.quote_flag
    elif left.quote_flag != "OK":
        merged_flag = left.quote_flag

    out.append(
        ParsedFieldSpan(
            parsed_value=f"{left.parsed_value}\n{right.parsed_value}",
            raw_start=left.raw_start,
            raw_end=right.raw_end + shift,
            was_quoted=left.was_quoted,
            end_was_quoted=right.end_was_quoted,
            quote_flag=merged_flag,
            trailing_ws=right.trailing_ws,
        )
    )

    for sp in right_spans[1:]:
        out.append(
            ParsedFieldSpan(
                parsed_value=sp.parsed_value,
                raw_start=sp.raw_start + shift,
                raw_end=sp.raw_end + shift,
                was_quoted=sp.was_quoted,
                end_was_quoted=sp.end_was_quoted,
                quote_flag=sp.quote_flag,
                trailing_ws=sp.trailing_ws,
            )
        )
    return out, combined_raw


def reconstruct_freetext_span(
    raw_fields: Sequence[str],
    start: int,
    end: int,
    *,
    joiner: str,
    quote_char: str | None,
    raw_record: str | None,
    spans: Sequence[ParsedFieldSpan] | None,
    break_positions: frozenset[int] = frozenset(),
) -> tuple[str | None, bool]:
    """Reconstruct a free-text column spanning `raw_fields[start..end]`.

    Returns `(reconstructed_value_or_None_if_ambiguous, used_quote_reconstruction)`.
    Guards `219` (`"Teil A","Teil B"` without quote error): only uses raw-slice outer-quote
    stripping when at least one field in `[start..end]` has `UNESCAPED_QUOTE` OR when the span
    starts quoted (`spans[start].was_quoted`), does NOT end properly quoted
    (`not spans[end].end_was_quoted`), and the raw slice ends with `quote_char` (`209`, `215`).
    """
    if (
        quote_char
        and raw_record is not None
        and spans is not None
        and 0 <= start <= end < len(spans)
    ):
        span_slice = spans[start : end + 1]
        if any(sp.quote_flag == "UNCLOSED_QUOTE" for sp in span_slice):
            return None, True

        has_unescaped = any(sp.quote_flag == "UNESCAPED_QUOTE" for sp in span_slice)
        raw_slice = raw_record[spans[start].raw_start : spans[end].raw_end]
        end_val = spans[end].parsed_value
        # Keep valid closed quotes followed by a digit-measurement token (`10,"Monitor",24"`),
        # while still repairing broken comma-splits ending in text quote (`"Monitor 24", matt"`).
        ends_with_measurement_quote = (
            spans[start].end_was_quoted
            and len(end_val) >= 2
            and end_val[-2].isdigit()
        )
        split_broken_quote = (
            spans[start].was_quoted
            and not spans[end].end_was_quoted
            and raw_slice.endswith(quote_char)
            and not ends_with_measurement_quote
        )
        # Also trigger when excess == 0 on a merged newline break whose boundary span broke
        if has_unescaped or split_broken_quote:
            stripped = try_strip_broken_outer_quotes(raw_slice, quote_char)
            if stripped is None:
                return None, True
            return stripped, True

    if start == end:
        return raw_fields[start], False
    return joiner.join(raw_fields[start : end + 1]), False


def analyze_same_width_quote_record(
    raw_record: str,
    delimiter: str,
    quote_char: str | None,
) -> tuple[Literal["clean", "repaired", "ambiguous"], list[str]]:
    """Analyze a `csv.Error` record with `M == N` via the unified cold-path span parser.

    - Only `TRAILING_WS` (`207`): returns `("clean", parsed_row)` with Gang-2 parity.
    - Any `UNCLOSED_QUOTE`: returns `("ambiguous", parsed_row)`.
    - One or more `UNESCAPED_QUOTE` fields (`205`, `206`, `217`, `213`, `216`, `218`, `114`):
      attempts `try_strip_broken_outer_quotes` on every `UNESCAPED_QUOTE` field while keeping
      `TRAILING_WS` / `OK` fields at their `parsed_value`. If all succeed, returns
      `("repaired", repaired_row)`; otherwise returns `("ambiguous", parsed_row)`.
    """
    spans = parse_record_with_spans(raw_record, delimiter, quote_char)
    parsed_row = [sp.parsed_value for sp in spans]
    if not quote_char:
        return "clean", parsed_row

    if any(sp.quote_flag == "UNCLOSED_QUOTE" for sp in spans):
        return "ambiguous", parsed_row

    unescaped_indices = [i for i, sp in enumerate(spans) if sp.quote_flag == "UNESCAPED_QUOTE"]
    if not unescaped_indices:
        # Pure `TRAILING_WS` (207) or clean -> Gang-2 parity
        return "clean", parsed_row

    repaired_row = list(parsed_row)
    for idx in unescaped_indices:
        sp = spans[idx]
        raw_slice = raw_record[sp.raw_start : sp.raw_end]
        stripped = try_strip_broken_outer_quotes(raw_slice, quote_char)
        if stripped is None:
            return "ambiguous", parsed_row
        repaired_row[idx] = stripped
    return "repaired", repaired_row


# ---------------------------------------------------------------------------
# Single-Reader `strict=True` Streaming Trigger with O(1) RAM Line Recorder
# ---------------------------------------------------------------------------


class _O1LineRecorder:
    """Thin line iterator recording only the active record's raw lines with O(1) RAM bounds."""

    def __init__(
        self,
        line_offset_iter: Iterator[tuple[str, int]],
        *,
        max_raw_bytes: int = MAX_RAW_RECORD_BYTES,
        max_unclosed_bytes: int = MAX_UNCLOSED_QUOTE_BUFFER_BYTES,
    ) -> None:
        self._iter = line_offset_iter
        self._max_raw_bytes = max(1024, int(max_raw_bytes))
        self._max_unclosed_bytes = max(self._max_raw_bytes, int(max_unclosed_bytes))
        self.line_counter: int = 0
        self.current_start_offset: int = -1
        self._rec_lines: list[str] = []
        self._rec_chars: int = 0
        self._rec_raw_capped: bool = False
        self._rec_line_count: int = 0
        self._pending_replay: list[tuple[str, int]] = []
        self._replay_queue: deque[tuple[str, int]] = deque()
        self._last_first_line: str = ""
        self._last_first_line_capped: bool = False

    def reset_for_next_record(self) -> None:
        self.current_start_offset = -1
        if self._rec_lines:
            self._rec_lines.clear()
        if self._pending_replay:
            self._pending_replay.clear()
        self._rec_chars = 0
        self._rec_raw_capped = False
        self._rec_line_count = 0
        self._last_first_line = ""
        self._last_first_line_capped = False

    def current_raw_record(self) -> str | None:
        if self._rec_raw_capped or not self._rec_lines:
            return None
        return _strip_record_eol("".join(self._rec_lines))

    def current_raw_record_clipped(self) -> str:
        if not self._rec_lines:
            return ""
        return _strip_record_eol("".join(self._rec_lines))

    def first_line_for_guard(self) -> tuple[str, bool]:
        return _strip_record_eol(self._last_first_line), self._last_first_line_capped

    @property
    def current_record_line_count(self) -> int:
        return self._rec_line_count

    @property
    def current_record_capped(self) -> bool:
        return self._rec_raw_capped

    def __iter__(self) -> _O1LineRecorder:
        return self

    def __next__(self) -> str:
        if self._replay_queue:
            line, byte_off = self._replay_queue.popleft()
        else:
            line, byte_off = next(self._iter)
        self.line_counter += 1
        if self.current_start_offset < 0:
            self.current_start_offset = byte_off
        self._rec_line_count += 1
        ln_len = len(line)
        self._rec_chars += ln_len
        if self._rec_line_count == 1:
            if ln_len <= self._max_raw_bytes:
                self._last_first_line = line
                self._last_first_line_capped = False
            else:
                self._last_first_line = line[: self._max_raw_bytes]
                self._last_first_line_capped = True
        else:
            self._pending_replay.append((line, byte_off))
        if not self._rec_raw_capped:
            if self._rec_chars <= self._max_raw_bytes:
                self._rec_lines.append(line)
            else:
                remaining = self._max_raw_bytes - (self._rec_chars - ln_len)
                if remaining > 0:
                    self._rec_lines.append(line[:remaining])
                self._rec_raw_capped = True
        if self._rec_chars > self._max_unclosed_bytes and self._rec_line_count > 1:
            # Push all continuation lines (line 2..k, including the triggering line) back so
            # no data rows are dropped and `_source_line` stays strictly aligned.
            if self._pending_replay:
                replayed = len(self._pending_replay)
                self._replay_queue.extendleft(reversed(self._pending_replay))
                self._pending_replay.clear()
                self.line_counter -= replayed
            raise _UnclosedQuoteGuardError("Record exceeded unclosed-quote RAM guard")
        return line


def _iter_binary_lines_with_offsets(
    raw_fh: io.BufferedReader | Any,
    encoding: str,
    *,
    strip_bom: bool,
    total_bytes: int = 0,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> Iterator[tuple[str, int]]:
    """Stream physical lines + exact start byte offsets from a binary file handle in O(N)."""
    byte_pos = 0
    buf = b""
    pos = 0
    search_pos = 0
    first_line = True
    eof = False
    chunk_size = 262_144
    last_pct = -1
    line_num = 0
    max_line_bytes = MAX_UNCLOSED_QUOTE_BUFFER_BYTES * 4

    while True:
        if (line_num & 4095) == 0 and cancel is not None:
            cancel.raise_if_cancelled()

        buf_len = len(buf)
        nl_idx = -1
        if search_pos < buf_len:
            cr_idx = buf.find(b"\r", search_pos)
            lf_idx = buf.find(b"\n", search_pos)
            if cr_idx >= 0 and (lf_idx < 0 or cr_idx < lf_idx):
                if cr_idx + 1 < buf_len:
                    nl_idx = cr_idx + 2 if buf[cr_idx + 1] == 0x0A else cr_idx + 1
                elif eof:
                    nl_idx = cr_idx + 1
                else:
                    # Wait for next chunk to distinguish `\r` from `\r\n`
                    search_pos = cr_idx
            elif lf_idx >= 0:
                nl_idx = lf_idx + 1
            else:
                search_pos = buf_len

        if nl_idx < 0:
            if eof:
                if pos >= buf_len:
                    break
                raw_line = buf[pos:]
                buf = b""
                pos = 0
                search_pos = 0
            else:
                if pos > 0:
                    buf = buf[pos:]
                    search_pos = max(0, search_pos - pos)
                    pos = 0
                if len(buf) >= max_line_bytes:
                    raw_line = buf
                    buf = b""
                    pos = 0
                    search_pos = 0
                else:
                    chunk = raw_fh.read(chunk_size)
                    if not chunk:
                        eof = True
                    else:
                        buf = buf + chunk if buf else chunk
                    continue
        else:
            raw_line = buf[pos:nl_idx]
            pos = nl_idx
            search_pos = nl_idx

        line_start = byte_pos
        byte_pos += len(raw_line)
        line_num += 1
        if total_bytes > 0 and progress is not noop_progress and (line_num & 4095) == 0:
            pct = min(99, int((byte_pos * 100) // total_bytes))
            if pct != last_pct:
                last_pct = pct
                progress(pct, "")

        text = raw_line.decode(encoding, errors="replace")
        if first_line:
            first_line = False
            if strip_bom and text.startswith("\ufeff"):
                text = text[1:]
        if "\x00" in text:
            text = text.replace("\x00", "\ufffd")
        yield text, line_start


def _iter_binary_explicit_eol_records(
    raw_fh: io.BufferedReader | Any,
    encoding: str,
    *,
    delimiter: str,
    quote_char: str | None,
    line_terminator: str,
    strip_bom: bool,
    total_bytes: int = 0,
    max_raw_bytes: int = MAX_RAW_RECORD_BYTES,
    max_unclosed_bytes: int = MAX_UNCLOSED_QUOTE_BUFFER_BYTES,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    on_unclosed_quote: Any = None,
) -> Iterator[tuple[list[str], int, str | None, bool]]:
    """Binary explicit-EOL streaming parser with exact byte offsets, progress & RAM guard."""
    eol_bytes = line_terminator.encode("ascii")
    eol_len = len(eol_bytes)
    chunk_size = 262_144
    max_line_bytes = MAX_UNCLOSED_QUOTE_BUFFER_BYTES * 4
    buf = b""
    pos = 0
    search_pos = 0
    byte_pos = 0
    first_seg = True
    eof = False
    row_count = 0
    last_pct = -1
    pending_parts: list[tuple[str, int]] = []
    pending_chars = 0
    pending_in_quotes = False
    pending_at_start = False
    replay_segs: deque[tuple[str, int]] = deque()

    def _decode_seg(raw_seg: bytes) -> str:
        nonlocal first_seg
        txt = raw_seg.decode(encoding, errors="replace")
        if first_seg:
            first_seg = False
            if strip_bom and txt.startswith("\ufeff"):
                txt = txt[1:]
        if "\x00" in txt:
            txt = txt.replace("\x00", "\ufffd")
        return txt

    def _emit_raw(
        raw_rec: str, start_off: int, *, force_err: bool = False
    ) -> tuple[list[str], int, str | None, bool]:
        nonlocal row_count, last_pct
        row_count += 1
        if total_bytes > 0 and progress is not noop_progress and (row_count & 4095) == 0:
            pct = min(99, int((byte_pos * 100) // total_bytes))
            if pct != last_pct:
                last_pct = pct
                progress(pct, "")
        fields, had_err = parse_csv_record_with_strict_flag(raw_rec, delimiter, quote_char)
        keep_raw: str | None = raw_rec if len(raw_rec) <= max_raw_bytes else None
        return fields, start_off, keep_raw, (had_err or force_err)

    def _next_physical_seg() -> tuple[str, int] | None:
        nonlocal buf, pos, search_pos, byte_pos, eof
        if replay_segs:
            return replay_segs.popleft()
        while True:
            sep = buf.find(eol_bytes, search_pos)
            if sep < 0:
                if eof:
                    if pos >= len(buf):
                        return None
                    raw_seg = buf[pos:]
                    seg_start = byte_pos
                    byte_pos += len(raw_seg)
                    buf = b""
                    pos = 0
                    search_pos = 0
                    return _decode_seg(raw_seg), seg_start
                if pos > 0:
                    buf = buf[pos:]
                    search_pos = max(0, search_pos - pos)
                    pos = 0
                if len(buf) >= max_line_bytes:
                    raw_seg = buf
                    seg_start = byte_pos
                    byte_pos += len(raw_seg)
                    buf = b""
                    pos = 0
                    search_pos = 0
                    return _decode_seg(raw_seg), seg_start
                search_pos = max(0, len(buf) - (eol_len - 1))
                chunk = raw_fh.read(chunk_size)
                if not chunk:
                    eof = True
                else:
                    buf = buf + chunk if buf else chunk
                continue
            raw_seg = buf[pos:sep]
            seg_start = byte_pos
            byte_pos += (sep - pos) + eol_len
            pos = sep + eol_len
            search_pos = pos
            return _decode_seg(raw_seg), seg_start

    while True:
        if (row_count & 4095) == 0 and cancel is not None:
            cancel.raise_if_cancelled()

        nxt = _next_physical_seg()
        if nxt is None:
            break
        seg, seg_start = nxt

        if pending_parts:
            pending_parts.append((seg, seg_start))
            pending_chars += len(seg) + eol_len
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
                    if pending_chars > max_unclosed_bytes:
                        if on_unclosed_quote is not None:
                            on_unclosed_quote()
                        first_text, first_off = pending_parts[0]
                        if len(pending_parts) > 1:
                            replay_segs.extendleft(reversed(pending_parts[1:]))
                        pending_parts.clear()
                        pending_chars = 0
                        pending_in_quotes = False
                        pending_at_start = False
                        yield _emit_raw(first_text, first_off, force_err=True)
                    continue
            full_rec = line_terminator.join(part for part, _ in pending_parts)
            rec_off = pending_parts[0][1]
            pending_parts.clear()
            pending_chars = 0
            yield _emit_raw(full_rec, rec_off)
            continue

        if quote_char is not None and quote_char in seg:
            in_q, at_start = advance_quote_state(
                seg, delimiter, quote_char, False, True, line_terminator=line_terminator
            )
            if in_q:
                pending_parts.append((seg, seg_start))
                pending_chars = len(seg)
                pending_in_quotes = True
                pending_at_start = at_start
                continue
            yield _emit_raw(seg, seg_start)
        else:
            row_count += 1
            if total_bytes > 0 and progress is not noop_progress and (row_count & 4095) == 0:
                pct = min(99, int((byte_pos * 100) // total_bytes))
                if pct != last_pct:
                    last_pct = pct
                    progress(pct, "")
            keep_raw: str | None = seg if len(seg) <= max_raw_bytes else None
            yield ([] if not seg else seg.split(delimiter)), seg_start, keep_raw, False

    if pending_parts:
        is_unclosed = quote_char is not None and pending_in_quotes
        if is_unclosed and on_unclosed_quote is not None:
            on_unclosed_quote()
        full_rec = line_terminator.join(part for part, _ in pending_parts)
        rec_off = pending_parts[0][1]
        pending_parts.clear()
        yield _emit_raw(full_rec, rec_off, force_err=is_unclosed)


def _iter_text_chunks_sanitized(
    text_stream: io.TextIOWrapper,
    strip_bom: bool,
    cancel: CancelToken | None,
) -> Iterator[str]:
    first = True
    while True:
        if cancel is not None:
            cancel.raise_if_cancelled()
        chunk = text_stream.read(262_144)
        if not chunk:
            break
        if first:
            first = False
            if strip_bom and chunk.startswith("\ufeff"):
                chunk = chunk[1:]
        if "\x00" in chunk:
            chunk = chunk.replace("\x00", "\ufffd")
        yield chunk


def _iter_text_lines_no_offsets(
    text_stream: io.TextIOWrapper,
    strip_bom: bool,
    cancel: CancelToken | None,
) -> Iterator[tuple[str, int]]:
    first = True
    line_num = 0
    for line in text_stream:
        if (line_num & 4095) == 0 and cancel is not None:
            cancel.raise_if_cancelled()
        line_num += 1
        if first:
            first = False
            if strip_bom and line.startswith("\ufeff"):
                line = line[1:]
        if "\x00" in line:
            line = line.replace("\x00", "\ufffd")
        yield line, -1


@contextmanager
def open_weg2_strict_csv_records(
    import_cfg: CsvImportConfig,
    *,
    expected_col_count_ref: list[int] | None = None,
    ignore_quotes: bool = False,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    report_progress: bool = False,
    quote_stats: QuoteStreamStats | None = None,
    stream_stats: RawCsvStreamStats | None = None,
    max_raw_record_bytes: int = MAX_RAW_RECORD_BYTES,
    max_unclosed_record_bytes: int = MAX_UNCLOSED_QUOTE_BUFFER_BYTES,
) -> Iterator[Iterator[tuple[list[str], int, str | None, bool]]]:
    """Stream Weg-2 records as `(row, byte_offset, raw_record_or_None, had_quote_error)`.

    - Uses a SINGLE `csv.reader(..., strict=True)` in an outer `while True: try ... except
      csv.Error:` loop so legal multiline quoted fields work across arbitrary boundaries with
      near-zero overhead on clean rows (`raw_record = None`).
    - Populates `raw_record` ONLY on `csv.Error` records or `M != N` rows (when
      `expected_col_count_ref` holds a positive expected width), keeping clean `M == N` rows
      allocation-free.
    - Enforces `max_raw_record_bytes` (256 KB) and `max_unclosed_record_bytes` (Eco RAM guard).
    - Supports `ignore_quotes=True` (`QUOTE_NONE`) and explicit `line_terminator` (`\\r`, etc.).
    """
    csv.field_size_limit(min(sys.maxsize, 2_147_483_647))
    file_path = Path(import_cfg.path)
    total_bytes = file_path.stat().st_size if file_path.is_file() else 0
    norm_enc = import_cfg.encoding.strip().lower().replace("_", "-")
    strip_bom = norm_enc in ("utf-8", "utf8", "utf-8-sig", "utf8-sig")
    eff_quote = None if ignore_quotes else import_cfg.quote_char
    eff_progress = progress if report_progress else noop_progress

    def _note_suspicious_multiline(row: Sequence[str]) -> None:
        if any(
            "\n" in cell and cell.count("\n") >= _SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD
            for cell in row
        ):
            if quote_stats is not None:
                quote_stats.suspicious_multiline_count += 1
            if stream_stats is not None:
                stream_stats.suspicious_multiline_cell_count += 1

    # Explicit line terminator path (`\r`, `\n`, `\r\n`): binary offset parser for ASCII-compat.
    ascii_compat = _is_ascii_compatible_encoding(import_cfg.encoding)
    if import_cfg.line_terminator != "auto":
        with open(file_path, "rb") as raw_fh:
            def _on_unclosed() -> None:
                if quote_stats is not None:
                    quote_stats.unclosed_quote_detected = True
                if stream_stats is not None:
                    stream_stats.unclosed_quote_at_eof = True

            if ascii_compat:
                bin_iter = _iter_binary_explicit_eol_records(
                    raw_fh,
                    import_cfg.encoding,
                    delimiter=import_cfg.delimiter,
                    quote_char=eff_quote,
                    line_terminator=import_cfg.line_terminator,
                    strip_bom=strip_bom,
                    total_bytes=total_bytes,
                    max_raw_bytes=max_raw_record_bytes,
                    max_unclosed_bytes=max_unclosed_record_bytes,
                    cancel=cancel,
                    progress=eff_progress,
                    on_unclosed_quote=_on_unclosed,
                )

                def _explicit_bin_gen() -> Iterator[tuple[list[str], int, str | None, bool]]:
                    for row, start_off, raw_rec, had_err in bin_iter:
                        exp_n = expected_col_count_ref[0] if expected_col_count_ref else 0
                        keep_raw = raw_rec
                        if had_err:
                            if quote_stats is not None:
                                quote_stats.quote_error_row_count += 1
                            if keep_raw is not None:
                                spans = parse_record_with_spans(
                                    keep_raw, import_cfg.delimiter, eff_quote
                                )
                                if any(sp.quote_flag == "UNCLOSED_QUOTE" for sp in spans):
                                    _on_unclosed()
                                parsed_row = [sp.parsed_value for sp in spans]
                                _note_suspicious_multiline(parsed_row)
                                yield parsed_row, start_off, keep_raw, True
                            else:
                                _note_suspicious_multiline(row)
                                yield row, start_off, None, True
                        elif exp_n > 0 and len(row) != exp_n:
                            _note_suspicious_multiline(row)
                            yield row, start_off, keep_raw, False
                        else:
                            _note_suspicious_multiline(row)
                            yield row, start_off, None, False

                yield _explicit_bin_gen()
                return

            text_stream = io.TextIOWrapper(
                raw_fh, encoding=import_cfg.encoding, errors="replace", newline=""
            )
            try:
                raw_iter = iter_csv_rows_explicit_eol(
                    _iter_text_chunks_sanitized(text_stream, strip_bom, cancel),
                    delimiter=import_cfg.delimiter,
                    quote_char=eff_quote,
                    line_terminator=import_cfg.line_terminator,
                    cancel=cancel,
                    on_unclosed_quote=_on_unclosed,
                    yield_raw=True,
                    max_unclosed_bytes=max_unclosed_record_bytes,
                )

                def _explicit_gen() -> Iterator[tuple[list[str], int, str | None, bool]]:
                    for row, raw_rec, had_err in raw_iter:
                        exp_n = expected_col_count_ref[0] if expected_col_count_ref else 0
                        if had_err:
                            if quote_stats is not None:
                                quote_stats.quote_error_row_count += 1
                            if len(raw_rec) <= max_raw_record_bytes:
                                spans = parse_record_with_spans(
                                    raw_rec, import_cfg.delimiter, eff_quote
                                )
                                if any(sp.quote_flag == "UNCLOSED_QUOTE" for sp in spans):
                                    _on_unclosed()
                                parsed_row = [sp.parsed_value for sp in spans]
                                _note_suspicious_multiline(parsed_row)
                                yield parsed_row, -1, raw_rec, True
                            else:
                                _note_suspicious_multiline(row)
                                yield row, -1, None, True
                        elif exp_n > 0 and len(row) != exp_n:
                            _note_suspicious_multiline(row)
                            keep_raw = raw_rec if len(raw_rec) <= max_raw_record_bytes else None
                            yield row, -1, keep_raw, False
                        else:
                            _note_suspicious_multiline(row)
                            yield row, -1, None, False

                yield _explicit_gen()
            finally:
                text_stream.close()
        return

    # Standard auto-EOL path: binary line/offset stream (ASCII-compatible) or TextIOWrapper
    with open(file_path, "rb") as raw_fh:
        text_stream_opt: io.TextIOWrapper | None = None
        try:
            if ascii_compat:
                line_iter = _iter_binary_lines_with_offsets(
                    raw_fh,
                    import_cfg.encoding,
                    strip_bom=strip_bom,
                    total_bytes=total_bytes,
                    cancel=cancel,
                    progress=eff_progress,
                )
            else:
                text_stream_opt = io.TextIOWrapper(
                    raw_fh, encoding=import_cfg.encoding, errors="replace", newline=""
                )
                line_iter = _iter_text_lines_no_offsets(text_stream_opt, strip_bom, cancel)

            recorder = _O1LineRecorder(
                line_iter,
                max_raw_bytes=max_raw_record_bytes,
                max_unclosed_bytes=max_unclosed_record_bytes,
            )

            def _make_reader() -> Any:
                if eff_quote is None:
                    return csv.reader(
                        recorder,
                        delimiter=import_cfg.delimiter,
                        quoting=csv.QUOTE_NONE,
                        strict=False,
                    )
                return csv.reader(
                    recorder,
                    delimiter=import_cfg.delimiter,
                    quotechar=eff_quote,
                    quoting=csv.QUOTE_MINIMAL,
                    strict=True,
                )

            def _strict_gen() -> Iterator[tuple[list[str], int, str | None, bool]]:
                reader = _make_reader()
                records_seen = 0
                while True:
                    recorder.reset_for_next_record()
                    start_line = recorder.line_counter
                    try:
                        row = next(reader)
                    except StopIteration:
                        break
                    except _UnclosedQuoteGuardError:
                        # Eco RAM guard triggered: emit line 1 only and replay continuation lines
                        if quote_stats is not None:
                            quote_stats.unclosed_quote_detected = True
                            quote_stats.quote_error_row_count += 1
                        if stream_stats is not None:
                            stream_stats.unclosed_quote_at_eof = True
                        start_off = recorder.current_start_offset
                        first_raw, first_capped = recorder.first_line_for_guard()
                        spans = parse_record_with_spans(first_raw, import_cfg.delimiter, eff_quote)
                        parsed_row = [sp.parsed_value for sp in spans]
                        raw_for_caller = None if first_capped else first_raw
                        reader = _make_reader()
                        if recorder.line_counter == start_line:
                            break
                        yield parsed_row, start_off, raw_for_caller, True
                        continue
                    except csv.Error as exc:
                        if recorder.line_counter == start_line:
                            # Infinite-loop guard: no line consumed before error
                            break
                        start_off = recorder.current_start_offset
                        if quote_stats is not None:
                            quote_stats.quote_error_row_count += 1
                        if "unexpected end of data" in str(exc).lower():
                            if quote_stats is not None:
                                quote_stats.unclosed_quote_detected = True
                            if stream_stats is not None:
                                stream_stats.unclosed_quote_at_eof = True
                        raw_rec = recorder.current_raw_record()
                        if raw_rec is not None:
                            spans = parse_record_with_spans(
                                raw_rec, import_cfg.delimiter, eff_quote
                            )
                            if any(sp.quote_flag == "UNCLOSED_QUOTE" for sp in spans):
                                if quote_stats is not None:
                                    quote_stats.unclosed_quote_detected = True
                                if stream_stats is not None:
                                    stream_stats.unclosed_quote_at_eof = True
                            parsed_row = [sp.parsed_value for sp in spans]
                            _note_suspicious_multiline(parsed_row)
                            yield parsed_row, start_off, raw_rec, True
                        else:
                            clipped = recorder.current_raw_record_clipped()
                            spans = parse_record_with_spans(
                                clipped, import_cfg.delimiter, eff_quote
                            )
                            parsed_row = [sp.parsed_value for sp in spans]
                            _note_suspicious_multiline(parsed_row)
                            yield parsed_row, start_off, None, True
                        continue

                    records_seen += 1
                    if (records_seen & (_RECORDER_TRIM_INTERVAL - 1)) == 0 and cancel is not None:
                        cancel.raise_if_cancelled()

                    start_off = recorder.current_start_offset
                    if recorder.current_record_line_count > 1:
                        _note_suspicious_multiline(row)

                    exp_n = expected_col_count_ref[0] if expected_col_count_ref else 0
                    if exp_n > 0 and len(row) != exp_n:
                        raw_rec = recorder.current_raw_record()
                        yield row, start_off, raw_rec, False
                    else:
                        # Clean M == N record: raw_record = None (0 extra allocations!)
                        yield row, start_off, None, False

            yield _strict_gen()
        finally:
            if text_stream_opt is not None:
                text_stream_opt.close()
