"""Phase 53c internal guards, diagnostics, and truncation helpers for giant cells/rows.

NOTE:
Zero PySide6 imports permitted. All disk IPC operations go exclusively through `TempStore`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Literal

import polars as pl
import psutil
import pyarrow as pa

from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import OS_RAM_RESERVE_BYTES, TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    OVERSIZED_CELL_DIAGNOSTIC_CHARS,
    SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD,
    CancelToken,
    ColumnRef,
    InsufficientMemoryError,
    LineTerminatorOption,
    ProgressCallback,
    RowMemoryLimitError,
    TableSnapshot,
    noop_progress,
)
from csv_editor.i18n import t

BYTES_PER_MIB: int = 1024 * 1024

# Minimum file size before running the 4-MiB-chunk C-byte quote parity pre-scan before Polars.
POLARS_PRESCAN_MIN_BYTES: int = 64 * BYTES_PER_MIB
POLARS_PRESCAN_CHUNK_BYTES: int = 4 * BYTES_PER_MIB
POLARS_PRESCAN_HEADROOM_DIVISOR: int = 12

# Measured Phase 53b peak factors on clean large UTF-8 CSVs (~2.6x typed, ~3.0x all_as_text).
# Keep Polars Multi-Core well within usable RAM headroom above the 512 MiB OS reserve and route
# larger files seamlessly to PyArrow C++ streaming (constant O(1) memory, zero Rust OOM risk).
POLARS_MAX_FILE_HEADROOM_RATIO_TYPED: float = 0.30
POLARS_MAX_FILE_HEADROOM_RATIO_TEXT: float = 0.22
POLARS_SMALL_FILE_FLOOR_BYTES: int = 16 * BYTES_PER_MIB

# Measured Phase 53a peak copy factors (Delta Peak-RSS / batch or cell size).
GANG2_IMPORT_COPY_FACTOR: float = 6.5
SORT_PREFLIGHT_COPY_FACTOR: float = 3.5
EXPORT_PREFLIGHT_COPY_FACTOR: float = 4.5
PREFLIGHT_HEADROOM_RATIO: float = 0.85

# Bounds for Gang-2 streaming single-record byte guard.
GANG2_LOW_RAM_BUDGET_RATIO: float = 0.15
GANG2_MIN_RECORD_LIMIT_BYTES: int = 64 * 1024
GANG2_MAX_RECORD_LIMIT_BYTES: int = 1_500_000_000
# Backwards-compatible aliases kept for internal callers/tests.
GANG2_MIN_RECORD_LIMIT_CHARS: int = GANG2_MIN_RECORD_LIMIT_BYTES
GANG2_MAX_RECORD_LIMIT_CHARS: int = GANG2_MAX_RECORD_LIMIT_BYTES

# Tiny trivial-batch floor so normal small CSVs (< 1 MiB/batch) are not blocked if
# available RAM momentarily dips to <= OS reserve; all >= 1 MiB batches are checked.
PREFLIGHT_MIN_BATCH_BYTES: int = 1 * BYTES_PER_MIB


def utf8_byte_len(text: str) -> int:
    """Return exact UTF-8 byte length of ``text`` (O(1) zero-alloc fast path for ASCII)."""
    if not text:
        return 0
    if text.isascii():
        return len(text)
    return len(text.encode("utf-8"))


def available_ram_headroom_bytes(available_bytes: int | None = None) -> int:
    """Return usable RAM above the 512 MiB OS reserve."""
    if available_bytes is not None:
        avail = max(0, int(available_bytes))
    else:
        try:
            avail = int(psutil.virtual_memory().available)
        except (psutil.Error, OSError):
            avail = 2 * 1024 * BYTES_PER_MIB
    return max(0, avail - OS_RAM_RESERVE_BYTES)


def compute_polars_max_file_bytes(
    *,
    all_as_text: bool,
    available_bytes: int | None = None,
    small_file_floor: int = POLARS_SMALL_FILE_FLOOR_BYTES,
) -> int:
    """Return max CSV byte size eligible for Polars Multi-Core before switching to PyArrow.

    Anchored on Phase 53b peak-RSS measurements (~2.6x typed, ~3.0x all_as_text) against
    usable RAM headroom above the 512 MiB OS reserve.
    """
    headroom = available_ram_headroom_bytes(available_bytes)
    ratio = (
        POLARS_MAX_FILE_HEADROOM_RATIO_TEXT
        if all_as_text
        else POLARS_MAX_FILE_HEADROOM_RATIO_TYPED
    )
    return max(max(0, int(small_file_floor)), int(headroom * ratio))


def prescan_utf8_quote_safety(
    file_path: Path,
    quote_char: str | None,
    total_bytes: int,
    *,
    cancel: CancelToken | None = None,
    available_bytes: int | None = None,
    min_file_bytes: int | None = None,
) -> tuple[bool, str | None]:
    """Fast O(1)-RAM C-byte parity pre-scan before Polars on large UTF-8 files.

    Runs only when ``total_bytes > max(64 MiB, headroom // 12)`` (or explicit
    ``min_file_bytes``). Because ``"`` (0x22) never appears as a UTF-8 continuation byte,
    counting raw quote bytes in 4-MiB chunks runs at memory speed (~3-6 GB/s) with
    < 4 MiB RAM and 0% false positives against Polars' strict RFC-4180 parser:
    - Any file with an odd total quote count cannot be parsed by Polars without error.
    - A full 4-MiB chunk containing zero quote bytes while inside an odd quote parity
      proves an open quote spanning >= 4 MiB.
    - A full 4-MiB chunk containing neither ``\\n`` nor ``\\r`` proves a >= 4 MiB single line.
    """
    headroom = available_ram_headroom_bytes(available_bytes)
    threshold = (
        max(0, int(min_file_bytes))
        if min_file_bytes is not None
        else max(POLARS_PRESCAN_MIN_BYTES, headroom // POLARS_PRESCAN_HEADROOM_DIVISOR)
    )
    if total_bytes <= threshold:
        return True, None

    q_byte: bytes | None = None
    if quote_char is not None and len(quote_char) == 1 and quote_char.isascii():
        q_byte = quote_char.encode("ascii")

    parity = 0
    open_quote_pos: int | None = None
    last_eol_pos: int = -1
    file_offset = 0
    try:
        with open(file_path, "rb", buffering=0) as fh:
            while True:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                chunk = fh.read(POLARS_PRESCAN_CHUNK_BYTES)
                if not chunk:
                    break
                chunk_len = len(chunk)
                first_lf = chunk.find(b"\n")
                first_cr = chunk.find(b"\r")
                if first_lf == -1 and first_cr == -1:
                    if (file_offset + chunk_len - last_eol_pos) >= POLARS_PRESCAN_CHUNK_BYTES:
                        return False, "giant_line_4mb"
                else:
                    if first_lf == -1:
                        first_eol = first_cr
                    elif first_cr == -1:
                        first_eol = first_lf
                    else:
                        first_eol = min(first_lf, first_cr)
                    if (file_offset + first_eol - last_eol_pos) >= POLARS_PRESCAN_CHUNK_BYTES:
                        return False, "giant_line_4mb"
                    last_eol_pos = file_offset + max(chunk.rfind(b"\n"), chunk.rfind(b"\r"))
                if q_byte is not None:
                    q_count = chunk.count(q_byte)
                    if parity == 1:
                        assert open_quote_pos is not None
                        if q_count == 0:
                            if (file_offset + chunk_len - open_quote_pos) >= (
                                POLARS_PRESCAN_CHUNK_BYTES
                            ):
                                return False, "open_quote_span_4mb"
                        else:
                            first_q = chunk.find(q_byte)
                            if (file_offset + first_q - open_quote_pos) >= (
                                POLARS_PRESCAN_CHUNK_BYTES
                            ):
                                return False, "open_quote_span_4mb"
                            parity = (parity + q_count) & 1
                            open_quote_pos = (
                                file_offset + chunk.rfind(q_byte) if parity == 1 else None
                            )
                    elif q_count & 1:
                        parity = 1
                        open_quote_pos = file_offset + chunk.rfind(q_byte)
                file_offset += chunk_len
    except OSError:
        return False, "os_error"

    if q_byte is not None and parity == 1:
        return False, "odd_quote_count"
    return True, None


def compute_gang2_record_byte_limit(*, available_bytes: int | None = None) -> int:
    """Compute safe max accumulated UTF-8 bytes for a single streaming CSV record in Gang 2.

    Monotonically scales with available RAM:
    - Above the OS reserve (``headroom >= 0.15 * avail``): ``headroom / 6.5``, guaranteeing
      estimated peak RAM (``× 6.5``) never exceeds usable headroom.
    - Under severe RAM pressure (e.g. ``128..512 MiB`` free): bounded to
      ``(0.15 * avail) / 6.5``, leaving 85 % of remaining RAM untouched for the OS.
    """
    if available_bytes is not None:
        avail = max(0, int(available_bytes))
    else:
        try:
            avail = int(psutil.virtual_memory().available)
        except (psutil.Error, OSError):
            avail = 2 * 1024 * BYTES_PER_MIB
    headroom = available_ram_headroom_bytes(avail)
    effective_budget = max(headroom, int(avail * GANG2_LOW_RAM_BUDGET_RATIO))
    dynamic_limit = int(effective_budget / GANG2_IMPORT_COPY_FACTOR)
    return max(
        GANG2_MIN_RECORD_LIMIT_BYTES,
        min(dynamic_limit, GANG2_MAX_RECORD_LIMIT_BYTES),
    )


def compute_gang2_record_char_limit(*, available_bytes: int | None = None) -> int:
    """Backwards-compatible alias for `compute_gang2_record_byte_limit` (returns UTF-8 bytes)."""
    return compute_gang2_record_byte_limit(available_bytes=available_bytes)


def build_row_memory_limit_error(
    accumulated_bytes: int,
    limit_bytes: int,
    *,
    suspected_unclosed_quote: bool,
) -> RowMemoryLimitError:
    """Construct a localized `RowMemoryLimitError` for Gang-2 streaming guard aborts."""
    accum_mb = max(1, int(round(accumulated_bytes / BYTES_PER_MIB)))
    limit_mb = max(1, int(round(limit_bytes / BYTES_PER_MIB)))
    if suspected_unclosed_quote:
        msg = t("engine.memory.row_limit_unclosed_quote", size_mb=accum_mb, limit_mb=limit_mb)
    else:
        msg = t("engine.memory.row_limit_exceeded", size_mb=accum_mb, limit_mb=limit_mb)
    return RowMemoryLimitError(
        msg,
        accumulated_bytes=accumulated_bytes,
        limit_bytes=limit_bytes,
        suspected_unclosed_quote=suspected_unclosed_quote,
    )


def check_operation_memory_preflight(
    operation: Literal["sort", "export"],
    max_batch_bytes: int,
    *,
    available_bytes: int | None = None,
) -> None:
    """Check whether Sort or Export peak RAM on the largest 65k batch fits usable headroom."""
    if max_batch_bytes < PREFLIGHT_MIN_BATCH_BYTES:
        return
    headroom = available_ram_headroom_bytes(available_bytes)
    factor = SORT_PREFLIGHT_COPY_FACTOR if operation == "sort" else EXPORT_PREFLIGHT_COPY_FACTOR
    estimated_peak = int(max_batch_bytes * factor)
    safe_limit = int(headroom * PREFLIGHT_HEADROOM_RATIO)
    if estimated_peak > safe_limit:
        op_label = t(f"engine.memory.op_{operation}")
        raise InsufficientMemoryError(
            t(
                "engine.memory.preflight_exceeded",
                operation=op_label,
                estimated_mb=max(1, int(round(estimated_peak / BYTES_PER_MIB))),
                available_mb=max(0, int(round(headroom / BYTES_PER_MIB))),
            ),
            operation=operation,
            estimated_bytes=estimated_peak,
            available_bytes=headroom,
        )


def truncate_string_series(
    s: pl.Series,
    max_chars: int,
) -> tuple[pl.Series, int]:
    """Vectorized Unicode-exact truncation of one `pl.String` series exceeding `max_chars`."""
    if max_chars <= 0 or s.dtype != pl.String or s.len() == 0:
        return s, 0
    byte_lens = s.str.len_bytes()
    col_max_b = byte_lens.max()
    if not isinstance(col_max_b, int) or col_max_b <= max_chars:
        return s, 0
    candidates = s.filter(byte_lens > max_chars)
    if candidates.len() == 0:
        return s, 0
    t_cnt = int((candidates.str.len_chars() > max_chars).sum())
    if t_cnt <= 0:
        return s, 0
    return s.str.slice(0, max_chars), t_cnt


def measure_string_series_cell_stats(
    s: pl.Series,
    *,
    threshold: int = OVERSIZED_CELL_DIAGNOSTIC_CHARS,
    current_max_chars: int = 0,
) -> tuple[int, int, int]:
    """Return ``(oversized_count, new_max_chars, col_max_bytes)`` for one `pl.String` series.

    Uses O(1) SIMD ``str.len_bytes().max()`` as an exact upper bound for UTF-8 character
    length (``len_chars <= len_bytes``), only computing ``str.len_chars()`` on rows that can
    actually exceed ``threshold`` or ``current_max_chars``. Guarantees exact Unicode char
    counts without byte-vs-char overestimation or multibyte underestimation.
    """
    if s.dtype != pl.String or s.len() == 0:
        return 0, current_max_chars, 0

    byte_lens = s.str.len_bytes()
    col_max_b = byte_lens.max()
    if not isinstance(col_max_b, int) or col_max_b <= 0:
        return 0, current_max_chars, 0

    oversized_count = 0
    new_max_chars = current_max_chars
    ov_char_lens: pl.Series | None = None

    if col_max_b > threshold:
        ov_cands = s.filter(byte_lens > threshold)
        if ov_cands.len() > 0:
            ov_char_lens = ov_cands.str.len_chars()
            oversized_count = int((ov_char_lens > threshold).sum())
            ov_max = ov_char_lens.max()
            if isinstance(ov_max, int) and ov_max > new_max_chars:
                new_max_chars = ov_max

    # Any cell with len_chars > new_max_chars must satisfy len_bytes > new_max_chars.
    if col_max_b > new_max_chars:
        if ov_char_lens is not None and new_max_chars >= threshold:
            # Already checked every cell with len_bytes > threshold >= new_max_chars above.
            pass
        else:
            max_cands = s.filter(byte_lens > new_max_chars)
            if max_cands.len() > 0:
                cand_max = max_cands.str.len_chars().max()
                if isinstance(cand_max, int) and cand_max > new_max_chars:
                    new_max_chars = cand_max

    return oversized_count, new_max_chars, col_max_b


def measure_polars_batch_cell_stats(
    df: pl.DataFrame,
    *,
    threshold: int = OVERSIZED_CELL_DIAGNOSTIC_CHARS,
) -> tuple[int, int, int]:
    """Return ``(oversized_cell_count, max_cell_chars, max_row_bytes)`` for one 65k batch.

    Uses O(1) SIMD ``str.len_bytes().max()`` per string column and exact Unicode
    ``str.len_chars()`` only on candidate rows.
    """
    if df.height == 0 or df.width == 0:
        return 0, 0, 0

    oversized_count = 0
    max_cell_chars = 0
    max_col_bytes_sum = 0
    str_cols: list[str] = []

    for col_name in df.columns:
        s = df[col_name]
        if s.dtype != pl.String:
            max_col_bytes_sum += 8
            continue
        str_cols.append(col_name)
        ov_c, max_cell_chars, col_max_b = measure_string_series_cell_stats(
            s, threshold=threshold, current_max_chars=max_cell_chars
        )
        oversized_count += ov_c
        max_col_bytes_sum += col_max_b

    # Compute exact max_row_bytes only when upper bound could matter (> threshold)
    if str_cols and max_col_bytes_sum > threshold and len(str_cols) > 1:
        row_sum = (
            df.select(
                pl.sum_horizontal(
                    [pl.col(c).str.len_bytes().fill_null(0) for c in str_cols]
                ).max()
            ).item()
        )
        max_row_bytes = int(row_sum) if isinstance(row_sum, int) else max_col_bytes_sum
    else:
        max_row_bytes = max_col_bytes_sum

    return oversized_count, max_cell_chars, max_row_bytes


def truncate_polars_batch_strings(
    df: pl.DataFrame,
    max_chars: int,
) -> tuple[pl.DataFrame, int]:
    """Vectorized truncation of all `pl.String` cells exceeding `max_chars` in one batch."""
    if max_chars <= 0 or df.height == 0 or df.width == 0:
        return df, 0

    exprs: list[pl.Expr] = []
    truncated_total = 0

    for col_name in df.columns:
        s = df[col_name]
        if s.dtype != pl.String:
            continue
        byte_lens = s.str.len_bytes()
        col_max_b = byte_lens.max()
        if not isinstance(col_max_b, int) or col_max_b <= max_chars:
            continue
        candidates = s.filter(byte_lens > max_chars)
        if candidates.len() == 0:
            continue
        over = int((candidates.str.len_chars() > max_chars).sum())
        if over > 0:
            truncated_total += over
            exprs.append(pl.col(col_name).str.slice(0, max_chars).alias(col_name))

    if not exprs:
        return df, 0
    return df.with_columns(exprs), truncated_total


def iter_csv_rows_streaming_truncated(
    chunks: Iterator[str],
    *,
    delimiter: str,
    quote_char: str | None,
    line_terminator: LineTerminatorOption,
    max_cell_chars: int,
    cancel: CancelToken | None = None,
    record_char_limit: int | None = None,
    skip_rows_for_stats: int = 0,
    on_truncated: Callable[[int], None] | None = None,
    on_unclosed_quote: Callable[[], None] | None = None,
    on_suspicious_multiline: Callable[[], None] | None = None,
) -> Iterator[list[str]]:
    """O(1)-RAM streaming CSV reader that truncates each field at `max_cell_chars` on the fly.

    Discards excess characters beyond `max_cell_chars` directly from incoming chunks without
    buffering multi-gigabyte cells or hitting `csv.field_size_limit` / `RowMemoryLimitError`.
    Enforces `record_char_limit` as a UTF-8 byte budget only against *retained* bytes in a row
    (guarding against degenerate rows with millions of columns).
    """
    limit = max(1, int(max_cell_chars))
    if line_terminator == "auto":
        unquoted_re = re.compile(f"[{re.escape(delimiter)}\\r\\n]")
    elif line_terminator == "\n":
        unquoted_re = re.compile(f"[{re.escape(delimiter)}\\n]")
    elif line_terminator == "\r":
        unquoted_re = re.compile(f"[{re.escape(delimiter)}\\r]")
    else:  # "\r\n"
        unquoted_re = re.compile(f"[{re.escape(delimiter)}\\r]")

    # State machine constants
    st_start = 0
    st_unquoted = 1
    st_quoted = 2
    st_quote_in_quoted = 3
    st_after_cr_auto = 4
    st_after_cr_crlf = 5

    state = st_start
    cr_origin_state = st_unquoted
    row: list[str] = []
    row_retained_bytes = 0
    row_idx = 0
    field_parts: list[str] = []
    field_len = 0
    field_truncated = False
    field_newlines = 0
    field_suspicious = False

    def _append_seg(seg: str) -> None:
        nonlocal field_len, field_truncated
        if not seg:
            return
        if field_len < limit:
            rem = limit - field_len
            if len(seg) <= rem:
                field_parts.append(seg)
                field_len += len(seg)
            else:
                field_parts.append(seg[:rem])
                field_len = limit
                field_truncated = True
        else:
            field_truncated = True

    def _track_newlines(seg: str) -> None:
        nonlocal field_newlines, field_suspicious
        if on_suspicious_multiline is None or field_suspicious or not seg:
            return
        if "\n" in seg or "\r" in seg:
            field_newlines += seg.count("\n") + seg.count("\r") - seg.count("\r\n")
            if field_newlines > SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD:
                field_suspicious = True

    def _finish_field() -> None:
        nonlocal field_len, field_truncated, field_newlines, field_suspicious
        nonlocal row_retained_bytes
        val = "".join(field_parts) if field_parts else ""
        field_parts.clear()
        if field_truncated and on_truncated is not None and row_idx >= skip_rows_for_stats:
            on_truncated(1)
        if field_suspicious and on_suspicious_multiline is not None:
            on_suspicious_multiline()
        row.append(val)
        row_retained_bytes += utf8_byte_len(val) + 1
        field_len = 0
        field_truncated = False
        field_newlines = 0
        field_suspicious = False
        if record_char_limit is not None and row_retained_bytes > record_char_limit:
            raise build_row_memory_limit_error(
                row_retained_bytes,
                record_char_limit,
                suspected_unclosed_quote=False,
            )

    def _emit_row() -> list[str]:
        nonlocal row, row_retained_bytes, row_idx
        out = row
        row = []
        row_retained_bytes = 0
        row_idx += 1
        return out

    for chunk in chunks:
        if cancel is not None:
            cancel.raise_if_cancelled()
        if not chunk:
            continue
        pos = 0
        n = len(chunk)
        while pos < n:
            if state == st_after_cr_auto:
                if chunk[pos] == "\n":
                    pos += 1
                state = st_start
                continue

            if state == st_after_cr_crlf:
                if chunk[pos] == "\n":
                    pos += 1
                    if cr_origin_state == st_start and not row:
                        state = st_start
                        yield _emit_row()
                    else:
                        _finish_field()
                        state = st_start
                        yield _emit_row()
                else:
                    _append_seg("\r")
                    state = st_unquoted
                continue

            if state == st_start:
                ch = chunk[pos]
                if quote_char is not None and ch == quote_char:
                    pos += 1
                    state = st_quoted
                    continue
                if ch == delimiter:
                    _finish_field()
                    pos += 1
                    continue
                if line_terminator == "auto":
                    if ch == "\n":
                        pos += 1
                        if row:
                            _finish_field()
                        yield _emit_row()
                        continue
                    if ch == "\r":
                        if row:
                            _finish_field()
                        yield _emit_row()
                        if pos + 1 < n:
                            pos += 2 if chunk[pos + 1] == "\n" else 1
                            state = st_start
                        else:
                            pos = n
                            state = st_after_cr_auto
                        continue
                elif line_terminator == "\n":
                    if ch == "\n":
                        pos += 1
                        if row:
                            _finish_field()
                        yield _emit_row()
                        continue
                elif line_terminator == "\r":
                    if ch == "\r":
                        pos += 1
                        if row:
                            _finish_field()
                        yield _emit_row()
                        continue
                else:  # "\r\n"
                    if ch == "\r":
                        if pos + 1 < n:
                            if chunk[pos + 1] == "\n":
                                pos += 2
                                if row:
                                    _finish_field()
                                yield _emit_row()
                                continue
                            _append_seg("\r")
                            pos += 1
                            state = st_unquoted
                            continue
                        pos = n
                        cr_origin_state = st_start
                        state = st_after_cr_crlf
                        continue
                state = st_unquoted
                continue

            if state == st_unquoted:
                m = unquoted_re.search(chunk, pos)
                if m is None:
                    _append_seg(chunk[pos:])
                    pos = n
                    continue
                hit = m.start()
                if hit > pos:
                    _append_seg(chunk[pos:hit])
                ch = chunk[hit]
                if ch == delimiter:
                    _finish_field()
                    pos = hit + 1
                    state = st_start
                    continue
                if line_terminator == "auto":
                    _finish_field()
                    yield _emit_row()
                    if ch == "\r":
                        if hit + 1 < n:
                            pos = hit + (2 if chunk[hit + 1] == "\n" else 1)
                            state = st_start
                        else:
                            pos = n
                            state = st_after_cr_auto
                    else:
                        pos = hit + 1
                        state = st_start
                    continue
                if line_terminator in ("\n", "\r"):
                    _finish_field()
                    yield _emit_row()
                    pos = hit + 1
                    state = st_start
                    continue
                # line_terminator == "\r\n" and ch == "\r"
                if hit + 1 < n:
                    if chunk[hit + 1] == "\n":
                        _finish_field()
                        yield _emit_row()
                        pos = hit + 2
                        state = st_start
                    else:
                        _append_seg("\r")
                        pos = hit + 1
                else:
                    pos = n
                    cr_origin_state = st_unquoted
                    state = st_after_cr_crlf
                continue

            if state == st_quoted:
                assert quote_char is not None
                q_pos = chunk.find(quote_char, pos)
                if q_pos == -1:
                    seg = chunk[pos:]
                    _track_newlines(seg)
                    _append_seg(seg)
                    pos = n
                else:
                    if q_pos > pos:
                        seg = chunk[pos:q_pos]
                        _track_newlines(seg)
                        _append_seg(seg)
                    pos = q_pos + 1
                    state = st_quote_in_quoted
                continue

            # state == st_quote_in_quoted
            assert quote_char is not None
            ch = chunk[pos]
            if ch == quote_char:
                _append_seg(quote_char)
                pos += 1
                state = st_quoted
                continue
            if ch == delimiter:
                _finish_field()
                pos += 1
                state = st_start
                continue
            if line_terminator == "auto":
                if ch == "\n":
                    _finish_field()
                    yield _emit_row()
                    pos += 1
                    state = st_start
                    continue
                if ch == "\r":
                    _finish_field()
                    yield _emit_row()
                    if pos + 1 < n:
                        pos += 2 if chunk[pos + 1] == "\n" else 1
                        state = st_start
                    else:
                        pos = n
                        state = st_after_cr_auto
                    continue
            elif line_terminator == "\n" and ch == "\n":
                _finish_field()
                yield _emit_row()
                pos += 1
                state = st_start
                continue
            elif line_terminator == "\r" and ch == "\r":
                _finish_field()
                yield _emit_row()
                pos += 1
                state = st_start
                continue
            elif line_terminator == "\r\n" and ch == "\r":
                if pos + 1 < n:
                    if chunk[pos + 1] == "\n":
                        _finish_field()
                        yield _emit_row()
                        pos += 2
                        state = st_start
                        continue
                    _append_seg("\r")
                    pos += 1
                    state = st_unquoted
                    continue
                pos = n
                cr_origin_state = st_quote_in_quoted
                state = st_after_cr_crlf
                continue
            # strict=False tolerance: literal characters after closing quote
            state = st_unquoted

    # EOF flush
    if state == st_after_cr_crlf:
        _append_seg("\r")
        _finish_field()
        yield _emit_row()
    elif state == st_quoted:
        if on_unclosed_quote is not None:
            on_unclosed_quote()
        _finish_field()
        yield _emit_row()
    elif state in (st_unquoted, st_quote_in_quoted):
        _finish_field()
        yield _emit_row()
    elif state == st_start and row:
        _finish_field()
        yield _emit_row()


def _live_pids_in_range(
    base_row_ids_path: Path,
    start_pid: int,
    end_pid_exclusive: int,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
) -> set[int]:
    """Stream `base_row_ids_path` in 65k batches and return live PIDs in `[start_pid, end)`."""
    reader = temp_store.open_reader(base_row_ids_path)
    col0 = reader.schema.field(0).name
    live: set[int] = set()
    for b_idx in range(reader.num_record_batches):
        if cancel is not None:
            cancel.raise_if_cancelled()
        arr = temp_store.get_column_batch(base_row_ids_path, b_idx, col0, use_cache=False)
        s = pl.from_arrow(arr)
        assert isinstance(s, pl.Series)
        in_range = s.filter((s >= start_pid) & (s < end_pid_exclusive))
        if in_range.len() > 0:
            live.update(int(x) for x in in_range.to_list())
    return live


def _filter_live_pids(
    base_row_ids_path: Path,
    candidate_pids: set[int],
    temp_store: TempStore,
    cancel: CancelToken | None = None,
) -> set[int]:
    """Stream `base_row_ids_path` in 65k batches and return subset of `candidate_pids` alive."""
    if not candidate_pids:
        return set()
    reader = temp_store.open_reader(base_row_ids_path)
    col0 = reader.schema.field(0).name
    cand_list = list(candidate_pids)
    live: set[int] = set()
    for b_idx in range(reader.num_record_batches):
        if cancel is not None:
            cancel.raise_if_cancelled()
        arr = temp_store.get_column_batch(base_row_ids_path, b_idx, col0, use_cache=False)
        s = pl.from_arrow(arr)
        assert isinstance(s, pl.Series)
        matched = s.filter(s.is_in(cand_list))
        if matched.len() > 0:
            live.update(int(x) for x in matched.to_list())
            if len(live) == len(candidate_pids):
                break
    return live


def truncate_snapshot_oversized_cells_op(
    snapshot: TableSnapshot,
    overlay: EditOverlay,
    max_chars: int,
    temp_store: TempStore,
    *,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> tuple[TableSnapshot, EditOverlay, int]:
    """Out-of-core 65k-batch truncation of all string cells exceeding `max_chars`.

    Streams one string column at a time (strict projection pushdown), ignores deleted
    physical rows (`base_row_ids_path`), and only rewrites base IPC columns when at least
    one live, non-overridden base cell actually exceeds `max_chars`.
    """
    if max_chars <= 0:
        raise ValueError(f"max_chars must be > 0, got {max_chars}")

    new_cols: list[ColumnRef] = list(snapshot.columns)
    overlay_updates: dict[str, dict[int, str]] = {}
    total_truncated = 0
    base_ids_path = snapshot.base_row_ids_path
    string_col_indices = [
        idx for idx, col in enumerate(snapshot.columns) if col.dtype == pl.String
    ]
    total_str_cols = max(1, len(string_col_indices))

    # Pre-check live overlay PIDs across all string columns in at most one streaming pass
    oversized_overlay_pids: set[int] = set()
    for col_idx in string_col_indices:
        col = snapshot.columns[col_idx]
        col_edits = overlay.get(col.col_id)
        if col_edits:
            for pid, val in col_edits.items():
                if isinstance(val, str) and len(val) > max_chars:
                    oversized_overlay_pids.add(pid)
    live_overlay_pids: set[int] | None = (
        _filter_live_pids(base_ids_path, oversized_overlay_pids, temp_store, cancel=cancel)
        if (base_ids_path is not None and oversized_overlay_pids)
        else None
    )

    for step_idx, col_idx in enumerate(string_col_indices):
        if cancel is not None:
            cancel.raise_if_cancelled()
        col = snapshot.columns[col_idx]
        pct = int((step_idx * 95) // total_str_cols)
        progress(pct, t("engine.memory.truncating_cells", col=col.name))

        # 1. Truncate live dirty overlay values for this column (if any)
        col_edits = overlay.get(col.col_id)
        if col_edits:
            col_upd: dict[int, str] = {}
            for pid, val in col_edits.items():
                if isinstance(val, str) and len(val) > max_chars:
                    if live_overlay_pids is not None and pid not in live_overlay_pids:
                        continue
                    col_upd[pid] = val[:max_chars]
                    total_truncated += 1
            if col_upd:
                overlay_updates[col.col_id] = col_upd

        # 2. Check & stream-rewrite base IPC column only if at least one live, non-overridden
        #    base cell actually exceeds max_chars.
        if col.ipc_path is None or snapshot.physical_row_count <= 0:
            continue

        num_batches = temp_store.open_reader(col.ipc_path).num_record_batches
        col_has_oversized = False
        for b_idx in range(num_batches):
            if cancel is not None:
                cancel.raise_if_cancelled()
            arr = temp_store.get_column_batch(
                col.ipc_path, b_idx, col.physical_name, use_cache=False
            )
            s = pl.from_arrow(arr)
            assert isinstance(s, pl.Series)
            if s.dtype != pl.String or s.len() == 0:
                continue
            byte_lens = s.str.len_bytes()
            max_b = byte_lens.max()
            if not (isinstance(max_b, int) and max_b > max_chars):
                continue
            over_indices = (s.str.len_chars() > max_chars).arg_true().to_list()
            if not over_indices:
                continue
            base_row = b_idx * BATCH_SIZE
            cand_pids = [
                base_row + int(local_i)
                for local_i in over_indices
                if not col_edits or (base_row + int(local_i)) not in col_edits
            ]
            if not cand_pids:
                continue
            if base_ids_path is not None:
                live_batch = _live_pids_in_range(
                    base_ids_path, base_row, base_row + s.len(), temp_store, cancel=cancel
                )
                if not any(pid in live_batch for pid in cand_pids):
                    continue
            col_has_oversized = True
            break

        if not col_has_oversized:
            continue

        out_path = temp_store.next_path(prefix=f"trunc_{col.col_id}_")
        out_schema = pa.schema([(col.col_id, pa.string())])
        writer = temp_store.create_writer(out_path, out_schema)
        try:
            for b_idx in range(num_batches):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                arr = temp_store.get_column_batch(
                    col.ipc_path, b_idx, col.physical_name, use_cache=False
                )
                s = pl.from_arrow(arr)
                assert isinstance(s, pl.Series)
                if s.dtype == pl.String and s.len() > 0:
                    byte_lens = s.str.len_bytes()
                    max_b = byte_lens.max()
                    if isinstance(max_b, int) and max_b > max_chars:
                        over_indices = (s.str.len_chars() > max_chars).arg_true().to_list()
                        if over_indices:
                            base_row = b_idx * BATCH_SIZE
                            cand_pids = [
                                base_row + int(local_i)
                                for local_i in over_indices
                                if not col_edits or (base_row + int(local_i)) not in col_edits
                            ]
                            if base_ids_path is not None and cand_pids:
                                live_batch = _live_pids_in_range(
                                    base_ids_path,
                                    base_row,
                                    base_row + s.len(),
                                    temp_store,
                                    cancel=cancel,
                                )
                                cand_pids = [p for p in cand_pids if p in live_batch]
                            if cand_pids:
                                total_truncated += len(cand_pids)
                            s = s.str.slice(0, max_chars)
                out_arr = s.to_arrow()
                if isinstance(out_arr, pa.ChunkedArray):
                    out_arr = out_arr.combine_chunks()
                out_arr = out_arr.cast(pa.string())
                writer.write_batch(pa.RecordBatch.from_arrays([out_arr], schema=out_schema))
        except BaseException:
            writer.abort()
            raise
        else:
            writer.close()

        new_cols[col_idx] = replace(col, ipc_path=out_path, physical_name=col.col_id)

    progress(100, t("engine.memory.truncating_done", count=total_truncated))
    if total_truncated == 0:
        return snapshot, overlay, 0

    new_overlay = overlay.with_edits(overlay_updates) if overlay_updates else overlay
    new_snap = replace(
        snapshot,
        description=t("engine.memory.truncate_undo_desc", limit=max_chars),
        columns=tuple(new_cols),
    )
    return new_snap, new_overlay, total_truncated
