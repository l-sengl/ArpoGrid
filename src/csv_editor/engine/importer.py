"""Fault-tolerant streaming CSV to uncompressed Arrow IPC importer.

Streams arbitrary CSV files (including malformed bytes, NUL bytes, mixed EOLs,
unescaped quotes, multiline quoted fields, and jagged rows) into fixed 65,536-row
uncompressed Arrow IPC RecordBatches with constant bounded memory.
"""

from __future__ import annotations

import codecs
import csv
import io
import math
import re
import sys
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import polars as pl
import psutil
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pa_csv

from csv_editor.engine._giant_cell_guards import (
    POLARS_SMALL_FILE_FLOOR_BYTES,
    build_row_memory_limit_error,
    compute_gang2_record_char_limit,
    compute_polars_max_file_bytes,
    iter_csv_rows_streaming_truncated,
    measure_string_series_cell_stats,
    prescan_utf8_quote_safety,
    truncate_string_series,
    utf8_byte_len,
)
from csv_editor.engine.dates import (
    build_parse_datetime_expr,
    convert_series_date_format,
    format_datetime_expr,
    import_column_type_to_date_mode,
)
from csv_editor.engine.numbers import (
    build_parse_float_expr,
    build_parse_int_expr,
    detect_column_decimal_separator,
    parse_int_scalar,
    parse_number_scalar,
)
from csv_editor.engine.sniffer import advance_quote_state, iter_csv_rows_explicit_eol
from csv_editor.engine.temp_store import ManagedIpcWriter, TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    OVERLAY_PROMOTION_THRESHOLD,
    OVERSIZED_CELL_DIAGNOSTIC_CHARS,
    SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD,
    CancelToken,
    ColumnRef,
    CsvImportConfig,
    DecimalSeparatorMode,
    ImportDiagnostics,
    LineTerminatorOption,
    MemoryMode,
    ProgressCallback,
    TableSnapshot,
    noop_progress,
)
from csv_editor.i18n import t

# Windows-safe CSV field size limit (C long is 32-bit on 64-bit Windows).
csv.field_size_limit(min(sys.maxsize, 2_147_483_647))

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_MAX_EXACT_FLOAT_INT = 1 << 53
_INT_PATTERN = r"^[+-]?\d+$"
_FLOAT_PATTERN = r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$"
_INT_RE = re.compile(_INT_PATTERN)
_FLOAT_RE = re.compile(_FLOAT_PATTERN)


def _can_parse_series_as_int64(non_empty: pl.Series) -> bool:
    """Return True if every non-empty trimmed string fits Int64 syntax and range."""
    if non_empty.len() == 0:
        return True
    if not bool(non_empty.str.contains(_INT_PATTERN).all()):
        return False
    return non_empty.cast(pl.Int64, strict=False).null_count() == 0


def _can_parse_series_as_float64(non_empty: pl.Series) -> bool:
    """Return True if all non-empty trimmed strings fit finite Float64 without rounding >53-bit."""
    if non_empty.len() == 0:
        return True
    if not bool(non_empty.str.contains(_FLOAT_PATTERN).all()):
        return False
    # Never silently round pure integer literals with |v| > 2^53 (or >64-bit) to Float64.
    int_like = non_empty.filter(non_empty.str.contains(_INT_PATTERN))
    if int_like.len() > 0:
        int_cast = int_like.cast(pl.Int64, strict=False)
        if int_cast.null_count() > 0:
            return False
        if bool((int_cast.abs() > _MAX_EXACT_FLOAT_INT).any()):
            return False
    casted = non_empty.cast(pl.Float64, strict=False)
    if casted.null_count() > 0:
        return False
    return bool(casted.is_finite().all())


def _ipc_column_has_over_53bit_int(
    ipc_path: Path,
    col_idx: int,
    temp_store: TempStore,
) -> bool:
    """Return True if an already-written Int64 IPC column contains any value with |v| > 2^53."""
    reader = temp_store.open_reader(ipc_path)
    for b_idx in range(reader.num_record_batches):
        arr = reader.get_batch(b_idx).column(col_idx)
        if not pa.types.is_integer(arr.type) or arr.null_count == len(arr):
            continue
        min_max = pc.min_max(arr).as_py()
        if not isinstance(min_max, dict):
            continue
        lo = min_max.get("min")
        hi = min_max.get("max")
        if (lo is not None and abs(int(lo)) > _MAX_EXACT_FLOAT_INT) or (
            hi is not None and abs(int(hi)) > _MAX_EXACT_FLOAT_INT
        ):
            return True
    return False

_BOM_ENCODINGS = frozenset(
    {"utf-8", "utf8", "utf-8-sig", "utf8-sig", "utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be"}
)

_DECODE_ERROR_HANDLER_NAME = "csv_editor_count_replace"
_decode_counter_tls = threading.local()
_MAX_RAW_ROW_BUFFER_CHARS = 262_144


@dataclass(slots=True)
class RawCsvStreamStats:
    """Mutable stream diagnostics populated during Gang-2 CSV reading."""

    decoding_error_count: int = 0
    nul_byte_count: int = 0
    unclosed_quote_at_eof: bool = False
    suspicious_multiline_cell_count: int = 0
    truncated_cell_count: int = 0


def _count_replace_error_handler(exc: UnicodeError) -> tuple[str | bytes, int]:
    """`codecs` error handler identical to `'replace'` that counts actual decode replacements."""
    replacement, next_pos = codecs.replace_errors(exc)
    if isinstance(exc, UnicodeDecodeError):
        counter: RawCsvStreamStats | None = getattr(_decode_counter_tls, "active_counter", None)
        if counter is not None:
            counter.decoding_error_count += 1
    return replacement, next_pos


codecs.register_error(_DECODE_ERROR_HANDLER_NAME, _count_replace_error_handler)


def _count_cell_newlines(cell: str) -> int:
    """Count logical line breaks (`\\r\\n`, `\\n`, `\\r`) inside a single cell string."""
    if "\n" not in cell and "\r" not in cell:
        return 0
    return cell.count("\n") + cell.count("\r") - cell.count("\r\n")


class _ByteCountingStream(io.RawIOBase):
    """Binary stream wrapper that counts read bytes, reports progress, and checks cancellation."""

    def __init__(
        self,
        raw_fh: io.RawIOBase,
        total_bytes: int,
        cancel: CancelToken | None,
        progress: ProgressCallback,
    ) -> None:
        super().__init__()
        self._raw_fh = raw_fh
        self._total_bytes = max(total_bytes, 1)
        self._cancel = cancel
        self._progress = progress
        self._bytes_read = 0
        self._last_reported_pct = -1

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        if self._cancel is not None:
            self._cancel.raise_if_cancelled()

        n = self._raw_fh.readinto(b)
        if n is None:
            return 0
        if n > 0:
            self._bytes_read += n
            pct = min(99, int((self._bytes_read * 100) // self._total_bytes))
            if pct > self._last_reported_pct:
                self._last_reported_pct = pct
                self._progress(pct, t("engine.importer.reading_pct", pct=pct))
        return n

    def tell(self) -> int:
        return self._bytes_read

    def close(self) -> None:
        if not self.closed:
            try:
                self._raw_fh.close()
            finally:
                super().close()


def _iter_sanitized_chunks(
    text_stream: io.TextIOWrapper,
    strip_leading_bom: bool,
    cancel: CancelToken | None,
    chunk_chars: int = 65_536,
    stream_stats: RawCsvStreamStats | None = None,
) -> Iterator[str]:
    """Yield decoded text chunks with NUL characters replaced by U+FFFD (no EOL translation)."""
    first_chunk = True
    while True:
        if cancel is not None:
            cancel.raise_if_cancelled()
        chunk = text_stream.read(chunk_chars)
        if not chunk:
            break
        if first_chunk:
            first_chunk = False
            if strip_leading_bom and chunk.startswith("\ufeff"):
                chunk = chunk[1:]
        if "\x00" in chunk:
            if stream_stats is not None:
                stream_stats.nul_byte_count += chunk.count("\x00")
            chunk = chunk.replace("\x00", "\ufffd")
        yield chunk


def _iter_sanitized_lines(
    text_stream: io.TextIOWrapper,
    strip_leading_bom: bool,
    cancel: CancelToken | None,
    stream_stats: RawCsvStreamStats | None = None,
    pending_record_state: list[int] | None = None,
    record_char_limit: int | None = None,
) -> Iterator[str]:
    """Yield decoded text lines with NUL replacement and UTF-8 byte-bounded record guard."""
    first_line = True
    line_idx = 0
    readline = text_stream.readline
    while True:
        if (line_idx & 4095) == 0 and cancel is not None:
            cancel.raise_if_cancelled()

        if pending_record_state is not None and record_char_limit is not None:
            # Step in <= (remaining_bytes // 4 + 1) chars so even 4-byte UTF-8 emojis
            # on a newline-free giant line cannot overshoot `record_char_limit` by 4x.
            pending_record_state[1] += 1
            parts: list[str] | None = None
            line = ""
            while True:
                remaining_bytes = max(0, record_char_limit - pending_record_state[0])
                step_chars = max(1, (remaining_bytes // 4) + 1)
                seg = readline(step_chars)
                if not seg:
                    break
                raw_len = len(seg)
                if first_line:
                    first_line = False
                    if strip_leading_bom and seg.startswith("\ufeff"):
                        seg = seg[1:]
                pending_record_state[0] += utf8_byte_len(seg)
                if pending_record_state[0] > record_char_limit:
                    raise build_row_memory_limit_error(
                        pending_record_state[0],
                        record_char_limit,
                        suspected_unclosed_quote=(pending_record_state[1] > 1),
                    )
                if raw_len < step_chars or seg.endswith("\n"):
                    if parts is None:
                        line = seg
                    else:
                        parts.append(seg)
                        line = "".join(parts)
                    break
                if parts is None:
                    parts = [seg]
                else:
                    parts.append(seg)
            if not line and parts is not None:
                line = "".join(parts)
            if not line:
                break
            line_idx += 1
        else:
            line = readline()
            if not line:
                break
            line_idx += 1
            if first_line:
                first_line = False
                if strip_leading_bom and line.startswith("\ufeff"):
                    line = line[1:]
            if pending_record_state is not None:
                pending_record_state[0] += utf8_byte_len(line)
                pending_record_state[1] += 1

        if "\x00" in line:
            if stream_stats is not None:
                stream_stats.nul_byte_count += line.count("\x00")
            line = line.replace("\x00", "\ufffd")
        yield line


def _iter_guarded_csv_rows(
    reader: Iterator[list[str]],
    pending_record_state: list[int],
) -> Iterator[list[str]]:
    """Reset the Gang-2 per-record byte counter after each completed CSV row."""
    for row in reader:
        pending_record_state[0] = 0
        pending_record_state[1] = 0
        yield row


def _pa_type_to_polars(arrow_type: pa.DataType) -> pl.DataType:
    if pa.types.is_int64(arrow_type):
        return pl.Int64()
    if pa.types.is_float64(arrow_type):
        return pl.Float64()
    return pl.String()


_VECTORIZED_COL_THRESHOLD = 1024


def _infer_column_type(values: list[str | None]) -> pa.DataType:
    """Infer Int64, Float64, or String for a column batch without data loss."""
    if len(values) >= _VECTORIZED_COL_THRESHOLD:
        s_raw = pl.Series("_c", values, dtype=pl.String)
        s_trim = s_raw.str.strip_chars()
        if bool((s_raw.is_not_null() & (s_raw != "") & (s_trim == "")).any()):
            return pa.string()
        non_empty = s_trim.filter(s_trim.is_not_null() & (s_trim != ""))
        if non_empty.len() == 0:
            return pa.string()
        if _can_parse_series_as_int64(non_empty):
            return pa.int64()
        if _can_parse_series_as_float64(non_empty):
            return pa.float64()
        return pa.string()

    saw_non_empty = False
    all_int = True
    all_float = True
    saw_over_53bit_int = False

    for val in values:
        if val is None or val == "":
            continue
        s = val.strip()
        if not s:
            return pa.string()
        saw_non_empty = True

        if _INT_RE.match(s):
            iv = int(s)
            if abs(iv) > _MAX_EXACT_FLOAT_INT:
                saw_over_53bit_int = True
            if _INT64_MIN <= iv <= _INT64_MAX:
                if all_int:
                    continue
                if saw_over_53bit_int:
                    all_float = False
                    break
                continue
            all_int = False
            all_float = False
            break

        all_int = False
        if saw_over_53bit_int:
            all_float = False
            break

        if all_float:
            if _FLOAT_RE.match(s):
                fv = float(s)
                if math.isfinite(fv):
                    continue
            all_float = False
            break

    if not saw_non_empty:
        return pa.string()
    if all_int:
        return pa.int64()
    if all_float and not saw_over_53bit_int:
        return pa.float64()
    return pa.string()


def _convert_column_values(
    values: list[str | None],
    target_type: pa.DataType,
) -> tuple[pa.Array | None, pa.DataType]:
    """Convert raw column strings to `target_type`, or return (None, widened_type)."""
    if pa.types.is_string(target_type):
        return pa.array(values, type=pa.string()), pa.string()

    if len(values) >= _VECTORIZED_COL_THRESHOLD and (
        pa.types.is_int64(target_type) or pa.types.is_float64(target_type)
    ):
        s_raw = pl.Series("_c", values, dtype=pl.String)
        s_trim = s_raw.str.strip_chars()
        if bool((s_raw.is_not_null() & (s_raw != "") & (s_trim == "")).any()):
            return None, pa.string()
        non_empty = s_trim.filter(s_trim.is_not_null() & (s_trim != ""))
        if pa.types.is_int64(target_type):
            if _can_parse_series_as_int64(non_empty):
                arr = s_trim.replace("", None).cast(pl.Int64, strict=False).to_arrow()
                if isinstance(arr, pa.ChunkedArray):
                    arr = arr.combine_chunks()
                return arr, pa.int64()
            if _can_parse_series_as_float64(non_empty):
                return None, pa.float64()
            return None, pa.string()
        if _can_parse_series_as_float64(non_empty):
            arr = s_trim.replace("", None).cast(pl.Float64, strict=False).to_arrow()
            if isinstance(arr, pa.ChunkedArray):
                arr = arr.combine_chunks()
            return arr, pa.float64()
        return None, pa.string()

    if pa.types.is_int64(target_type):
        out_int: list[int | None] = []
        for val in values:
            if val is None or val == "":
                out_int.append(None)
                continue
            s = val.strip()
            if not s:
                return None, pa.string()
            if _INT_RE.match(s):
                iv = int(s)
                if _INT64_MIN <= iv <= _INT64_MAX:
                    out_int.append(iv)
                    continue
            # Incompatible with Int64: check whether Float64 or String is needed
            widened = _infer_column_type(values)
            if pa.types.is_int64(widened):
                widened = pa.string()
            return None, widened
        return pa.array(out_int, type=pa.int64()), pa.int64()

    if pa.types.is_float64(target_type):
        out_float: list[float | None] = []
        for val in values:
            if val is None or val == "":
                out_float.append(None)
                continue
            s = val.strip()
            if not s:
                return None, pa.string()
            if _FLOAT_RE.match(s):
                if _INT_RE.match(s) and abs(int(s)) > _MAX_EXACT_FLOAT_INT:
                    return None, pa.string()
                fv = float(s)
                if math.isfinite(fv):
                    out_float.append(fv)
                    continue
            return None, pa.string()
        return pa.array(out_float, type=pa.float64()), pa.float64()

    return pa.array(values, type=pa.string()), pa.string()


WIDE_TABLE_COL_THRESHOLD: int = 32
COLUMN_GROUP_SIZE: int = 16


def _widen_existing_ipc_file(
    old_path: Path,
    new_schema: pa.Schema,
    temp_store: TempStore,
    cancel: CancelToken | None,
    text_overrides: dict[int, dict[int, str]] | None = None,
    *,
    prefix: str = "base",
) -> tuple[Path, ManagedIpcWriter]:
    """Stream-rewrite previously written batches to a widened schema via TempStore."""
    new_path = temp_store.next_path(prefix)
    writer = temp_store.create_writer(new_path, new_schema)

    try:
        reader = temp_store.open_reader(old_path)
        row_offset = 0
        for batch_idx in range(reader.num_record_batches):
            if cancel is not None:
                cancel.raise_if_cancelled()
            batch = reader.get_batch(batch_idx)
            cast_arrays: list[pa.Array] = []
            for col_idx, field in enumerate(new_schema):
                arr = batch.column(col_idx)
                if arr.type != field.type:
                    arr = pc.cast(arr, field.type)
                if text_overrides and col_idx in text_overrides and pa.types.is_string(field.type):
                    col_ov = text_overrides[col_idx]
                    if col_ov:
                        vals = arr.to_pylist()
                        changed = False
                        for off in range(len(vals)):
                            ov = col_ov.get(row_offset + off)
                            if ov is not None:
                                vals[off] = ov
                                changed = True
                        if changed:
                            arr = pa.array(vals, type=pa.string())
                cast_arrays.append(arr)
            writer.write_batch(pa.RecordBatch.from_arrays(cast_arrays, schema=new_schema))
            row_offset += batch.num_rows
    except BaseException:
        writer.abort()
        raise

    temp_store.remove_file(old_path)
    return new_path, writer


@dataclass(slots=True)
class _ColumnGroupSlot:
    """Single Arrow IPC writer group holding up to `COLUMN_GROUP_SIZE` base columns."""

    start_idx: int
    end_idx: int
    prefix: str
    schema: pa.Schema
    ipc_path: Path
    writer: ManagedIpcWriter | None


class _ColumnGroupWriterSet:
    """Writes base columns into 1 IPC file (<= 32 cols) or 16-column groups (> 32 cols).

    Schema widening, >53-bit probes, and abort cleanup operate per-group so widening one
    column in a 200-column CSV only rewrites its 16-column group.
    """

    def __init__(
        self,
        physical_names: Sequence[str],
        col_types: Sequence[pa.DataType],
        temp_store: TempStore,
    ) -> None:
        self._temp_store = temp_store
        self._physical_names = list(physical_names)
        self._col_types = list(col_types)
        self._groups: list[_ColumnGroupSlot] = []
        self._col_to_group: list[int] = []

        num_cols = len(self._physical_names)
        if num_cols <= WIDE_TABLE_COL_THRESHOLD:
            ranges = [(0, num_cols, "base")]
        else:
            ranges = [
                (start, min(start + COLUMN_GROUP_SIZE, num_cols), f"base_g{g_idx}")
                for g_idx, start in enumerate(range(0, num_cols, COLUMN_GROUP_SIZE))
            ]

        try:
            for g_idx, (start, end, prefix) in enumerate(ranges):
                schema = pa.schema(
                    [
                        pa.field(self._physical_names[i], self._col_types[i])
                        for i in range(start, end)
                    ]
                )
                ipc_path = temp_store.next_path(prefix)
                writer = temp_store.create_writer(ipc_path, schema)
                self._groups.append(
                    _ColumnGroupSlot(
                        start_idx=start,
                        end_idx=end,
                        prefix=prefix,
                        schema=schema,
                        ipc_path=ipc_path,
                        writer=writer,
                    )
                )
                self._col_to_group.extend([g_idx] * (end - start))
        except BaseException:
            self.abort_all()
            raise

    def write_batch(self, arrays: Sequence[pa.Array]) -> None:
        for grp in self._groups:
            assert grp.writer is not None
            grp_arrays = list(arrays[grp.start_idx : grp.end_idx])
            grp.writer.write_batch(pa.RecordBatch.from_arrays(grp_arrays, schema=grp.schema))

    def column_schema_type(self, col_idx: int) -> pa.DataType:
        grp = self._groups[self._col_to_group[col_idx]]
        return grp.schema.field(col_idx - grp.start_idx).type

    def column_has_over_53bit_int(self, col_idx: int) -> bool:
        grp = self._groups[self._col_to_group[col_idx]]
        if grp.writer is not None:
            grp.writer.close()
            grp.writer = None
        return _ipc_column_has_over_53bit_int(
            grp.ipc_path, col_idx - grp.start_idx, self._temp_store
        )

    def widen_to_types(
        self,
        new_col_types: Sequence[pa.DataType],
        total_rows: int,
        cancel: CancelToken | None,
        text_overrides: dict[int, dict[int, str]] | None = None,
    ) -> None:
        for grp in self._groups:
            changed = grp.writer is None or any(
                new_col_types[i] != self._col_types[i]
                for i in range(grp.start_idx, grp.end_idx)
            )
            if not changed:
                continue
            new_schema = pa.schema(
                [
                    pa.field(self._physical_names[i], new_col_types[i])
                    for i in range(grp.start_idx, grp.end_idx)
                ]
            )
            if total_rows == 0:
                if grp.writer is not None:
                    grp.writer.abort()
                    grp.writer = None
                else:
                    self._temp_store.remove_file(grp.ipc_path)
                grp.ipc_path = self._temp_store.next_path(grp.prefix)
                grp.schema = new_schema
                grp.writer = self._temp_store.create_writer(grp.ipc_path, new_schema)
            else:
                if grp.writer is not None:
                    grp.writer.close()
                    grp.writer = None
                local_ov = (
                    {
                        i - grp.start_idx: text_overrides[i]
                        for i in range(grp.start_idx, grp.end_idx)
                        if i in text_overrides
                    }
                    if text_overrides
                    else None
                )
                grp.ipc_path, grp.writer = _widen_existing_ipc_file(
                    grp.ipc_path,
                    new_schema,
                    self._temp_store,
                    cancel,
                    text_overrides=local_ov or None,
                    prefix=grp.prefix,
                )
                grp.schema = new_schema
            self._col_types[grp.start_idx : grp.end_idx] = new_col_types[
                grp.start_idx : grp.end_idx
            ]

    def path_for_column(self, col_idx: int) -> Path:
        return self._groups[self._col_to_group[col_idx]].ipc_path

    def close_all(self) -> None:
        for grp in self._groups:
            if grp.writer is not None:
                grp.writer.close()
                grp.writer = None

    def abort_all(self) -> None:
        for grp in self._groups:
            if grp.writer is not None:
                grp.writer.abort()
                grp.writer = None
            else:
                self._temp_store.remove_file(grp.ipc_path)


def _rows_to_columns(
    rows: list[list[str]],
    num_cols: int,
    trim_whitespace: bool = False,
    *,
    uniform_width: bool = False,
    short_row_fill: str | None = None,
) -> list[list[str | None]]:
    """Transpose row-major CSV rows into column-major lists padded/capped to num_cols."""
    if not rows or num_cols <= 0:
        return [[] for _ in range(num_cols)]

    # Fast C-level zip transpose when every row in the batch has exact width `num_cols`
    if uniform_width or all(len(r) == num_cols for r in rows):
        if not trim_whitespace:
            return [list(col) for col in zip(*rows, strict=True)]
        return [[v.strip() for v in col] for col in zip(*rows, strict=True)]

    cols: list[list[str | None]] = [[] for _ in range(num_cols)]
    if trim_whitespace:
        for row in rows:
            row_len = len(row)
            if row_len >= num_cols:
                for c_idx in range(num_cols):
                    cols[c_idx].append(row[c_idx].strip())
            else:
                for c_idx in range(row_len):
                    cols[c_idx].append(row[c_idx].strip())
                for c_idx in range(row_len, num_cols):
                    cols[c_idx].append(short_row_fill)
        return cols
    for row in rows:
        row_len = len(row)
        if row_len >= num_cols:
            for c_idx in range(num_cols):
                cols[c_idx].append(row[c_idx])
        else:
            for c_idx in range(row_len):
                cols[c_idx].append(row[c_idx])
            for c_idx in range(row_len, num_cols):
                cols[c_idx].append(short_row_fill)
    return cols


_FAST_IMPORT_MIN_FREE_RAM: int = 512 * 1024 * 1024
_FAST_IMPORT_ECO_MIN_FREE_RAM: int = 256 * 1024 * 1024
_FAST_IMPORT_POLARS_SMALL_FILE_BYTES: int = POLARS_SMALL_FILE_FLOOR_BYTES
_FAST_IMPORT_PREFIX_BYTES: int = 65_536
_FAST_IMPORT_FIRST_ROW_MAX_BYTES: int = 4 * 1024 * 1024
_FAST_IMPORT_ENCODINGS = frozenset({"utf-8", "utf8", "utf-8-sig", "utf8-sig"})
_TRANSCODE_FAST_ENCODINGS = frozenset(
    {
        "cp1252",
        "windows-1252",
        "latin-1",
        "latin1",
        "iso-8859-1",
        "iso-8859-15",
        "iso8859-1",
        "iso8859-15",
    }
)
_TRANSCODE_CHUNK_BYTES: int = 1024 * 1024


class _Utf8TranscodingStream(io.RawIOBase):
    """Streaming single-byte -> UTF-8 RawIOBase wrapper with 1-MiB chunks & memoryview cursor.

    Used to route clean CP1252 / Latin-1 / ISO-8859-15 CSV files through PyArrow's C++ CSV
    reader (`pa_csv.open_csv`). Raises `UnicodeDecodeError` on invalid bytes so Gang-1 cleanly
    falls back to Gang-2's fault-tolerant `errors="replace"` path.
    """

    def __init__(
        self,
        raw_fh: io.BufferedIOBase | io.RawIOBase,
        encoding: str,
        cancel: CancelToken | None = None,
    ) -> None:
        super().__init__()
        self._raw_fh = raw_fh
        self._decoder = codecs.getincrementaldecoder(encoding)(errors="strict")
        self._cancel = cancel
        self._buf = bytearray()
        self._pos = 0
        self._eof = False

    def readable(self) -> bool:
        return True

    def _refill(self, min_bytes: int) -> None:
        while (len(self._buf) - self._pos) < min_bytes and not self._eof:
            if self._cancel is not None:
                self._cancel.raise_if_cancelled()
            raw = self._raw_fh.read(_TRANSCODE_CHUNK_BYTES)
            if not raw:
                self._eof = True
                text = self._decoder.decode(b"", final=True)
            else:
                text = self._decoder.decode(raw, final=False)
            if text:
                if self._pos > 0 and self._pos >= len(self._buf):
                    self._buf.clear()
                    self._pos = 0
                self._buf.extend(text.encode("utf-8"))

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        mv_dst = memoryview(b).cast("B")
        want = len(mv_dst)
        if want == 0:
            return 0
        avail = len(self._buf) - self._pos
        if avail == 0 and not self._eof:
            self._refill(min(want, _TRANSCODE_CHUNK_BYTES))
            avail = len(self._buf) - self._pos
        if avail <= 0:
            return 0
        take = min(want, avail)
        with memoryview(self._buf) as mv_src:
            mv_dst[:take] = mv_src[self._pos : self._pos + take]
        self._pos += take
        if self._pos >= len(self._buf):
            self._buf.clear()
            self._pos = 0
        elif self._pos >= _TRANSCODE_CHUNK_BYTES:
            del self._buf[: self._pos]
            self._pos = 0
        return take

    def close(self) -> None:
        if not self.closed:
            try:
                self._raw_fh.close()
            finally:
                self._buf.clear()
                self._pos = 0
                super().close()

FastImportBackend = Literal["polars", "pyarrow"]


def _has_bare_cr(raw: bytes, *, is_truncated: bool = False) -> bool:
    check = raw[:-1] if is_truncated and raw.endswith(b"\r") else raw
    idx = check.find(b"\r")
    while idx != -1:
        if idx + 1 >= len(check) or check[idx + 1 : idx + 2] != b"\n":
            return True
        idx = check.find(b"\r", idx + 2)
    return False


def _inspect_text_eol_flags(
    text: str,
    delimiter: str,
    quote_char: str | None,
) -> tuple[bool, bool, bool, bool]:
    """Scan decoded sample outside quotes for EOL patterns.

    Returns ``(has_bare_cr, has_bare_lf, has_crlf, has_quoted_newline)``.
    """
    has_bare_cr = False
    has_bare_lf = False
    has_crlf = False
    has_quoted_newline = False

    in_quotes = False
    at_field_start = True
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]
        if in_quotes:
            if quote_char is not None and ch == quote_char:
                if i + 1 < n and text[i + 1] == quote_char:
                    i += 2
                    continue
                in_quotes = False
                at_field_start = False
            elif ch == "\r" or ch == "\n":
                has_quoted_newline = True
            i += 1
            continue

        if quote_char is not None and ch == quote_char and at_field_start:
            in_quotes = True
            at_field_start = False
            i += 1
            continue

        if ch == delimiter:
            at_field_start = True
        elif ch == "\r":
            if i + 1 < n and text[i + 1] == "\n":
                has_crlf = True
                at_field_start = True
                i += 2
                continue
            has_bare_cr = True
            at_field_start = True
        elif ch == "\n":
            has_bare_lf = True
            at_field_start = True
        else:
            at_field_start = False
        i += 1

    return has_bare_cr, has_bare_lf, has_crlf, has_quoted_newline


def _prefix_has_jagged_rows(
    text: str,
    delimiter: str,
    quote_char: str | None,
    *,
    skip_rows: int = 0,
    is_truncated: bool = False,
) -> bool:
    """Return True if any complete record in `text` differs in field count from the first row."""
    in_quotes = False
    at_field_start = True
    line_has_chars = False
    cur_fields = 1
    row_idx = 0
    expected_cols: int | None = None

    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if in_quotes:
            if quote_char is not None and ch == quote_char:
                if i + 1 < n and text[i + 1] == quote_char:
                    i += 2
                    continue
                in_quotes = False
                at_field_start = False
            i += 1
            continue

        if quote_char is not None and ch == quote_char and at_field_start:
            in_quotes = True
            at_field_start = False
            line_has_chars = True
            i += 1
            continue

        if ch == delimiter:
            cur_fields += 1
            at_field_start = True
            line_has_chars = True
            i += 1
            continue

        if ch == "\r" or ch == "\n":
            field_count = cur_fields if line_has_chars else 0
            if row_idx >= skip_rows:
                if expected_cols is None:
                    expected_cols = field_count
                elif field_count != expected_cols:
                    return True
            row_idx += 1
            cur_fields = 1
            line_has_chars = False
            at_field_start = True
            if ch == "\r" and i + 1 < n and text[i + 1] == "\n":
                i += 2
            else:
                i += 1
            continue

        line_has_chars = True
        at_field_start = False
        i += 1

    if not is_truncated and not in_quotes and line_has_chars:
        if row_idx >= skip_rows and expected_cols is not None and cur_fields != expected_cols:
            return True

    return False


def _requires_strict_eol_parser(
    line_terminator: LineTerminatorOption,
    *,
    has_bare_cr: bool,
    has_bare_lf: bool,
    has_crlf: bool,
) -> bool:
    """Return True if explicit-EOL state machine is needed to preserve exact row boundaries."""
    if line_terminator == "\r":
        return True
    if line_terminator == "\r\n":
        return has_bare_cr or has_bare_lf
    if line_terminator == "\n":
        return has_bare_cr or has_crlf
    # "auto" (All line endings / LibreOffice mode): C csv.reader handles \r\n, \n, and \r natively
    return False


_ASCII_COMPATIBLE_ENCODINGS = frozenset(
    {
        "utf-8",
        "utf8",
        "utf-8-sig",
        "utf8-sig",
        "ascii",
        "latin-1",
        "latin1",
        "iso-8859-1",
        "iso-8859-2",
        "iso-8859-15",
        "cp1250",
        "cp1251",
        "cp1252",
        "cp1253",
        "cp1254",
        "cp1255",
        "cp1256",
        "cp1257",
        "cp1258",
        "windows-1250",
        "windows-1251",
        "windows-1252",
        "koi8-r",
        "koi8-u",
    }
)


def _file_has_strict_eol_mismatch(
    file_path: Path,
    cfg: CsvImportConfig,
    *,
    prefix_already_clean: bool = False,
    cancel: CancelToken | None = None,
) -> bool:
    """Check the full file when `line_terminator` is explicit (`\\n` or `\\r\\n`).

    Uses a C-speed binary fast path first (zero `\\r` bytes for LF, or every `\\r` paired with
    `\\n` for CRLF) and only falls back to quote-aware `str.find()` streaming inspection when
    candidate conflicting newline bytes actually exist past the 64 KB prefix.
    """
    eol = cfg.line_terminator
    if eol == "auto":
        return False
    if eol == "\r":
        return True

    norm_enc = cfg.encoding.strip().lower().replace("_", "-")
    try:
        actual_size = file_path.stat().st_size
    except OSError:
        return True
    if actual_size == 0:
        return False
    if prefix_already_clean and actual_size <= _FAST_IMPORT_PREFIX_BYTES:
        return False

    # Fast binary scan for ASCII-compatible encodings (~GB/s in C)
    if norm_enc in _ASCII_COMPATIBLE_ENCODINGS:
        suspicious_found = False
        prev_ended_cr = False
        try:
            with open(file_path, "rb") as fh:
                while True:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    chunk = fh.read(1024 * 1024)
                    if not chunk:
                        break
                    if eol == "\n":
                        if b"\r" in chunk:
                            suspicious_found = True
                            break
                    else:  # eol == "\r\n"
                        cr_cnt = chunk.count(b"\r")
                        lf_cnt = chunk.count(b"\n")
                        crlf_cnt = chunk.count(b"\r\n")
                        cross_crlf = 1 if (prev_ended_cr and chunk[0:1] == b"\n") else 0
                        # Any CR at end of previous chunk without leading LF is a bare CR
                        if prev_ended_cr and not cross_crlf:
                            suspicious_found = True
                            break
                        ends_cr = chunk[-1:] == b"\r"
                        unpaired_cr = cr_cnt - crlf_cnt - (1 if ends_cr else 0)
                        unpaired_lf = lf_cnt - crlf_cnt - cross_crlf
                        if unpaired_cr != 0 or unpaired_lf != 0:
                            suspicious_found = True
                            break
                        prev_ended_cr = ends_cr
                if not suspicious_found and eol == "\r\n" and prev_ended_cr:
                    suspicious_found = True
        except OSError:
            return True
        if not suspicious_found:
            return False
        if cfg.quote_char is None:
            return True

    # Candidate conflicting newline (or UTF-16/32): C-speed str.find() quote-aware scan
    try:
        decoder = codecs.getincrementaldecoder(norm_enc)(errors="replace")
    except LookupError:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    in_quotes = False
    at_field_start = True
    first_chunk = True
    pending_tail = ""
    delim = cfg.delimiter
    qchar = cfg.quote_char
    try:
        with open(file_path, "rb") as fh:
            while True:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                raw = fh.read(256 * 1024)
                eof = not raw
                text = decoder.decode(raw, final=eof)
                if first_chunk:
                    first_chunk = False
                    if norm_enc in _BOM_ENCODINGS and text.startswith("\ufeff"):
                        text = text[1:]
                if pending_tail:
                    text = pending_tail + text
                    pending_tail = ""
                if not eof and text.endswith("\r"):
                    pending_tail = "\r"
                    text = text[:-1]

                n = len(text)
                i = 0
                next_cr = -2
                next_lf = -2
                next_q = -2
                while i < n:
                    if in_quotes:
                        assert qchar is not None
                        pos = text.find(qchar, i)
                        if pos == -1:
                            i = n
                            break
                        if pos == n - 1 and not eof:
                            # Hold trailing quote across chunk boundary in case next char is quote
                            pending_tail = qchar + pending_tail
                            i = n
                            break
                        if pos + 1 < n and text[pos + 1] == qchar:
                            i = pos + 2
                            continue
                        in_quotes = False
                        at_field_start = False
                        i = pos + 1
                        continue

                    if next_cr < i and next_cr != -1:
                        next_cr = text.find("\r", i)
                    if next_lf < i and next_lf != -1:
                        next_lf = text.find("\n", i)
                    if qchar is not None:
                        if next_q < i and next_q != -1:
                            next_q = text.find(qchar, i)
                    else:
                        next_q = -1

                    pos = n
                    if next_cr != -1 and next_cr < pos:
                        pos = next_cr
                    if next_lf != -1 and next_lf < pos:
                        pos = next_lf
                    if next_q != -1 and next_q < pos:
                        pos = next_q

                    if pos == n:
                        at_field_start = text[-1] == delim
                        i = n
                        break

                    if pos == next_q:
                        is_start = at_field_start if pos == i else (text[pos - 1] == delim)
                        if is_start:
                            in_quotes = True
                        at_field_start = False
                        i = pos + 1
                    elif pos == next_cr:
                        if pos + 1 < n and text[pos + 1] == "\n":
                            if eol == "\n":
                                return True
                            at_field_start = True
                            i = pos + 2
                            continue
                        # Bare CR outside quotes mismatches both "\n" and "\r\n"
                        return True
                    else:  # pos == next_lf
                        if eol == "\r\n":
                            return True
                        at_field_start = True
                        i = pos + 1

                if eof:
                    break
    except OSError:
        return True
    return False


def _gang2_needs_explicit_eol(
    cfg: CsvImportConfig,
    file_path: Path,
    *,
    cancel: CancelToken | None = None,
    strict_eol_mismatch: bool | None = None,
) -> bool:
    """Return True if Gang-2 needs the explicit-EOL state machine instead of C csv.reader."""
    if cfg.line_terminator == "auto":
        return False
    if cfg.line_terminator == "\r":
        return True
    if strict_eol_mismatch is not None:
        return strict_eol_mismatch
    return _file_has_strict_eol_mismatch(file_path, cfg, cancel=cancel)


def _pa_field_to_polars_for_fast_import(arrow_type: pa.DataType) -> pl.DataType:
    if pa.types.is_integer(arrow_type):
        return pl.Int64()
    if pa.types.is_floating(arrow_type):
        return pl.Float64()
    return pl.String()


def _choose_fast_import_backend(
    cfg: CsvImportConfig,
    file_path: Path,
    total_bytes: int,
    memory_mode: MemoryMode,
    min_free_ram_bytes: int | None = None,
    *,
    cancel: CancelToken | None = None,
    strict_eol_mismatch_out: list[bool] | None = None,
) -> tuple[FastImportBackend | None, bool]:
    """Select Gang-1 fast-import backend (``'polars'`` or ``'pyarrow'``) and quoted-newline hint.

    - Standard UTF-8 files (Polars or PyArrow) and clean single-byte CP1252/Latin-1/ISO-8859-15
      files (PyArrow via streaming UTF-8 transcoding) with ``auto``, ``\\n``, or ``\\r\\n`` are
      eligible unless the 64 KB prefix shows NUL bytes, bare CR, invalid bytes, or strict
      explicit-EOL mismatches.
    - ``"auto"`` / ``"turbo"`` use Polars Multi-Core when the UTF-8 file fits comfortably in
      available RAM; ``"eco"``, huge files, and transcoded CP1252/Latin-1 files use PyArrow C++
      streaming with constant O(1) memory.
    """
    if cancel is not None:
        cancel.raise_if_cancelled()
    if total_bytes <= 0:
        return None, False
    norm_enc = cfg.encoding.strip().lower().replace("_", "-")
    is_utf8 = norm_enc in _FAST_IMPORT_ENCODINGS
    is_transcode = (not is_utf8) and (norm_enc in _TRANSCODE_FAST_ENCODINGS)
    if not (is_utf8 or is_transcode):
        return None, False
    if cfg.line_terminator not in ("auto", "\n", "\r\n"):
        return None, False
    if len(cfg.delimiter) != 1 or (cfg.quote_char is not None and len(cfg.quote_char) != 1):
        return None, False

    effective_min_ram = (
        _FAST_IMPORT_MIN_FREE_RAM if min_free_ram_bytes is None else min_free_ram_bytes
    )
    try:
        avail = int(psutil.virtual_memory().available)
    except (psutil.Error, OSError):
        return None, False

    pyarrow_min_ram = min(effective_min_ram, _FAST_IMPORT_ECO_MIN_FREE_RAM)
    if avail < pyarrow_min_ram:
        return None, False

    # Quick 64 KB prefix check: reject NUL, bare CR, invalid bytes, or strict EOL edge cases
    try:
        with open(file_path, "rb") as fh:
            prefix = fh.read(_FAST_IMPORT_PREFIX_BYTES)
    except OSError:
        return None, False

    is_truncated = total_bytes > len(prefix)
    if b"\x00" in prefix or _has_bare_cr(prefix, is_truncated=is_truncated):
        return None, False
    if is_utf8:
        try:
            text = prefix.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            # Allow split multi-byte char at the exact 64 KB boundary
            try:
                text = prefix[:-4].decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                return None, False
        if text.startswith("\ufeff"):
            text = text[1:]
    else:
        try:
            text = prefix.decode(norm_enc, errors="strict")
        except (UnicodeDecodeError, LookupError):
            return None, False

    if is_truncated and text.endswith("\r"):
        text = text[:-1]

    has_bare_cr, has_bare_lf, has_crlf, has_quoted_newline = _inspect_text_eol_flags(
        text, cfg.delimiter, cfg.quote_char
    )
    if has_bare_cr:
        if strict_eol_mismatch_out is not None and cfg.line_terminator in ("\n", "\r\n"):
            strict_eol_mismatch_out.append(True)
        return None, False
    if _requires_strict_eol_parser(
        cfg.line_terminator,
        has_bare_cr=has_bare_cr,
        has_bare_lf=has_bare_lf,
        has_crlf=has_crlf,
    ):
        if strict_eol_mismatch_out is not None and cfg.line_terminator in ("\n", "\r\n"):
            strict_eol_mismatch_out.append(True)
        return None, False
    if cfg.line_terminator in ("\n", "\r\n"):
        eol_mismatch = _file_has_strict_eol_mismatch(
            file_path, cfg, prefix_already_clean=True, cancel=cancel
        )
        if strict_eol_mismatch_out is not None:
            strict_eol_mismatch_out.append(eol_mismatch)
        if eol_mismatch:
            return None, False
    if _prefix_has_jagged_rows(
        text,
        cfg.delimiter,
        cfg.quote_char,
        skip_rows=cfg.skip_rows,
        is_truncated=is_truncated,
    ):
        return None, False
    if not is_truncated and cfg.quote_char is not None:
        in_quotes_eof, _ = advance_quote_state(text, cfg.delimiter, cfg.quote_char)
        if in_quotes_eof:
            return None, False

    polars_max_bytes = compute_polars_max_file_bytes(
        all_as_text=cfg.all_as_text,
        available_bytes=avail,
        small_file_floor=_FAST_IMPORT_POLARS_SMALL_FILE_BYTES,
    )
    can_use_polars = (
        is_utf8
        and memory_mode != "eco"
        and avail >= effective_min_ram
        and total_bytes <= polars_max_bytes
    )
    if can_use_polars:
        # Phase 53c (Option D): for large files (> max(64 MiB, headroom / 12)), run O(1)-RAM
        # C-byte quote parity pre-scan before Polars to prevent 10-13x spikes / Rust OOM aborts.
        safe_for_polars, _reason = prescan_utf8_quote_safety(
            file_path,
            cfg.quote_char,
            total_bytes,
            cancel=cancel,
            available_bytes=avail,
        )
        if safe_for_polars:
            return "polars", has_quoted_newline
        # Odd quote count or >=4 MiB unclosed quote / giant line -> route directly to Gang 2.
        return None, has_quoted_newline

    can_use_pyarrow = cfg.delimiter.isascii() and (
        cfg.quote_char is None or cfg.quote_char.isascii()
    )
    if can_use_pyarrow:
        return "pyarrow", has_quoted_newline

    return None, False


def _can_use_polars_fast_import(
    cfg: CsvImportConfig,
    file_path: Path,
    total_bytes: int,
    memory_mode: MemoryMode,
    min_free_ram_bytes: int | None = None,
) -> bool:
    """Return True if Gang-1 fast import (Polars or PyArrow streaming) is safe & eligible."""
    backend, _ = _choose_fast_import_backend(
        cfg=cfg,
        file_path=file_path,
        total_bytes=total_bytes,
        memory_mode=memory_mode,
        min_free_ram_bytes=min_free_ram_bytes,
    )
    return backend is not None


def _read_fast_import_first_row(
    cfg: CsvImportConfig,
    file_path: Path,
    *,
    cancel: CancelToken | None = None,
    max_bytes: int = _FAST_IMPORT_FIRST_ROW_MAX_BYTES,
) -> tuple[list[str] | None, bool, int]:
    """Read header/first row via csv.reader and report embedded newlines & skip/header NULs.

    Bounded to `max_bytes` (default 4 MiB) and cooperative `cancel` so degenerate headerless
    or huge-skip files cleanly fall back to Gang-2 instead of reading gigabytes.
    Returns ``(cleaned_first_row, had_multiline, skip_and_header_nul_count)``.
    When ``cfg.has_header`` is False, NULs in the returned first data row are excluded from
    ``skip_and_header_nul_count`` so Gang-1 data batches do not double-count them.
    """
    class _FirstRowLimitExceeded(Exception):
        pass

    try:
        with open(file_path, encoding=cfg.encoding, errors="replace", newline="") as h_fh:
            cur_row_nuls = 0
            chars_read = 0
            line_num = 0

            def _sanitized_lines() -> Iterator[str]:
                nonlocal cur_row_nuls, chars_read, line_num
                while True:
                    if (line_num & 255) == 0 and cancel is not None:
                        cancel.raise_if_cancelled()
                    rem = max_bytes - chars_read
                    if rem <= 0:
                        raise _FirstRowLimitExceeded
                    line = h_fh.readline(rem + 1)
                    if not line:
                        break
                    chars_read += len(line)
                    line_num += 1
                    if chars_read > max_bytes and not line.endswith(("\n", "\r")):
                        raise _FirstRowLimitExceeded
                    if "\x00" in line:
                        cur_row_nuls += line.count("\x00")
                        line = line.replace("\x00", "\ufffd")
                    yield line

            if cfg.quote_char is None:
                h_reader = csv.reader(
                    _sanitized_lines(),
                    delimiter=cfg.delimiter,
                    quoting=csv.QUOTE_NONE,
                    strict=False,
                )
            else:
                h_reader = csv.reader(
                    _sanitized_lines(),
                    delimiter=cfg.delimiter,
                    quotechar=cfg.quote_char,
                    quoting=csv.QUOTE_MINIMAL,
                    strict=False,
                )
            skipped_h = 0
            had_multiline = False
            skip_and_header_nuls = 0
            for h_row in h_reader:
                row_nuls = cur_row_nuls
                cur_row_nuls = 0
                if skipped_h < cfg.skip_rows:
                    skip_and_header_nuls += row_nuls
                    if any(("\n" in c or "\r" in c) for c in h_row):
                        had_multiline = True
                    skipped_h += 1
                    continue
                if cfg.has_header:
                    skip_and_header_nuls += row_nuls
                    if any(("\n" in c or "\r" in c) for c in h_row):
                        had_multiline = True
                cleaned = [
                    (c.lstrip("\ufeff") if i == 0 else c).strip() for i, c in enumerate(h_row)
                ]
                return cleaned, had_multiline, skip_and_header_nuls
    except (_FirstRowLimitExceeded, OSError, csv.Error):
        return None, False, 0
    return None, False, 0


def _count_suspicious_multiline_polars(s: pl.Series, *, can_have_multiline: bool) -> int:
    """Count cells exceeding `SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD` line breaks via SIMD."""
    if not can_have_multiline or s.dtype != pl.String or s.len() == 0:
        return 0
    lengths = s.str.len_bytes()
    max_len = lengths.max()
    if not isinstance(max_len, int) or max_len <= SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD:
        return 0
    long_cells = s.filter(lengths > SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD)
    if long_cells.len() == 0:
        return 0
    if not (
        bool(long_cells.str.contains("\n", literal=True).any())
        or bool(long_cells.str.contains("\r", literal=True).any())
    ):
        return 0
    return int(
        (
            long_cells.str.count_matches(r"\r\n|\n|\r")
            > SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD
        ).sum()
    )


def _try_polars_fast_import(
    cfg: CsvImportConfig,
    file_path: Path,
    total_bytes: int,
    temp_store: TempStore,
    cancel: CancelToken | None,
    progress: ProgressCallback,
    batch_size: int,
    unparsable_overrides_out: dict[str, dict[int, str]] | None = None,
    unparsable_overlay_limit: int = OVERLAY_PROMOTION_THRESHOLD,
    backend: FastImportBackend = "polars",
    has_quoted_newline: bool = False,
    suspicious_multiline_out: list[int] | None = None,
    nul_byte_count_out: list[int] | None = None,
    cell_stats_out: list[tuple[int, int, int, int]] | None = None,
) -> TableSnapshot | None:
    """Gang-1 fast batched import (Polars Multi-Core or PyArrow C++ streaming); None -> Gang-2."""
    if cancel is not None:
        cancel.raise_if_cancelled()

    progress(2, t("engine.importer.turbo_start", name=file_path.name))
    schema_overrides: dict[str, pl.DataType] | None = None
    has_non_auto_overrides = any(t_ov != "auto" for t_ov in cfg.column_types.values())

    lf: pl.LazyFrame | None = None
    pa_reader: pa_csv.CSVStreamingReader | None = None
    pa_source_stream: io.BufferedReader | None = None
    first_pa_batch: pa.RecordBatch | None = None
    raw_headers: list[str] | None = None
    header_nul_count = 0
    pl_schema: dict[str, pl.DataType] = {}
    col_decimal_seps: dict[int, DecimalSeparatorMode] = {}
    norm_enc = cfg.encoding.strip().lower().replace("_", "-")
    needs_transcode = norm_enc in _TRANSCODE_FAST_ENCODINGS

    def _close_pa_resources() -> None:
        nonlocal pa_reader, pa_source_stream
        if pa_reader is not None:
            pa_reader = None
            pa.default_memory_pool().release_unused()
        if pa_source_stream is not None:
            try:
                pa_source_stream.close()
            except OSError:
                pass
            pa_source_stream = None

    if backend == "pyarrow":
        first_row, had_multiline, header_nul_count = _read_fast_import_first_row(
            cfg, file_path, cancel=cancel
        )
        if first_row is None or len(first_row) == 0 or had_multiline:
            return None
        if cfg.has_header:
            raw_headers = first_row
        num_cols = len(first_row)
        pa_col_names = [f"__pa_{i}" for i in range(num_cols)]
        pa_skip_rows = cfg.skip_rows + (1 if cfg.has_header else 0)

        pa_col_types: dict[str, pa.DataType] | None = None
        if cfg.all_as_text:
            pa_col_types = {name: pa.string() for name in pa_col_names}
        elif has_non_auto_overrides:
            pa_col_types = {
                name: pa.string()
                for idx, name in enumerate(pa_col_names)
                if cfg.column_types.get(idx, "auto") != "auto"
            }

        try:
            read_opts = pa_csv.ReadOptions(
                use_threads=True,
                block_size=2 * 1024 * 1024,
                skip_rows=pa_skip_rows,
                column_names=pa_col_names,
            )
            parse_opts = pa_csv.ParseOptions(
                delimiter=cfg.delimiter,
                quote_char=False if cfg.quote_char is None else cfg.quote_char,
                double_quote=cfg.quote_char is not None,
                newlines_in_values=(cfg.quote_char is not None),
                ignore_empty_lines=False,
            )
            convert_opts = pa_csv.ConvertOptions(
                column_types=pa_col_types,
                null_values=[""],
                true_values=[],
                false_values=[],
                strings_can_be_null=False,
                quoted_strings_can_be_null=False,
                timestamp_parsers=[],
                auto_dict_encode=False,
            )
            pa_input: Path | io.BufferedReader
            if needs_transcode:
                raw_fh = open(file_path, "rb", buffering=0)
                try:
                    transcoder = _Utf8TranscodingStream(raw_fh, norm_enc, cancel=cancel)
                    pa_source_stream = io.BufferedReader(
                        transcoder, buffer_size=_TRANSCODE_CHUNK_BYTES
                    )
                except BaseException:
                    raw_fh.close()
                    raise
                pa_input = pa_source_stream
            else:
                pa_input = file_path
            pa_reader = pa_csv.open_csv(
                pa_input,
                read_options=read_opts,
                parse_options=parse_opts,
                convert_options=convert_opts,
            )
            # Reject binary or temporal columns (e.g. time32 turning "12:30" into "12:30:00")
            # inferred by PyArrow in block 0; route to Gang-2 for lossless preservation.
            if any(
                pa.types.is_binary(field.type)
                or pa.types.is_large_binary(field.type)
                or pa.types.is_temporal(field.type)
                for field in pa_reader.schema
            ):
                _close_pa_resources()
                return None
            pl_schema = {
                field.name: _pa_field_to_polars_for_fast_import(field.type)
                for field in pa_reader.schema
            }
            if has_non_auto_overrides and any(
                cfg.column_types.get(i, "auto") in ("integer", "float", "number")
                for i in range(len(pl_schema))
            ):
                for _peek_batch in pa_reader:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    if _peek_batch.num_rows > 0:
                        first_pa_batch = _peek_batch
                        break
                if first_pa_batch is not None:
                    sample_rows = min(first_pa_batch.num_rows, 2048)
                    for c_i in range(len(pl_schema)):
                        if cfg.column_types.get(c_i, "auto") in ("integer", "float", "number"):
                            c_vals = [
                                v
                                for v in first_pa_batch.column(c_i)
                                .slice(0, sample_rows)
                                .to_pylist()
                                if v is not None and str(v).strip()
                            ][:512]
                            if any(("." in str(v) or "," in str(v)) for v in c_vals):
                                col_decimal_seps[c_i] = detect_column_decimal_separator(
                                    c_vals, "auto"
                                )
        except (pa.ArrowException, OSError, ValueError):
            _close_pa_resources()
            if cancel is not None:
                cancel.raise_if_cancelled()
            return None
        except BaseException:
            _close_pa_resources()
            raise
    else:
        try:
            if not cfg.all_as_text and has_non_auto_overrides:
                # Read header schema only so overridden columns (text / date_* / number / integer /
                # float) are forced to raw pl.String during scanning — preserving leading zeros in
                # forced-"text" columns and raw locale strings for date/number parsers while "auto"
                # columns still use full Polars type inference.
                probe_lf = pl.scan_csv(
                    file_path,
                    separator=cfg.delimiter,
                    quote_char=cfg.quote_char,
                    has_header=cfg.has_header,
                    skip_rows=cfg.skip_rows,
                    encoding="utf8",
                    infer_schema_length=0,
                    truncate_ragged_lines=False,
                    ignore_errors=False,
                    try_parse_dates=False,
                )
                probe_names = list(probe_lf.collect_schema().keys())
                schema_overrides = {
                    orig_name: pl.String()
                    for idx, orig_name in enumerate(probe_names)
                    if cfg.column_types.get(idx, "auto") != "auto"
                }

            lf = pl.scan_csv(
                file_path,
                separator=cfg.delimiter,
                quote_char=cfg.quote_char,
                has_header=cfg.has_header,
                skip_rows=cfg.skip_rows,
                encoding="utf8",
                infer_schema_length=0 if cfg.all_as_text else 65_536,
                schema_overrides=schema_overrides,
                truncate_ragged_lines=False,
                ignore_errors=False,
                try_parse_dates=False,
            )
            pl_schema = dict(lf.collect_schema())

            # Preserve exact Boolean-like string casing ("TRUE", "FALSE", "True", "False"):
            # Polars infers pl.Boolean and cast(pl.String) would lowercase to "true"/"false".
            if not cfg.all_as_text:
                bool_cols = [
                    orig_name
                    for orig_name, dt in pl_schema.items()
                    if dt == pl.Boolean
                ]
                if bool_cols:
                    merged_overrides = dict(schema_overrides) if schema_overrides else {}
                    for col_name in bool_cols:
                        merged_overrides[col_name] = pl.String()
                    schema_overrides = merged_overrides
                    lf = pl.scan_csv(
                        file_path,
                        separator=cfg.delimiter,
                        quote_char=cfg.quote_char,
                        has_header=cfg.has_header,
                        skip_rows=cfg.skip_rows,
                        encoding="utf8",
                        infer_schema_length=65_536,
                        schema_overrides=schema_overrides,
                        truncate_ragged_lines=False,
                        ignore_errors=False,
                        try_parse_dates=False,
                    )
                    pl_schema = dict(lf.collect_schema())
                    if any(dt == pl.Boolean for dt in pl_schema.values()):
                        return None

            if has_non_auto_overrides:
                num_override_cols = [
                    (c_i, orig_name)
                    for c_i, orig_name in enumerate(pl_schema.keys())
                    if cfg.column_types.get(c_i, "auto") in ("integer", "float", "number")
                ]
                if num_override_cols:
                    sample_df = (
                        lf.select(
                            [
                                pl.col(orig_name).cast(pl.String, strict=False)
                                for _, orig_name in num_override_cols
                            ]
                        )
                        .head(2048)
                        .collect()
                    )
                    for c_i, orig_name in num_override_cols:
                        c_vals = [
                            v
                            for v in sample_df[orig_name].drop_nulls().to_list()
                            if str(v).strip()
                        ][:512]
                        col_decimal_seps[c_i] = detect_column_decimal_separator(c_vals, "auto")
        except (pl.exceptions.PolarsError, OSError, ValueError):
            return None

        # Read exact raw header cells directly so empty/duplicate headers match Gang-2
        # (instead of exposing Polars' internal `_duplicated_0` suffixes) and count/sanitize
        # NUL bytes in skipped or header rows past the 64 KB fast-import prefix.
        if cfg.has_header or cfg.skip_rows > 0:
            first_row_polars, _, header_nul_count = _read_fast_import_first_row(
                cfg, file_path, cancel=cancel
            )
            if first_row_polars is None:
                return None
            if cfg.has_header:
                raw_headers = first_row_polars

    if len(pl_schema) == 0:
        _close_pa_resources()
        return None

    # Normalize column headers & dtypes to match Gang-2 schema contract (Int64 / Float64 / String)
    headers: list[str] = []
    physical_names: list[str] = []
    cast_exprs: list[pl.Expr] = []
    col_types: list[pa.DataType] = []
    auto_number_indices: set[int] = set()
    auto_infer_trimmed_indices: set[int] = set()
    numeric_override_indices: set[int] = set()
    widened_to_text_cols: set[int] = set()
    col_unparsable: dict[int, dict[int, str]] = {}

    col_prefix = t("common.column_prefix")
    for idx, (orig_name, dt) in enumerate(pl_schema.items()):
        p_name = f"c{idx}"
        physical_names.append(p_name)
        if cfg.has_header:
            if raw_headers is not None and idx < len(raw_headers):
                clean = raw_headers[idx]
            else:
                clean_orig = orig_name
                if "\x00" in clean_orig:
                    header_nul_count += clean_orig.count("\x00")
                    clean_orig = clean_orig.replace("\x00", "\ufffd")
                clean = clean_orig.lstrip("\ufeff").strip()
            headers.append(clean if clean else f"{col_prefix}_{idx + 1}")
        else:
            headers.append(f"{col_prefix}_{idx + 1}")

        raw_str_expr = pl.col(orig_name).cast(pl.String, strict=False)
        if pa_reader is None or pl_schema.get(orig_name) == pl.Null:
            # Parity with PyArrow (`strings_can_be_null=False`) & Gang-2 (`csv.reader`):
            # unquoted empty cells (including all-null PyArrow columns) become "" in String columns.
            raw_str_expr = raw_str_expr.fill_null("")
        if cfg.trim_whitespace:
            raw_str_expr = raw_str_expr.str.strip_chars()

        col_override = cfg.column_types.get(idx, "auto")
        eff_sep = col_decimal_seps.get(idx, "auto")
        date_mode = import_column_type_to_date_mode(col_override)
        if date_mode is not None:
            dt_expr = build_parse_datetime_expr(orig_name, date_mode)
            fmt_expr = format_datetime_expr(dt_expr, target_format=cfg.import_date_target_format)
            cast_exprs.append(pl.coalesce([fmt_expr, raw_str_expr]).alias(p_name))
            col_types.append(pa.string())
        elif col_override == "integer":
            cast_exprs.append(
                build_parse_int_expr(pl.col(orig_name), decimal_separator=eff_sep).alias(p_name)
            )
            cast_exprs.append(raw_str_expr.alias(f"__raw_{idx}"))
            col_types.append(pa.int64())
            numeric_override_indices.add(idx)
        elif col_override == "float":
            cast_exprs.append(
                build_parse_float_expr(pl.col(orig_name), decimal_separator=eff_sep).alias(p_name)
            )
            cast_exprs.append(raw_str_expr.alias(f"__raw_{idx}"))
            col_types.append(pa.float64())
            numeric_override_indices.add(idx)
        elif col_override == "number":
            cast_exprs.append(
                build_parse_float_expr(pl.col(orig_name), decimal_separator=eff_sep).alias(p_name)
            )
            cast_exprs.append(
                build_parse_int_expr(pl.col(orig_name), decimal_separator=eff_sep).alias(
                    f"__int_{idx}"
                )
            )
            cast_exprs.append(raw_str_expr.alias(f"__raw_{idx}"))
            col_types.append(pa.int64())
            auto_number_indices.add(idx)
            numeric_override_indices.add(idx)
        elif col_override == "text" or cfg.all_as_text:
            cast_exprs.append(raw_str_expr.alias(p_name))
            col_types.append(pa.string())
        elif dt.is_integer():
            cast_exprs.append(pl.col(orig_name).cast(pl.Int64, strict=True).alias(p_name))
            col_types.append(pa.int64())
        elif dt.is_float():
            cast_exprs.append(pl.col(orig_name).cast(pl.Float64, strict=True).alias(p_name))
            col_types.append(pa.float64())
        else:
            cast_exprs.append(raw_str_expr.alias(p_name))
            col_types.append(pa.string())
            if cfg.trim_whitespace and col_override == "auto":
                auto_infer_trimmed_indices.add(idx)

    group_writers = _ColumnGroupWriterSet(physical_names, col_types, temp_store)
    total_rows = 0
    suspicious_multiline_count = 0
    nul_byte_count = header_nul_count
    oversized_cell_count = 0
    max_cell_chars = 0
    max_row_bytes = 0
    truncated_cell_count = 0
    max_cell_limit: int | None = (
        int(cfg.max_cell_chars)
        if (cfg.max_cell_chars is not None and cfg.max_cell_chars > 0)
        else None
    )
    if headers:
        hdr_row_bytes = 0
        for h_i, h_val in enumerate(headers):
            h_len = len(h_val)
            if max_cell_limit is not None and h_len > max_cell_limit:
                headers[h_i] = h_val[:max_cell_limit]
                h_len = max_cell_limit
                truncated_cell_count += 1
            if h_len > max_cell_chars:
                max_cell_chars = h_len
            if h_len > OVERSIZED_CELL_DIAGNOSTIC_CHARS:
                oversized_cell_count += 1
            hdr_row_bytes += len(headers[h_i].encode("utf-8"))
        if hdr_row_bytes > max_row_bytes:
            max_row_bytes = hdr_row_bytes
    est_processed_bytes = 0
    last_reported_pct = 2
    total_bytes_safe = max(total_bytes, 1)
    can_have_multiline = cfg.quote_char is not None
    direct_pa_text = (
        pa_reader is not None
        and cfg.all_as_text
        and not cfg.trim_whitespace
        and not has_non_auto_overrides
    )

    def _write_df_chunk(chunk_df: pl.DataFrame) -> None:
        nonlocal total_rows, suspicious_multiline_count, nul_byte_count, est_processed_bytes
        nonlocal oversized_cell_count, max_cell_chars, max_row_bytes, truncated_cell_count
        chunk_start = total_rows
        widen_needed = False
        widen_text_overrides: dict[int, dict[int, str]] = {}

        # 0. Guard auto-inferred Float64 columns against non-finite ("inf"/"nan") or >53-bit IDs
        for c_idx, pa_type in enumerate(col_types):
            if (
                pa.types.is_float64(pa_type)
                and cfg.column_types.get(c_idx, "auto") == "auto"
                and c_idx not in auto_infer_trimmed_indices
            ):
                s_flt = chunk_df[physical_names[c_idx]].drop_nulls()
                if s_flt.len() > 0:
                    if not bool(s_flt.is_finite().all()):
                        raise ValueError("Non-finite float in auto-inferred CSV column")
                    if bool((s_flt.abs() > float(_MAX_EXACT_FLOAT_INT)).any()):
                        raise ValueError("Large float/ID in auto-inferred CSV column")

        # 1. Detect unparsable non-empty text cells in numeric-overridden columns
        for c_idx in numeric_override_indices:
            if c_idx in widened_to_text_cols:
                continue
            raw_s = chunk_df[f"__raw_{c_idx}"]
            if raw_s.dtype == pl.String and raw_s.len() > 0:
                if bool(raw_s.str.contains("\x00", literal=True).any()):
                    nul_byte_count += int(raw_s.str.count_matches("\x00", literal=True).sum())
                    raw_s = raw_s.str.replace_all("\x00", "\ufffd", literal=True)
                    chunk_df = chunk_df.with_columns(raw_s.alias(f"__raw_{c_idx}"))
            parsed_s = chunk_df[physical_names[c_idx]]
            col_ov = cfg.column_types.get(c_idx, "auto")
            if col_ov == "number":
                int_s = chunk_df[f"__int_{c_idx}"]
                # Pure integers exceeding Int64 range must NOT silently round to Float64
                overflow_int_mask = int_s.is_null() & raw_s.str.strip_chars().str.contains(
                    _INT_PATTERN
                )
                bad_mask = (
                    raw_s.is_not_null()
                    & (raw_s.str.strip_chars().str.len_chars() > 0)
                    & (parsed_s.is_null() | overflow_int_mask)
                )
            else:
                bad_mask = (
                    raw_s.is_not_null()
                    & (raw_s.str.strip_chars().str.len_chars() > 0)
                    & parsed_s.is_null()
                )
            bad_cnt = int(bad_mask.sum())
            if bad_cnt > 0:
                col_map = col_unparsable.setdefault(c_idx, {})
                bad_indices = bad_mask.arg_true().to_list()
                bad_raw_vals = raw_s.filter(bad_mask).to_list()
                for off, raw_v in zip(bad_indices, bad_raw_vals, strict=True):
                    col_map[chunk_start + int(off)] = str(raw_v)
                if len(col_map) > unparsable_overlay_limit:
                    widened_to_text_cols.add(c_idx)
                    auto_number_indices.discard(c_idx)
                    col_types[c_idx] = pa.string()
                    widen_text_overrides[c_idx] = col_unparsable.pop(c_idx)
                    widen_needed = True

        # 2. Check int64 -> float64 (or string if >53-bit IDs exist) widening for "number" columns
        if auto_number_indices:
            for c_idx in list(auto_number_indices):
                s_col = chunk_df[physical_names[c_idx]]
                s_int = chunk_df[f"__int_{c_idx}"]
                raw_s = chunk_df[f"__raw_{c_idx}"]
                is_overflow_int = s_int.is_null() & raw_s.str.strip_chars().str.contains(
                    _INT_PATTERN
                )
                has_frac = bool((s_col.is_not_null() & s_int.is_null() & (~is_overflow_int)).any())
                if has_frac:
                    has_over53 = bool((s_int.drop_nulls().abs() > _MAX_EXACT_FLOAT_INT).any())
                    if not has_over53 and total_rows > 0:
                        has_over53 = group_writers.column_has_over_53bit_int(c_idx)
                    if has_over53:
                        widened_to_text_cols.add(c_idx)
                        col_types[c_idx] = pa.string()
                        if c_idx in col_unparsable:
                            widen_text_overrides[c_idx] = col_unparsable.pop(c_idx)
                    else:
                        col_types[c_idx] = pa.float64()
                    auto_number_indices.discard(c_idx)
                    widen_needed = True

        # 2b. Re-infer / widen auto columns that Polars scanned as String due to whitespace
        if auto_infer_trimmed_indices:
            for c_idx in list(auto_infer_trimmed_indices):
                s_col = chunk_df[physical_names[c_idx]]
                non_empty = s_col.filter(s_col.is_not_null() & (s_col != ""))
                if chunk_start == 0:
                    if non_empty.len() == 0:
                        auto_infer_trimmed_indices.discard(c_idx)
                    elif _can_parse_series_as_int64(non_empty):
                        col_types[c_idx] = pa.int64()
                        widen_needed = True
                    elif _can_parse_series_as_float64(non_empty):
                        col_types[c_idx] = pa.float64()
                        widen_needed = True
                    else:
                        auto_infer_trimmed_indices.discard(c_idx)
                elif pa.types.is_int64(col_types[c_idx]):
                    if not _can_parse_series_as_int64(non_empty):
                        if _can_parse_series_as_float64(non_empty):
                            col_types[c_idx] = pa.float64()
                        else:
                            col_types[c_idx] = pa.string()
                            auto_infer_trimmed_indices.discard(c_idx)
                        widen_needed = True
                elif pa.types.is_float64(col_types[c_idx]):
                    if not _can_parse_series_as_float64(non_empty):
                        col_types[c_idx] = pa.string()
                        auto_infer_trimmed_indices.discard(c_idx)
                        widen_needed = True

        if widen_needed:
            if total_rows > 0:
                # Guard any Int64 -> Float64 widening against previously written |v| > 2^53 IDs
                for c_idx, new_t in enumerate(col_types):
                    old_t = group_writers.column_schema_type(c_idx)
                    if pa.types.is_float64(new_t) and pa.types.is_int64(old_t):
                        if group_writers.column_has_over_53bit_int(c_idx):
                            col_types[c_idx] = pa.string()
                            if c_idx in numeric_override_indices:
                                widened_to_text_cols.add(c_idx)
                            auto_infer_trimmed_indices.discard(c_idx)
            group_writers.widen_to_types(
                col_types,
                total_rows,
                cancel,
                text_overrides=widen_text_overrides or None,
            )

        arrays: list[pa.Array] = []
        batch_row_bytes_upper = 0
        for idx_c, (p_name, pa_type) in enumerate(zip(physical_names, col_types, strict=True)):
            s_c = chunk_df[p_name]
            if idx_c in widened_to_text_cols:
                raw_s = chunk_df[f"__raw_{idx_c}"]
                col_override = cfg.column_types.get(idx_c, "auto")
                if col_override == "number":
                    int_col = pl.col(f"__int_{idx_c}")
                    flt_col = pl.col(p_name)
                    raw_col = pl.col(f"__raw_{idx_c}")
                    is_ovf = int_col.is_null() & raw_col.str.strip_chars().str.contains(
                        _INT_PATTERN
                    )
                    flt_str = (
                        pl.when(is_ovf)
                        .then(None)
                        .otherwise(flt_col.cast(pl.String, strict=False))
                    )
                    merged_s = chunk_df.select(
                        pl.coalesce(
                            [int_col.cast(pl.String, strict=False), flt_str, raw_col]
                        ).alias("_m")
                    )["_m"]
                else:
                    merged_s = chunk_df.select(
                        pl.coalesce([pl.col(p_name).cast(pl.String, strict=False), raw_s]).alias(
                            "_m"
                        )
                    )["_m"]
                arr = merged_s.to_arrow().cast(pa.string())
            elif idx_c in auto_infer_trimmed_indices and pa.types.is_int64(pa_type):
                num_s = chunk_df.select(
                    pl.when(pl.col(p_name) == "")
                    .then(None)
                    .otherwise(pl.col(p_name))
                    .cast(pl.Int64, strict=True)
                    .alias("_v")
                )["_v"]
                arr = num_s.to_arrow().cast(pa.int64())
            elif idx_c in auto_infer_trimmed_indices and pa.types.is_float64(pa_type):
                num_s = chunk_df.select(
                    pl.when(pl.col(p_name) == "")
                    .then(None)
                    .otherwise(pl.col(p_name))
                    .cast(pl.Float64, strict=True)
                    .alias("_v")
                )["_v"]
                arr = num_s.to_arrow().cast(pa.float64())
            elif idx_c in auto_number_indices and pa.types.is_int64(pa_type):
                arr = chunk_df[f"__int_{idx_c}"].to_arrow().cast(pa.int64())
            elif (
                cfg.column_types.get(idx_c, "auto") == "number"
                and pa.types.is_float64(pa_type)
            ):
                # Mask out >64-bit integer literals so they stay null in Float64 (overlay keeps raw)
                ovf_expr = pl.col(f"__int_{idx_c}").is_null() & pl.col(
                    f"__raw_{idx_c}"
                ).str.strip_chars().str.contains(_INT_PATTERN)
                cleaned_flt = chunk_df.select(
                    pl.when(ovf_expr).then(None).otherwise(pl.col(p_name)).alias("_f")
                )["_f"]
                arr = cleaned_flt.to_arrow().cast(pa.float64())
            else:
                if pa.types.is_string(pa_type) and s_c.dtype == pl.String and s_c.len() > 0:
                    if bool(s_c.str.contains("\x00", literal=True).any()):
                        nul_byte_count += int(s_c.str.count_matches("\x00", literal=True).sum())
                        s_c = s_c.str.replace_all("\x00", "\ufffd", literal=True)
                    if max_cell_limit is not None:
                        s_c, t_cnt = truncate_string_series(s_c, max_cell_limit)
                        truncated_cell_count += t_cnt
                arr = s_c.to_arrow().cast(pa_type)
            if idx_c in widened_to_text_cols and pa.types.is_string(pa_type) and len(arr) > 0:
                s_w = pl.Series("_w", arr)
                if s_w.dtype == pl.String:
                    if bool(s_w.str.contains("\x00", literal=True).any()):
                        nul_byte_count += int(s_w.str.count_matches("\x00", literal=True).sum())
                        s_w = s_w.str.replace_all("\x00", "\ufffd", literal=True)
                        arr = s_w.to_arrow().cast(pa.string())
                    if max_cell_limit is not None:
                        s_w, t_cnt_w = truncate_string_series(s_w, max_cell_limit)
                        if t_cnt_w > 0:
                            truncated_cell_count += t_cnt_w
                            arr = s_w.to_arrow().cast(pa.string())
                    susp_w = _count_suspicious_multiline_polars(
                        s_w, can_have_multiline=can_have_multiline
                    )
                    if susp_w > 0:
                        suspicious_multiline_count += susp_w
                    ov_w, max_cell_chars, max_bw = measure_string_series_cell_stats(
                        s_w,
                        threshold=OVERSIZED_CELL_DIAGNOSTIC_CHARS,
                        current_max_chars=max_cell_chars,
                    )
                    oversized_cell_count += ov_w
                    batch_row_bytes_upper += max_bw
            elif pa.types.is_string(pa_type) and s_c.dtype == pl.String and s_c.len() > 0:
                susp_cnt = _count_suspicious_multiline_polars(
                    s_c, can_have_multiline=can_have_multiline
                )
                if susp_cnt > 0:
                    suspicious_multiline_count += susp_cnt
                ov_s, max_cell_chars, max_bs = measure_string_series_cell_stats(
                    s_c,
                    threshold=OVERSIZED_CELL_DIAGNOSTIC_CHARS,
                    current_max_chars=max_cell_chars,
                )
                oversized_cell_count += ov_s
                batch_row_bytes_upper += max_bs
            else:
                batch_row_bytes_upper += 8
            arrays.append(arr)
        if batch_row_bytes_upper > max_row_bytes:
            max_row_bytes = batch_row_bytes_upper
        est_processed_bytes += sum(int(a.nbytes) for a in arrays)
        group_writers.write_batch(arrays)
        total_rows += chunk_df.height

    def _write_pa_text_chunk(raw_arrays: list[pa.Array], n_rows: int) -> None:
        nonlocal total_rows, suspicious_multiline_count, nul_byte_count, est_processed_bytes
        nonlocal oversized_cell_count, max_cell_chars, max_row_bytes, truncated_cell_count
        out_arrays: list[pa.Array] = []
        batch_row_bytes_upper = 0
        for arr in raw_arrays:
            if not pa.types.is_string(arr.type):
                arr = pc.cast(arr, pa.string())
            if n_rows > 0:
                if bool(pc.any(pc.match_substring(arr, "\x00")).as_py()):
                    nul_byte_count += int(pc.sum(pc.count_substring(arr, "\x00")).as_py() or 0)
                    arr = pc.replace_substring(arr, "\x00", "\ufffd")
                s_col = pl.Series("_col", arr)
                if max_cell_limit is not None:
                    s_col, t_cnt = truncate_string_series(s_col, max_cell_limit)
                    if t_cnt > 0:
                        truncated_cell_count += t_cnt
                        arr = s_col.to_arrow().cast(pa.string())
                ov_pa, max_cell_chars, max_b = measure_string_series_cell_stats(
                    s_col,
                    threshold=OVERSIZED_CELL_DIAGNOSTIC_CHARS,
                    current_max_chars=max_cell_chars,
                )
                oversized_cell_count += ov_pa
                batch_row_bytes_upper += max_b
                if (
                    can_have_multiline
                    and max_b > SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD
                ):
                    susp_cnt = _count_suspicious_multiline_polars(
                        s_col, can_have_multiline=True
                    )
                    if susp_cnt > 0:
                        suspicious_multiline_count += susp_cnt
            out_arrays.append(arr)
        if batch_row_bytes_upper > max_row_bytes:
            max_row_bytes = batch_row_bytes_upper
        est_processed_bytes += sum(int(a.nbytes) for a in out_arrays)
        group_writers.write_batch(out_arrays)
        total_rows += n_rows

    def _iter_morsels() -> Iterator[pl.DataFrame]:
        nonlocal first_pa_batch
        if pa_reader is not None:
            if first_pa_batch is not None:
                df_first = pl.from_arrow(first_pa_batch)
                first_pa_batch = None
                assert isinstance(df_first, pl.DataFrame)
                yield df_first.select(cast_exprs)
            for pa_batch in pa_reader:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                if pa_batch.num_rows == 0:
                    continue
                df_raw = pl.from_arrow(pa_batch)
                assert isinstance(df_raw, pl.DataFrame)
                yield df_raw.select(cast_exprs)
        else:
            assert lf is not None
            yield from lf.select(cast_exprs).collect_batches(
                chunk_size=batch_size,
                lazy=True,
            )

    try:
        if direct_pa_text:
            assert pa_reader is not None
            n_pa_cols = len(physical_names)
            pending_pa: list[pa.RecordBatch] = []
            pending_pa_rows = 0
            for pa_batch in pa_reader:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                b_rows = int(pa_batch.num_rows)
                if b_rows == 0:
                    continue
                if pending_pa_rows == 0 and b_rows == batch_size:
                    _write_pa_text_chunk(
                        [pa_batch.column(ci) for ci in range(n_pa_cols)], b_rows
                    )
                else:
                    pending_pa.append(pa_batch)
                    pending_pa_rows += b_rows
                    if pending_pa_rows >= batch_size:
                        merged_cols = (
                            [pending_pa[0].column(ci) for ci in range(n_pa_cols)]
                            if len(pending_pa) == 1
                            else [
                                pa.concat_arrays([b.column(ci) for b in pending_pa])
                                for ci in range(n_pa_cols)
                            ]
                        )
                        merged_len = pending_pa_rows
                        pending_pa.clear()
                        pending_pa_rows = 0
                        offset = 0
                        while merged_len - offset >= batch_size:
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            slice_arrs = [
                                col.slice(offset, batch_size) for col in merged_cols
                            ]
                            _write_pa_text_chunk(slice_arrs, batch_size)
                            offset += batch_size
                        rem = merged_len - offset
                        if rem > 0:
                            rem_arrs = [col.slice(offset, rem) for col in merged_cols]
                            pending_pa.append(
                                pa.RecordBatch.from_arrays(rem_arrs, schema=pa_batch.schema)
                            )
                            pending_pa_rows = rem

                pct = min(
                    99,
                    max(
                        last_reported_pct,
                        int((est_processed_bytes * 95) // total_bytes_safe),
                    ),
                )
                last_reported_pct = pct
                progress(pct, t("engine.importer.turbo_progress", rows=total_rows))
                if cancel is not None:
                    cancel.raise_if_cancelled()

            if pending_pa_rows > 0:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                tail_cols = (
                    [pending_pa[0].column(ci) for ci in range(n_pa_cols)]
                    if len(pending_pa) == 1
                    else [
                        pa.concat_arrays([b.column(ci) for b in pending_pa])
                        for ci in range(n_pa_cols)
                    ]
                )
                _write_pa_text_chunk(tail_cols, pending_pa_rows)
                pending_pa.clear()
        else:
            pending_dfs: list[pl.DataFrame] = []
            pending_rows = 0
            for morsel in _iter_morsels():
                if cancel is not None:
                    cancel.raise_if_cancelled()
                if morsel.height == 0:
                    continue

                if pending_rows == 0 and morsel.height == batch_size:
                    _write_df_chunk(morsel)
                else:
                    pending_dfs.append(morsel)
                    pending_rows += morsel.height
                    if pending_rows >= batch_size:
                        combined = (
                            pending_dfs[0]
                            if len(pending_dfs) == 1
                            else pl.concat(pending_dfs, rechunk=False)
                        )
                        pending_dfs.clear()
                        pending_rows = 0
                        offset = 0
                        while combined.height - offset >= batch_size:
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            _write_df_chunk(combined.slice(offset, batch_size))
                            offset += batch_size
                        rem = combined.height - offset
                        if rem > 0:
                            pending_dfs.append(combined.slice(offset, rem))
                            pending_rows = rem

                pct = min(
                    99,
                    max(
                        last_reported_pct,
                        int((est_processed_bytes * 95) // total_bytes_safe),
                    ),
                )
                last_reported_pct = pct
                progress(pct, t("engine.importer.turbo_progress", rows=total_rows))
                if cancel is not None:
                    cancel.raise_if_cancelled()

            if pending_rows > 0:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                tail_df = (
                    pending_dfs[0]
                    if len(pending_dfs) == 1
                    else pl.concat(pending_dfs, rechunk=False)
                )
                pending_dfs.clear()
                _write_df_chunk(tail_df)

        group_writers.close_all()
    except (pl.exceptions.PolarsError, pa.ArrowException, OSError, ValueError):
        group_writers.abort_all()
        if cancel is not None:
            cancel.raise_if_cancelled()
        return None
    except BaseException:
        group_writers.abort_all()
        raise
    finally:
        _close_pa_resources()

    if unparsable_overrides_out is not None:
        for c_idx, row_map in col_unparsable.items():
            if row_map and c_idx < len(physical_names):
                unparsable_overrides_out[physical_names[c_idx]] = row_map
    if suspicious_multiline_out is not None:
        suspicious_multiline_out.append(suspicious_multiline_count)
    if nul_byte_count_out is not None:
        nul_byte_count_out.append(nul_byte_count)
    if cell_stats_out is not None:
        cell_stats_out.append(
            (oversized_cell_count, max_cell_chars, max_row_bytes, truncated_cell_count)
        )

    progress(100, t("engine.importer.turbo_done", rows=total_rows))
    column_refs = tuple(
        ColumnRef(
            col_id=p_name,
            name=name,
            ipc_path=group_writers.path_for_column(idx),
            physical_name=p_name,
            dtype=_pa_type_to_polars(dtype),
            is_date=(
                import_column_type_to_date_mode(cfg.column_types.get(idx, "auto")) is not None
            ),
        )
        for idx, (name, p_name, dtype) in enumerate(
            zip(headers, physical_names, col_types, strict=True)
        )
    )
    return TableSnapshot(
        description=t("engine.importer.turbo_opened", name=file_path.name),
        physical_row_count=total_rows,
        columns=column_refs,
        base_row_ids_path=None,
        total_rows=total_rows,
        view_row_ids_path=None,
        visible_rows=total_rows,
    )


def _iter_csv_reader_with_diagnostics(
    line_iter: Iterator[str],
    *,
    delimiter: str,
    quote_char: str,
    stream_stats: RawCsvStreamStats,
) -> Iterator[list[str]]:
    """Wrap C `csv.reader` to track suspicious multiline cells and unclosed quotes at EOF."""
    cur_row_lines: list[str] = []
    cur_row_chars = 0
    folded_state: tuple[bool, bool] | None = None

    def _tracking_lines() -> Iterator[str]:
        nonlocal cur_row_chars, folded_state
        for line in line_iter:
            cur_row_chars += len(line)
            if folded_state is not None:
                folded_state = advance_quote_state(
                    line, delimiter, quote_char, folded_state[0], folded_state[1]
                )
            elif cur_row_chars > _MAX_RAW_ROW_BUFFER_CHARS:
                in_q, at_start = False, True
                for prev in cur_row_lines:
                    in_q, at_start = advance_quote_state(
                        prev, delimiter, quote_char, in_q, at_start
                    )
                folded_state = advance_quote_state(line, delimiter, quote_char, in_q, at_start)
                cur_row_lines.clear()
            else:
                cur_row_lines.append(line)
            yield line

    raw_reader = csv.reader(
        _tracking_lines(),
        delimiter=delimiter,
        quotechar=quote_char,
        quoting=csv.QUOTE_MINIMAL,
        strict=False,
    )
    last_row_lines: list[str] = []
    last_folded_state: tuple[bool, bool] | None = None
    prev_line_num = 0

    for row in raw_reader:
        line_span = raw_reader.line_num - prev_line_num
        prev_line_num = raw_reader.line_num
        if line_span > SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD:
            for cell in row:
                if (
                    len(cell) > SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD
                    and _count_cell_newlines(cell) > SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD
                ):
                    stream_stats.suspicious_multiline_cell_count += 1
        last_row_lines = cur_row_lines
        last_folded_state = folded_state
        cur_row_lines = []
        cur_row_chars = 0
        folded_state = None
        yield row

    if last_folded_state is not None:
        if last_folded_state[0]:
            stream_stats.unclosed_quote_at_eof = True
    elif last_row_lines:
        in_q, at_start = False, True
        for seg in last_row_lines:
            in_q, at_start = advance_quote_state(seg, delimiter, quote_char, in_q, at_start)
        if in_q:
            stream_stats.unclosed_quote_at_eof = True


def _iter_explicit_eol_with_multiline_stats(
    rows: Iterator[list[str]],
    stream_stats: RawCsvStreamStats,
) -> Iterator[list[str]]:
    """Forward explicit-EOL rows while counting cells exceeding the multiline threshold."""
    for row in rows:
        for cell in row:
            if (
                len(cell) > SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD
                and _count_cell_newlines(cell) > SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD
            ):
                stream_stats.suspicious_multiline_cell_count += 1
        yield row


@contextmanager
def open_raw_csv_rows(
    cfg: CsvImportConfig,
    *,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    report_progress: bool = True,
    stream_stats: RawCsvStreamStats | None = None,
    strict_eol_mismatch: bool | None = None,
) -> Iterator[Iterator[list[str]]]:
    """Open a fault-tolerant streaming row iterator over a raw CSV file.

    Shared by Gang-2 normal import and Phase 34's streaming jagged-row repair solver.
    """
    file_path = Path(cfg.path)
    total_bytes = file_path.stat().st_size
    norm_enc = cfg.encoding.strip().lower().replace("_", "-")
    strip_leading_bom = norm_enc in _BOM_ENCODINGS

    raw_fh = open(file_path, "rb", buffering=0)
    effective_progress = progress if report_progress else noop_progress
    counting_stream = _ByteCountingStream(raw_fh, total_bytes, cancel, effective_progress)
    buffered = io.BufferedReader(counting_stream, buffer_size=1024 * 1024)
    text_stream = io.TextIOWrapper(
        buffered,
        encoding=cfg.encoding,
        errors=_DECODE_ERROR_HANDLER_NAME if stream_stats is not None else "replace",
        newline="",
    )

    prev_counter: RawCsvStreamStats | None = getattr(_decode_counter_tls, "active_counter", None)
    _decode_counter_tls.active_counter = stream_stats
    try:
        reader: Iterator[list[str]]
        record_char_limit = compute_gang2_record_char_limit()
        if cfg.max_cell_chars is not None and cfg.max_cell_chars > 0:
            chunk_iter_trunc = _iter_sanitized_chunks(
                text_stream, strip_leading_bom, cancel, stream_stats=stream_stats
            )

            def _on_trunc_field(n_tr: int) -> None:
                if stream_stats is not None:
                    stream_stats.truncated_cell_count += n_tr

            def _on_trunc_unclosed() -> None:
                if stream_stats is not None:
                    stream_stats.unclosed_quote_at_eof = True

            def _on_trunc_suspicious() -> None:
                if stream_stats is not None:
                    stream_stats.suspicious_multiline_cell_count += 1

            reader = iter_csv_rows_streaming_truncated(
                chunk_iter_trunc,
                delimiter=cfg.delimiter,
                quote_char=cfg.quote_char,
                line_terminator=cfg.line_terminator,
                max_cell_chars=int(cfg.max_cell_chars),
                cancel=cancel,
                record_char_limit=record_char_limit,
                skip_rows_for_stats=cfg.skip_rows,
                on_truncated=_on_trunc_field if stream_stats is not None else None,
                on_unclosed_quote=_on_trunc_unclosed if stream_stats is not None else None,
                on_suspicious_multiline=(
                    _on_trunc_suspicious if stream_stats is not None else None
                ),
            )
        elif _gang2_needs_explicit_eol(
            cfg, file_path, cancel=cancel, strict_eol_mismatch=strict_eol_mismatch
        ):
            chunk_iter = _iter_sanitized_chunks(
                text_stream, strip_leading_bom, cancel, stream_stats=stream_stats
            )

            def _mark_unclosed() -> None:
                if stream_stats is not None:
                    stream_stats.unclosed_quote_at_eof = True

            raw_explicit = iter_csv_rows_explicit_eol(
                chunk_iter,
                delimiter=cfg.delimiter,
                quote_char=cfg.quote_char,
                line_terminator=cfg.line_terminator,
                cancel=cancel,
                on_unclosed_quote=_mark_unclosed if stream_stats is not None else None,
                record_char_limit=record_char_limit,
            )
            reader = (
                _iter_explicit_eol_with_multiline_stats(raw_explicit, stream_stats)
                if stream_stats is not None
                else raw_explicit
            )
        else:
            pending_record_state = [0, 0]
            line_iter = _iter_sanitized_lines(
                text_stream,
                strip_leading_bom,
                cancel,
                stream_stats=stream_stats,
                pending_record_state=pending_record_state,
                record_char_limit=record_char_limit,
            )
            if cfg.quote_char is None:
                raw_reader: Iterator[list[str]] = csv.reader(
                    line_iter,
                    delimiter=cfg.delimiter,
                    quoting=csv.QUOTE_NONE,
                    strict=False,
                )
            elif stream_stats is not None:
                raw_reader = _iter_csv_reader_with_diagnostics(
                    line_iter,
                    delimiter=cfg.delimiter,
                    quote_char=cfg.quote_char,
                    stream_stats=stream_stats,
                )
            else:
                raw_reader = csv.reader(
                    line_iter,
                    delimiter=cfg.delimiter,
                    quotechar=cfg.quote_char,
                    quoting=csv.QUOTE_MINIMAL,
                    strict=False,
                )
            reader = _iter_guarded_csv_rows(raw_reader, pending_record_state)
        yield reader
    finally:
        _decode_counter_tls.active_counter = prev_counter
        text_stream.close()


def import_row_iterator_to_ipc(
    rows_iter: Iterator[list[str]],
    cfg: CsvImportConfig,
    temp_store: TempStore,
    *,
    initial_headers: list[str] | None = None,
    header_col_count_override: int | None = None,
    consume_header_and_skip: bool = True,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    batch_size: int = BATCH_SIZE,
    unparsable_overrides_out: dict[str, dict[int, str]] | None = None,
    unparsable_overlay_limit: int = OVERLAY_PROMOTION_THRESHOLD,
    diagnostics_out: list[ImportDiagnostics] | None = None,
    snapshot_description: str | None = None,
    stream_stats: RawCsvStreamStats | None = None,
    short_row_fill: str | None = None,
) -> TableSnapshot:
    """Stream arbitrary CSV rows into 65k-row Arrow IPC batches with dynamic Batch-1+ overhangs.

    If a row in Batch `b >= 1` (`> 65,536` rows) exceeds the current column count, new overhang
    columns are appended dynamically as dedicated single-column sidecar IPC files backfilled with
    `None` for all previous batches — zero base-column rewrites and zero silent data truncation.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    file_path = Path(cfg.path)
    group_writers: _ColumnGroupWriterSet | None = None

    headers: list[str] = list(initial_headers) if initial_headers is not None else []
    physical_names: list[str] = []
    col_types: list[pa.DataType] = []
    base_num_cols: int = 0
    written_batch_row_counts: list[int] = []
    overhang_paths: dict[int, Path] = {}
    overhang_writers: dict[int, ManagedIpcWriter] = {}
    overhang_schemas: dict[int, pa.Schema] = {}

    total_rows = 0
    header_col_count: int = (
        header_col_count_override
        if header_col_count_override is not None
        else len(headers)
    )
    too_long_row_count = 0
    too_short_row_count = 0
    oversized_cell_count = 0
    max_cell_chars = 0
    max_row_bytes = 0
    truncated_cell_count = 0
    max_cell_limit: int | None = (
        int(cfg.max_cell_chars)
        if (cfg.max_cell_chars is not None and cfg.max_cell_chars > 0)
        else None
    )
    col_unparsable: dict[int, dict[int, str]] = {}

    def _track_batch_arrays_stats(arrs: Sequence[pa.Array]) -> int:
        nonlocal oversized_cell_count, max_cell_chars
        row_bytes_upper = 0
        for arr in arrs:
            if len(arr) == 0:
                continue
            if pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type):
                ov_c, max_cell_chars, max_b = measure_string_series_cell_stats(
                    pl.Series("_ov", arr),
                    threshold=OVERSIZED_CELL_DIAGNOSTIC_CHARS,
                    current_max_chars=max_cell_chars,
                )
                oversized_cell_count += ov_c
                row_bytes_upper += max_b
            else:
                row_bytes_upper += 8
        return row_bytes_upper
    widened_to_text_cols: set[int] = set()
    col_decimal_seps: dict[int, DecimalSeparatorMode] = {}
    col_decimal_sep_resolved: set[int] = set()

    def _get_col_decimal_sep(c_idx: int, col_vals: list[str | None]) -> DecimalSeparatorMode:
        if c_idx in col_decimal_sep_resolved:
            return col_decimal_seps.get(c_idx, "auto")
        sample: list[str] = []
        for v in col_vals[:2048]:
            if v is not None and v.strip():
                sample.append(v)
                if len(sample) >= 512:
                    break
        if sample:
            sep = detect_column_decimal_separator(sample, "auto")
            col_decimal_seps[c_idx] = sep
            col_decimal_sep_resolved.add(c_idx)
            return sep
        return col_decimal_seps.get(c_idx, "auto")

    def _close_all_writers() -> None:
        if group_writers is not None:
            group_writers.close_all()
        for c_idx in list(overhang_writers):
            w = overhang_writers.pop(c_idx)
            w.close()

    def _abort_all_writers() -> None:
        if group_writers is not None:
            group_writers.abort_all()
        for c_idx in list(overhang_writers):
            w = overhang_writers.pop(c_idx)
            w.abort()

    def _numeric_col_as_text_array(
        c_idx: int,
        col_override: str,
        col_vals: list[str | None],
    ) -> pa.Array:
        eff_sep = _get_col_decimal_sep(c_idx, col_vals)
        if len(col_vals) >= _VECTORIZED_COL_THRESHOLD:
            df_t = pl.DataFrame({"_raw": pl.Series("_raw", col_vals, dtype=pl.String)})
            raw_c = pl.col("_raw")
            if col_override == "integer":
                parsed_expr = build_parse_int_expr(
                    raw_c, decimal_separator=eff_sep
                ).cast(pl.String, strict=False)
                merged = df_t.lazy().select(
                    pl.coalesce([parsed_expr, raw_c]).alias("_m")
                ).collect()["_m"]
            elif col_override == "float":
                parsed_expr = build_parse_float_expr(
                    raw_c, decimal_separator=eff_sep
                ).cast(pl.String, strict=False)
                merged = df_t.lazy().select(
                    pl.coalesce([parsed_expr, raw_c]).alias("_m")
                ).collect()["_m"]
            else:
                int_c = build_parse_int_expr(raw_c, decimal_separator=eff_sep)
                flt_c = build_parse_float_expr(raw_c, decimal_separator=eff_sep)
                is_ovf = int_c.is_null() & raw_c.str.strip_chars().str.contains(_INT_PATTERN)
                flt_str = (
                    pl.when(is_ovf).then(None).otherwise(flt_c.cast(pl.String, strict=False))
                )
                merged = df_t.lazy().select(
                    pl.coalesce([int_c.cast(pl.String, strict=False), flt_str, raw_c]).alias("_m")
                ).collect()["_m"]
            arr_t = merged.to_arrow()
            if isinstance(arr_t, pa.ChunkedArray):
                arr_t = arr_t.combine_chunks()
            return arr_t.cast(pa.string())

        out_str: list[str | None] = []
        for v in col_vals:
            if v is None:
                out_str.append(None)
            elif not v.strip():
                out_str.append(v)
            elif col_override == "integer":
                iv = parse_int_scalar(v, decimal_separator=eff_sep)
                out_str.append(v if iv is None else str(iv))
            elif col_override == "float":
                nv = parse_number_scalar(v, decimal_separator=eff_sep)
                out_str.append(v if nv is None else str(float(nv)))
            else:
                nv = parse_number_scalar(v, decimal_separator=eff_sep)
                out_str.append(v if nv is None else str(nv))
        return pa.array(out_str, type=pa.string())

    def _infer_initial_col_type(c_idx: int, col_vals: list[str | None]) -> pa.DataType:
        c_ov = cfg.column_types.get(c_idx, "auto")
        if c_ov == "integer":
            _get_col_decimal_sep(c_idx, col_vals)
            return pa.int64()
        if c_ov == "float":
            _get_col_decimal_sep(c_idx, col_vals)
            return pa.float64()
        if c_ov == "number":
            eff_sep = _get_col_decimal_sep(c_idx, col_vals)
            if len(col_vals) >= _VECTORIZED_COL_THRESHOLD:
                df_p = pl.DataFrame({"_raw": pl.Series("_raw", col_vals, dtype=pl.String)})
                res_p = df_p.lazy().select(
                    [
                        build_parse_int_expr(pl.col("_raw"), decimal_separator=eff_sep).alias(
                            "_i"
                        ),
                        build_parse_float_expr(pl.col("_raw"), decimal_separator=eff_sep).alias(
                            "_f"
                        ),
                        pl.col("_raw").str.strip_chars().str.contains(_INT_PATTERN).alias("_is_i"),
                    ]
                ).collect()
                s_i = res_p["_i"]
                s_f = res_p["_f"]
                is_ovf = s_i.is_null() & res_p["_is_i"]
                has_frac = bool((s_f.is_not_null() & s_i.is_null() & (~is_ovf)).any())
                has_over53 = bool((s_i.drop_nulls().abs() > _MAX_EXACT_FLOAT_INT).any())
                if has_frac and has_over53:
                    return pa.string()
                return pa.float64() if has_frac else pa.int64()
            parsed_probe = [parse_number_scalar(v, decimal_separator=eff_sep) for v in col_vals]
            has_frac = any(isinstance(x, float) for x in parsed_probe)
            has_over53 = any(
                isinstance(x, int) and abs(x) > _MAX_EXACT_FLOAT_INT for x in parsed_probe
            )
            if has_frac and has_over53:
                return pa.string()
            return pa.float64() if has_frac else pa.int64()
        if c_ov in ("text", "date_dmy", "date_mdy", "date_ymd") or cfg.all_as_text:
            return pa.string()
        return _infer_column_type(col_vals)

    def _convert_for_col(
        c_idx: int,
        col_vals: list[str | None],
        dtype: pa.DataType,
        batch_start_row: int,
        pending_text_overrides: dict[int, dict[int, str]],
    ) -> tuple[pa.Array | None, pa.DataType]:
        col_override = cfg.column_types.get(c_idx, "auto")
        if col_override in ("integer", "float", "number"):
            eff_sep = _get_col_decimal_sep(c_idx, col_vals)
            if c_idx in widened_to_text_cols or pa.types.is_string(dtype):
                return _numeric_col_as_text_array(c_idx, col_override, col_vals), pa.string()

            if len(col_vals) >= _VECTORIZED_COL_THRESHOLD:
                raw_s = pl.Series("_raw", col_vals, dtype=pl.String)
                df_c = pl.DataFrame({"_raw": raw_s})
                non_blank_expr = pl.col("_raw").is_not_null() & (
                    pl.col("_raw").str.strip_chars().str.len_bytes() > 0
                )
                if col_override == "integer":
                    res_i = df_c.lazy().select(
                        [
                            build_parse_int_expr(
                                pl.col("_raw"), decimal_separator=eff_sep
                            ).alias("_v"),
                            non_blank_expr.alias("_nb"),
                        ]
                    ).collect()
                    s_v = res_i["_v"]
                    bad_mask = res_i["_nb"] & s_v.is_null()
                    if int(bad_mask.sum()) > 0:
                        col_map = col_unparsable.setdefault(c_idx, {})
                        for off, raw_v in zip(
                            bad_mask.arg_true().to_list(),
                            raw_s.filter(bad_mask).to_list(),
                            strict=True,
                        ):
                            col_map[batch_start_row + int(off)] = str(raw_v)
                    if len(col_unparsable.get(c_idx, ())) > unparsable_overlay_limit:
                        widened_to_text_cols.add(c_idx)
                        pending_text_overrides[c_idx] = col_unparsable.pop(c_idx)
                        return None, pa.string()
                    arr_i = s_v.to_arrow()
                    if isinstance(arr_i, pa.ChunkedArray):
                        arr_i = arr_i.combine_chunks()
                    return arr_i.cast(pa.int64()), pa.int64()

                if col_override == "float":
                    res_f = df_c.lazy().select(
                        [
                            build_parse_float_expr(
                                pl.col("_raw"), decimal_separator=eff_sep
                            ).alias("_v"),
                            non_blank_expr.alias("_nb"),
                        ]
                    ).collect()
                    s_vf = res_f["_v"]
                    bad_mask_f = res_f["_nb"] & s_vf.is_null()
                    if int(bad_mask_f.sum()) > 0:
                        col_map = col_unparsable.setdefault(c_idx, {})
                        for off, raw_v in zip(
                            bad_mask_f.arg_true().to_list(),
                            raw_s.filter(bad_mask_f).to_list(),
                            strict=True,
                        ):
                            col_map[batch_start_row + int(off)] = str(raw_v)
                    if len(col_unparsable.get(c_idx, ())) > unparsable_overlay_limit:
                        widened_to_text_cols.add(c_idx)
                        pending_text_overrides[c_idx] = col_unparsable.pop(c_idx)
                        return None, pa.string()
                    arr_f = s_vf.to_arrow()
                    if isinstance(arr_f, pa.ChunkedArray):
                        arr_f = arr_f.combine_chunks()
                    return arr_f.cast(pa.float64()), pa.float64()

                # col_override == "number"
                res_n = df_c.lazy().select(
                    [
                        build_parse_int_expr(pl.col("_raw"), decimal_separator=eff_sep).alias(
                            "_i"
                        ),
                        build_parse_float_expr(pl.col("_raw"), decimal_separator=eff_sep).alias(
                            "_f"
                        ),
                        non_blank_expr.alias("_nb"),
                        pl.col("_raw").str.strip_chars().str.contains(_INT_PATTERN).alias("_is_i"),
                    ]
                ).collect()
                s_ni = res_n["_i"]
                s_nf = res_n["_f"]
                is_ovf_n = s_ni.is_null() & res_n["_is_i"]
                has_frac_n = bool((s_nf.is_not_null() & s_ni.is_null() & (~is_ovf_n)).any())
                has_over53_n = bool((s_ni.drop_nulls().abs() > _MAX_EXACT_FLOAT_INT).any())
                if pa.types.is_int64(dtype) and has_frac_n:
                    if has_over53_n:
                        widened_to_text_cols.add(c_idx)
                        if c_idx in col_unparsable:
                            pending_text_overrides[c_idx] = col_unparsable.pop(c_idx)
                        return None, pa.string()
                    return None, pa.float64()
                if pa.types.is_float64(dtype) and has_over53_n:
                    widened_to_text_cols.add(c_idx)
                    if c_idx in col_unparsable:
                        pending_text_overrides[c_idx] = col_unparsable.pop(c_idx)
                    return None, pa.string()

                bad_mask_n = res_n["_nb"] & (s_nf.is_null() | is_ovf_n)
                if int(bad_mask_n.sum()) > 0:
                    col_map = col_unparsable.setdefault(c_idx, {})
                    for off, raw_v in zip(
                        bad_mask_n.arg_true().to_list(),
                        raw_s.filter(bad_mask_n).to_list(),
                        strict=True,
                    ):
                        col_map[batch_start_row + int(off)] = str(raw_v)
                if len(col_unparsable.get(c_idx, ())) > unparsable_overlay_limit:
                    widened_to_text_cols.add(c_idx)
                    pending_text_overrides[c_idx] = col_unparsable.pop(c_idx)
                    return None, pa.string()

                if pa.types.is_int64(dtype):
                    arr_ni = s_ni.to_arrow()
                    if isinstance(arr_ni, pa.ChunkedArray):
                        arr_ni = arr_ni.combine_chunks()
                    return arr_ni.cast(pa.int64()), pa.int64()
                cleaned_nf = (
                    pl.DataFrame({"_f": s_nf, "_ovf": is_ovf_n})
                    .select(pl.when(pl.col("_ovf")).then(None).otherwise(pl.col("_f")).alias("_f"))
                    ["_f"]
                )
                arr_nf = cleaned_nf.to_arrow()
                if isinstance(arr_nf, pa.ChunkedArray):
                    arr_nf = arr_nf.combine_chunks()
                return arr_nf.cast(pa.float64()), pa.float64()

            if col_override == "integer":
                parsed_i: list[int | None] = [
                    parse_int_scalar(v, decimal_separator=eff_sep) for v in col_vals
                ]
                for off, (raw_v, pv) in enumerate(zip(col_vals, parsed_i, strict=True)):
                    if pv is None and raw_v is not None and raw_v.strip():
                        col_unparsable.setdefault(c_idx, {})[batch_start_row + off] = raw_v
                if len(col_unparsable.get(c_idx, ())) > unparsable_overlay_limit:
                    widened_to_text_cols.add(c_idx)
                    pending_text_overrides[c_idx] = col_unparsable.pop(c_idx)
                    return None, pa.string()
                return pa.array(parsed_i, type=pa.int64()), pa.int64()

            if col_override == "float":
                parsed_f: list[float | None] = [
                    None
                    if (nv := parse_number_scalar(v, decimal_separator=eff_sep)) is None
                    else float(nv)
                    for v in col_vals
                ]
                for off, (raw_v, pv_f) in enumerate(zip(col_vals, parsed_f, strict=True)):
                    if pv_f is None and raw_v is not None and raw_v.strip():
                        col_unparsable.setdefault(c_idx, {})[batch_start_row + off] = raw_v
                if len(col_unparsable.get(c_idx, ())) > unparsable_overlay_limit:
                    widened_to_text_cols.add(c_idx)
                    pending_text_overrides[c_idx] = col_unparsable.pop(c_idx)
                    return None, pa.string()
                return pa.array(parsed_f, type=pa.float64()), pa.float64()

            # col_override == "number"
            parsed_n = [parse_number_scalar(v, decimal_separator=eff_sep) for v in col_vals]
            has_frac_n = any(isinstance(x, float) for x in parsed_n)
            has_over53_n = any(
                isinstance(x, int) and abs(x) > _MAX_EXACT_FLOAT_INT for x in parsed_n
            )
            if pa.types.is_int64(dtype) and has_frac_n:
                if has_over53_n:
                    widened_to_text_cols.add(c_idx)
                    if c_idx in col_unparsable:
                        pending_text_overrides[c_idx] = col_unparsable.pop(c_idx)
                    return None, pa.string()
                return None, pa.float64()
            if pa.types.is_float64(dtype) and has_over53_n:
                widened_to_text_cols.add(c_idx)
                if c_idx in col_unparsable:
                    pending_text_overrides[c_idx] = col_unparsable.pop(c_idx)
                return None, pa.string()

            for off, (raw_v, pv_n) in enumerate(zip(col_vals, parsed_n, strict=True)):
                if pv_n is None and raw_v is not None and raw_v.strip():
                    col_unparsable.setdefault(c_idx, {})[batch_start_row + off] = raw_v
            if len(col_unparsable.get(c_idx, ())) > unparsable_overlay_limit:
                widened_to_text_cols.add(c_idx)
                pending_text_overrides[c_idx] = col_unparsable.pop(c_idx)
                return None, pa.string()

            if pa.types.is_int64(dtype):
                return (
                    pa.array(
                        [None if x is None else int(x) for x in parsed_n], type=pa.int64()
                    ),
                    pa.int64(),
                )
            return (
                pa.array(
                    [None if x is None else float(x) for x in parsed_n], type=pa.float64()
                ),
                pa.float64(),
            )
        return _convert_column_values(col_vals, dtype)

    def _convert_with_retry(
        c_idx: int,
        col_vals: list[str | None],
        dtype: pa.DataType,
        batch_start_row: int,
        pending_text_overrides: dict[int, dict[int, str]],
    ) -> tuple[pa.Array, pa.DataType, bool]:
        arr, effective_type = _convert_for_col(
            c_idx, col_vals, dtype, batch_start_row, pending_text_overrides
        )
        if arr is not None:
            return arr, effective_type, False
        cur_type = effective_type
        arr, next_type = _convert_for_col(
            c_idx, col_vals, cur_type, batch_start_row, pending_text_overrides
        )
        if arr is None:
            cur_type = next_type
            arr, _ = _convert_for_col(
                c_idx, col_vals, cur_type, batch_start_row, pending_text_overrides
            )
        if arr is None:
            cur_type = pa.string()
            arr = pa.array(col_vals, type=pa.string())
        return arr, cur_type, True

    def _flush_batch(batch_rows: list[list[str]]) -> None:
        nonlocal group_writers, col_types, physical_names
        nonlocal headers, total_rows, base_num_cols, max_row_bytes

        if cancel is not None:
            cancel.raise_if_cancelled()

        batch_start_row = total_rows
        batch_len = len(batch_rows)
        pending_text_overrides: dict[int, dict[int, str]] = {}

        if group_writers is None:
            # Batch 0: allow header width to expand if any row in Batch 0 is wider
            max_width = max([len(headers), *(len(r) for r in batch_rows)], default=0)
            col_prefix = t("common.column_prefix")
            while len(headers) < max_width:
                headers.append(f"{col_prefix}_{len(headers) + 1}")
            num_cols = len(headers)
            base_num_cols = num_cols
            physical_names = [f"c{idx}" for idx in range(num_cols)]

            col_lists = _rows_to_columns(
                batch_rows,
                num_cols,
                trim_whitespace=cfg.trim_whitespace,
                short_row_fill=short_row_fill,
            )
            batch_rows.clear()
            if cfg.column_types:
                for c_idx in range(num_cols):
                    d_mode = import_column_type_to_date_mode(cfg.column_types.get(c_idx, "auto"))
                    if d_mode is not None and col_lists[c_idx]:
                        conv, _ = convert_series_date_format(
                            pl.Series("_d", col_lists[c_idx], dtype=pl.String),
                            source_mode=d_mode,
                            target_format=cfg.import_date_target_format,
                            keep_unparsed=True,
                        )
                        col_lists[c_idx] = conv.to_list()

            col_types = []
            arrays: list[pa.Array] = []
            for c_idx in range(num_cols):
                col_vals = col_lists[c_idx]
                init_dtype = _infer_initial_col_type(c_idx, col_vals)
                arr, eff_type, _widened = _convert_with_retry(
                    c_idx, col_vals, init_dtype, batch_start_row, pending_text_overrides
                )
                col_types.append(eff_type)
                arrays.append(arr)
                col_lists[c_idx] = []

            group_writers = _ColumnGroupWriterSet(physical_names, col_types, temp_store)

            if batch_len > 0:
                b0_row_bytes = _track_batch_arrays_stats(arrays)
                if b0_row_bytes > max_row_bytes:
                    max_row_bytes = b0_row_bytes
                group_writers.write_batch(arrays)
                written_batch_row_counts.append(batch_len)
                total_rows += batch_len
            return

        # Batch b >= 1: detect any overlong rows exceeding current column count (0 data loss!)
        prev_num_cols = len(headers)
        batch_max_width = max((len(r) for r in batch_rows), default=0)
        if batch_max_width > prev_num_cols:
            col_prefix = t("common.column_prefix")
            for new_idx in range(prev_num_cols, batch_max_width):
                headers.append(f"{col_prefix}_{new_idx + 1}")
                physical_names.append(f"c{new_idx}")

        num_cols = len(headers)
        col_lists = _rows_to_columns(
            batch_rows,
            num_cols,
            trim_whitespace=cfg.trim_whitespace,
            short_row_fill=short_row_fill,
        )
        batch_rows.clear()
        if cfg.column_types:
            for c_idx in range(num_cols):
                d_mode = import_column_type_to_date_mode(cfg.column_types.get(c_idx, "auto"))
                if d_mode is not None and col_lists[c_idx]:
                    conv, _ = convert_series_date_format(
                        pl.Series("_d", col_lists[c_idx], dtype=pl.String),
                        source_mode=d_mode,
                        target_format=cfg.import_date_target_format,
                        keep_unparsed=True,
                    )
                    col_lists[c_idx] = conv.to_list()

        # 1. Convert and write base columns (0 .. base_num_cols - 1)
        base_arrays: list[pa.Array] = []
        base_needs_widening = False
        new_base_types = list(col_types[:base_num_cols])

        for idx in range(base_num_cols):
            arr, effective_type, widened = _convert_with_retry(
                idx, col_lists[idx], col_types[idx], batch_start_row, pending_text_overrides
            )
            if widened:
                base_needs_widening = True
                new_base_types[idx] = effective_type
            base_arrays.append(arr)
            # Release column list immediately unless an Int64->Float64 >53-bit re-check may need it
            if not (
                widened
                and pa.types.is_int64(col_types[idx])
                and pa.types.is_float64(effective_type)
            ):
                col_lists[idx] = []

        if base_needs_widening:
            # Guard any Int64 -> Float64 widening against previously written |v| > 2^53 IDs
            for idx in range(base_num_cols):
                if (
                    pa.types.is_int64(col_types[idx])
                    and pa.types.is_float64(new_base_types[idx])
                    and group_writers.column_has_over_53bit_int(idx)
                ):
                    new_base_types[idx] = pa.string()
                    if cfg.column_types.get(idx, "auto") in ("integer", "float", "number"):
                        widened_to_text_cols.add(idx)
                        if idx in col_unparsable:
                            pending_text_overrides[idx] = col_unparsable.pop(idx)
                    base_arrays[idx], _, _ = _convert_with_retry(
                        idx, col_lists[idx], pa.string(), batch_start_row, pending_text_overrides
                    )
                col_lists[idx] = []
            col_types[:base_num_cols] = new_base_types
            base_text_ov = {
                k: v for k, v in pending_text_overrides.items() if k < base_num_cols
            }
            group_writers.widen_to_types(
                new_base_types,
                total_rows,
                cancel,
                text_overrides=base_text_ov or None,
            )

        batch_row_bytes = _track_batch_arrays_stats(base_arrays)
        group_writers.write_batch(base_arrays)

        # 2. Convert & write existing overhang sidecars (base_num_cols .. prev_num_cols - 1)
        for c_idx in range(base_num_cols, prev_num_cols):
            oh_ov: dict[int, dict[int, str]] = {}
            arr, effective_type, widened = _convert_with_retry(
                c_idx, col_lists[c_idx], col_types[c_idx], batch_start_row, oh_ov
            )
            if widened:
                overhang_writers[c_idx].close()
                if (
                    pa.types.is_int64(col_types[c_idx])
                    and pa.types.is_float64(effective_type)
                    and _ipc_column_has_over_53bit_int(overhang_paths[c_idx], 0, temp_store)
                ):
                    effective_type = pa.string()
                    if cfg.column_types.get(c_idx, "auto") in ("integer", "float", "number"):
                        widened_to_text_cols.add(c_idx)
                        if c_idx in col_unparsable:
                            oh_ov[c_idx] = col_unparsable.pop(c_idx)
                    arr, _, _ = _convert_with_retry(
                        c_idx, col_lists[c_idx], pa.string(), batch_start_row, oh_ov
                    )
                col_types[c_idx] = effective_type
                new_oh_schema = pa.schema([pa.field(physical_names[c_idx], effective_type)])
                remapped_ov = {0: oh_ov[c_idx]} if c_idx in oh_ov else None
                new_oh_path, new_oh_writer = _widen_existing_ipc_file(
                    overhang_paths[c_idx],
                    new_oh_schema,
                    temp_store,
                    cancel,
                    text_overrides=remapped_ov,
                )
                overhang_paths[c_idx] = new_oh_path
                overhang_writers[c_idx] = new_oh_writer
                overhang_schemas[c_idx] = new_oh_schema
            col_lists[c_idx] = []
            batch_row_bytes += _track_batch_arrays_stats([arr])
            overhang_writers[c_idx].write_batch(
                pa.RecordBatch.from_arrays([arr], schema=overhang_schemas[c_idx])
            )

        # 3. Create & backfill new dynamic overhang sidecar columns (prev_num_cols .. num_cols - 1)
        for c_idx in range(prev_num_cols, num_cols):
            oh_ov_new: dict[int, dict[int, str]] = {}
            init_type = _infer_initial_col_type(c_idx, col_lists[c_idx])
            arr, final_type, _widened = _convert_with_retry(
                c_idx, col_lists[c_idx], init_type, batch_start_row, oh_ov_new
            )
            col_lists[c_idx] = []
            col_types.append(final_type)
            oh_schema = pa.schema([pa.field(physical_names[c_idx], final_type)])
            oh_path = temp_store.next_path("overhang")
            oh_writer = temp_store.create_writer(oh_path, oh_schema)
            overhang_paths[c_idx] = oh_path
            overhang_writers[c_idx] = oh_writer
            overhang_schemas[c_idx] = oh_schema

            # Backfill all previously written batches matching `short_row_fill` (no base rewrite!)
            use_str_fill = pa.types.is_string(final_type) and short_row_fill is not None
            for prev_rows in written_batch_row_counts:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                backfill_arr: pa.Array = (
                    pa.array([short_row_fill] * prev_rows, type=pa.string())
                    if use_str_fill
                    else pa.nulls(prev_rows, type=final_type)
                )
                oh_writer.write_batch(pa.RecordBatch.from_arrays([backfill_arr], schema=oh_schema))
            batch_row_bytes += _track_batch_arrays_stats([arr])
            oh_writer.write_batch(pa.RecordBatch.from_arrays([arr], schema=oh_schema))

        if batch_row_bytes > max_row_bytes:
            max_row_bytes = batch_row_bytes

        written_batch_row_counts.append(batch_len)
        total_rows += batch_len

    try:
        skipped = 0
        header_consumed = (not cfg.has_header) or (not consume_header_and_skip)
        batch_rows: list[list[str]] = []

        for row in rows_iter:
            if consume_header_and_skip and skipped < cfg.skip_rows:
                skipped += 1
                continue

            if not header_consumed:
                col_prefix = t("common.column_prefix")
                header_col_count = len(row)
                hdr_bytes = 0
                headers = []
                for idx, cell in enumerate(row):
                    cleaned_h = cell.strip() if cell.strip() else f"{col_prefix}_{idx + 1}"
                    if max_cell_limit is not None and len(cleaned_h) > max_cell_limit:
                        cleaned_h = cleaned_h[:max_cell_limit]
                        truncated_cell_count += 1
                    h_len = len(cleaned_h)
                    if h_len > max_cell_chars:
                        max_cell_chars = h_len
                    if h_len > OVERSIZED_CELL_DIAGNOSTIC_CHARS:
                        oversized_cell_count += 1
                    hdr_bytes += len(cleaned_h.encode("utf-8"))
                    headers.append(cleaned_h)
                if hdr_bytes > max_row_bytes:
                    max_row_bytes = hdr_bytes
                header_consumed = True
                continue

            if header_col_count == 0 and not cfg.has_header:
                header_col_count = len(row)

            if header_col_count > 0:
                rlen = len(row)
                if rlen > header_col_count:
                    too_long_row_count += 1
                elif rlen < header_col_count:
                    too_short_row_count += 1

            if max_cell_limit is not None:
                for c_i, cell_v in enumerate(row):
                    if len(cell_v) > max_cell_limit:
                        row[c_i] = cell_v[:max_cell_limit]
                        truncated_cell_count += 1

            batch_rows.append(row)
            if len(batch_rows) >= batch_size:
                _flush_batch(batch_rows)
                batch_rows.clear()

        if batch_rows:
            _flush_batch(batch_rows)
            batch_rows.clear()
        elif group_writers is None:
            # Header-only or completely empty CSV file
            _flush_batch([])

        _close_all_writers()
        progress(100, t("engine.importer.done", rows=total_rows))

    except BaseException:
        _abort_all_writers()
        for oh_p in overhang_paths.values():
            temp_store.remove_file(oh_p)
        raise

    if unparsable_overrides_out is not None:
        for c_idx, row_map in col_unparsable.items():
            if row_map and c_idx < len(physical_names):
                unparsable_overrides_out[physical_names[c_idx]] = row_map

    if diagnostics_out is not None:
        diagnostics_out.append(
            ImportDiagnostics(
                header_col_count=header_col_count,
                max_col_count=len(headers),
                too_long_row_count=too_long_row_count,
                too_short_row_count=too_short_row_count,
                decoding_error_count=(
                    stream_stats.decoding_error_count if stream_stats is not None else 0
                ),
                nul_byte_count=stream_stats.nul_byte_count if stream_stats is not None else 0,
                unclosed_quote_at_eof=(
                    stream_stats.unclosed_quote_at_eof if stream_stats is not None else False
                ),
                suspicious_multiline_cell_count=(
                    stream_stats.suspicious_multiline_cell_count
                    if stream_stats is not None
                    else 0
                ),
                oversized_cell_count=oversized_cell_count,
                max_cell_chars=max_cell_chars,
                max_row_bytes=max_row_bytes,
                truncated_cell_count=(
                    truncated_cell_count
                    + (stream_stats.truncated_cell_count if stream_stats is not None else 0)
                ),
            )
        )

    assert group_writers is not None
    column_refs = tuple(
        ColumnRef(
            col_id=p_name,
            name=name,
            ipc_path=(
                group_writers.path_for_column(idx) if idx < base_num_cols else overhang_paths[idx]
            ),
            physical_name=p_name,
            dtype=_pa_type_to_polars(dtype),
            is_date=(
                import_column_type_to_date_mode(cfg.column_types.get(idx, "auto")) is not None
            ),
        )
        for idx, (name, p_name, dtype) in enumerate(
            zip(headers, physical_names, col_types, strict=True)
        )
    )

    return TableSnapshot(
        description=(
            snapshot_description
            if snapshot_description is not None
            else t("engine.importer.opened", name=file_path.name)
        ),
        physical_row_count=total_rows,
        columns=column_refs,
        base_row_ids_path=None,
        total_rows=total_rows,
        view_row_ids_path=None,
        visible_rows=total_rows,
    )


def import_csv_to_ipc(
    cfg: CsvImportConfig,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    batch_size: int = BATCH_SIZE,
    memory_mode: MemoryMode = "eco",
    unparsable_overrides_out: dict[str, dict[int, str]] | None = None,
    unparsable_overlay_limit: int = OVERLAY_PROMOTION_THRESHOLD,
    diagnostics_out: list[ImportDiagnostics] | None = None,
) -> TableSnapshot:
    """Stream-import a CSV file into fixed-size uncompressed Arrow IPC RecordBatches."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    file_path = Path(cfg.path)
    total_bytes = file_path.stat().st_size

    # Phase 10/14/29/40b: Optional Gang-1 fast batched import (Polars or PyArrow streaming)
    eol_mismatch_cache: list[bool] = []
    fast_backend, has_quoted_newline = _choose_fast_import_backend(
        cfg,
        file_path,
        total_bytes,
        memory_mode,
        cancel=cancel,
        strict_eol_mismatch_out=eol_mismatch_cache,
    )
    if fast_backend is not None:
        suspicious_multiline_out: list[int] = []
        nul_byte_count_out: list[int] = []
        cell_stats_out: list[tuple[int, int, int, int]] = []
        fast_snap = _try_polars_fast_import(
            cfg=cfg,
            file_path=file_path,
            total_bytes=total_bytes,
            temp_store=temp_store,
            cancel=cancel,
            progress=progress,
            batch_size=batch_size,
            unparsable_overrides_out=unparsable_overrides_out,
            unparsable_overlay_limit=unparsable_overlay_limit,
            backend=fast_backend,
            has_quoted_newline=has_quoted_newline,
            suspicious_multiline_out=suspicious_multiline_out,
            nul_byte_count_out=nul_byte_count_out,
            cell_stats_out=cell_stats_out,
        )
        if fast_snap is not None:
            if diagnostics_out is not None:
                n_cols = len(fast_snap.columns)
                ov_cnt, max_ch, max_rb, tr_cnt = (
                    cell_stats_out[0] if cell_stats_out else (0, 0, 0, 0)
                )
                diagnostics_out.append(
                    ImportDiagnostics(
                        header_col_count=n_cols,
                        max_col_count=n_cols,
                        too_long_row_count=0,
                        too_short_row_count=0,
                        nul_byte_count=nul_byte_count_out[0] if nul_byte_count_out else 0,
                        suspicious_multiline_cell_count=(
                            suspicious_multiline_out[0] if suspicious_multiline_out else 0
                        ),
                        oversized_cell_count=ov_cnt,
                        max_cell_chars=max_ch,
                        max_row_bytes=max_rb,
                        truncated_cell_count=tr_cnt,
                    )
                )
            return fast_snap

    progress(0, t("engine.importer.opening", name=file_path.name))
    stream_stats = RawCsvStreamStats()
    cached_eol_mismatch = eol_mismatch_cache[0] if eol_mismatch_cache else None
    with open_raw_csv_rows(
        cfg,
        cancel=cancel,
        progress=progress,
        stream_stats=stream_stats,
        strict_eol_mismatch=cached_eol_mismatch,
    ) as reader:
        return import_row_iterator_to_ipc(
            reader,
            cfg,
            temp_store,
            cancel=cancel,
            progress=progress,
            batch_size=batch_size,
            unparsable_overrides_out=unparsable_overrides_out,
            unparsable_overlay_limit=unparsable_overlay_limit,
            diagnostics_out=diagnostics_out,
            stream_stats=stream_stats,
        )
