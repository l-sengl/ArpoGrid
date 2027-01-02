"""Core domain types and immutable state contracts for the CSV engine.

IMPORTANT:
Do not rename classes or fields in this module across implementation phases.
All engine and UI modules depend on these exact contracts.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from csv_editor.i18n import t

if TYPE_CHECKING:
    import polars as pl

# Fixed RecordBatch row count for all uncompressed Arrow IPC files on disk.
BATCH_SIZE: int = 65_536

# Viewport page size cached in VirtualCsvTableModel (plain Python lists).
PAGE_SIZE: int = 1_024

# Maximum dirty cells per column in EditOverlay before automatic promotion to a sidecar IPC file.
OVERLAY_PROMOTION_THRESHOLD: int = 100_000

# Maximum snapshots retained on the Undo stack before TempStore garbage-collects old IPC files.
MAX_UNDO_STEPS: int = 25

# Physical row IDs with bit 31 set (>= 2^31) represent manually inserted rows stored in EditOverlay.
INSERTED_ROW_BIT: int = 1 << 31

# High conservative threshold of line breaks in a single CSV cell before flagging a quote anomaly.
SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD: int = 100

# Phase 53c (Option A): max string characters returned per cell in viewport display previews.
DISPLAY_TRUNCATION_CHARS: int = 4_096

# Phase 53c (Option C/E): LibreOffice-aligned character threshold for oversized-cell diagnostics.
OVERSIZED_CELL_DIAGNOSTIC_CHARS: int = 65_535

ProgressCallback = Callable[[int, str], None]
LineTerminatorOption = Literal["auto", "\r\n", "\n", "\r"]
ConcreteLineTerminator = Literal["\r\n", "\n", "\r"]
FilterOperator = Literal[
    "contains",
    "not_contains",
    "equals",
    "not_equals",
    "starts_with",
    "ends_with",
    "regex",
    "not_regex",
    "gt",
    "gte",
    "lt",
    "lte",
    "between",
    "is_empty",
    "not_empty",
    "in_set",
    "not_in_set",
    "non_unique",
    "is_unique",
]
TextTransformMode = Literal["trim", "upper", "lower", "title"]
ExpressionMode = Literal["calc", "polars", "python"]
ExpressionErrorPolicy = Literal["null", "error_code"]
DateOrderMode = Literal["auto_dmy", "dmy", "mdy", "ymd", "excel_serial", "unix_ts", "custom"]
ImportColumnType = Literal[
    "auto",
    "text",
    "number",
    "integer",
    "float",
    "date_dmy",
    "date_mdy",
    "date_ymd",
]
ColumnTargetType = Literal["text", "number", "integer", "float"]
DecimalSeparatorMode = Literal["auto", "dot", "comma"]
UnparsableNumberPolicy = Literal["null", "keep_text"]
NumberDisplayFormat = Literal["international", "german", "dot_only", "comma_only"]


def noop_progress(_percent: int, _message: str) -> None:
    """Default no-op progress callback."""


def excel_col_name(col_idx: int) -> str:
    """Convert 0-based column index to spreadsheet letters (0 -> 'A', 25 -> 'Z', 26 -> 'AA')."""
    if col_idx < 0:
        raise ValueError(f"Column index must be >= 0, got {col_idx}")
    chars: list[str] = []
    n = col_idx + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def parse_excel_col_name(letters: str) -> int:
    """Convert spreadsheet column letters ('A', 'Z', 'AA') to 0-based column index."""
    cleaned = letters.strip().upper()
    if not cleaned or not cleaned.isalpha() or not cleaned.isascii():
        raise ValueError(f"Invalid spreadsheet column reference: {letters!r}")
    idx = 0
    for ch in cleaned:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


class OperationCancelledError(Exception):
    """Raised when a cooperative CancelToken aborts a background engine operation."""


class ConcurrentModificationError(RuntimeError):
    """Raised when a background operation attempts to commit on a stale snapshot or document."""


class RowMemoryLimitError(MemoryError):
    """Raised when a single streaming CSV record exceeds the safe dynamic RAM limit."""

    def __init__(
        self,
        message: str,
        *,
        accumulated_bytes: int = 0,
        limit_bytes: int = 0,
        suspected_unclosed_quote: bool = False,
    ) -> None:
        super().__init__(message)
        self.accumulated_bytes = int(accumulated_bytes)
        self.limit_bytes = int(limit_bytes)
        self.suspected_unclosed_quote = bool(suspected_unclosed_quote)


class InsufficientMemoryError(MemoryError):
    """Raised by Pre-Flight RAM checks before Sort/Export when peak RAM would risk OOM."""

    def __init__(
        self,
        message: str,
        *,
        operation: str = "",
        estimated_bytes: int = 0,
        available_bytes: int = 0,
    ) -> None:
        super().__init__(message)
        self.operation = operation
        self.estimated_bytes = int(estimated_bytes)
        self.available_bytes = int(available_bytes)


@dataclass(slots=True)
class CancelToken:
    """Thread-safe cooperative cancellation token checked between 65k-row batches."""

    _event: threading.Event = field(default_factory=threading.Event)

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise OperationCancelledError(t("engine.common.cancelled"))


@dataclass(slots=True)
class CsvImportConfig:
    """Configuration for sniffing and importing a CSV file."""

    path: Path
    encoding: str = "utf-8"
    delimiter: str = ";"
    quote_char: str | None = '"'
    line_terminator: LineTerminatorOption = "auto"
    has_header: bool = True
    skip_rows: int = 0
    all_as_text: bool = False
    column_types: dict[int, ImportColumnType] = field(default_factory=dict)
    import_date_target_format: str = "YYYY-MM-DD"
    trim_whitespace: bool = False
    # Phase 35: multi-format import ("auto" | "csv" | "spreadsheet") + worksheet selection.
    source_format: str = "auto"
    sheet_name: str | None = None
    # Phase 36: JSON/NDJSON (record-array path, object flattening; depth 0 = unlimited).
    json_array_path: str | None = None
    json_flatten: bool = True
    json_flatten_depth: int = 0
    # Phase 37: XML (record element path, attribute columns, namespace stripping).
    xml_record_path: str | None = None
    xml_include_attributes: bool = True
    xml_strip_namespaces: bool = True
    # Phase 53c (Option E): opt-in cell truncation limit on import (None = 100% lossless).
    max_cell_chars: int | None = None


@dataclass(slots=True)
class DateConversionConfig:
    """Configuration for converting date/datetime formats in one or more columns."""

    col_ids: list[str]
    source_mode: DateOrderMode = "auto_dmy"
    custom_source_format: str = ""
    target_format: str = "TT.MM.JJJJ"
    locale: Literal["de", "en"] = "de"
    keep_unparsed: bool = True
    in_place: bool = True
    new_col_name: str | None = None


@dataclass(slots=True)
class ColumnTypeConversionConfig:
    """Configuration for converting column data types between Text and Numeric types."""

    col_ids: list[str]
    target_type: ColumnTargetType = "number"
    decimal_separator: DecimalSeparatorMode = "auto"
    on_unparsable: UnparsableNumberPolicy = "null"
    in_place: bool = True
    new_col_name: str | None = None


@dataclass(slots=True)
class CsvExportConfig:
    """Configuration for streaming a TableSnapshot out to a CSV file."""

    path: Path
    encoding: str = "utf-8"
    delimiter: str = ";"
    quote_char: str | None = '"'
    line_terminator: ConcreteLineTerminator = "\r\n"
    include_header: bool = True
    strict_encoding: bool = True
    # Phase 39b: opt-in CSV/Excel formula neutralization (default False = 100% raw data fidelity).
    sanitize_formulas: bool = False


@dataclass(slots=True)
class SniffResult:
    """Auto-detected CSV dialect and preview rows for the Import Wizard."""

    detected_config: CsvImportConfig
    detected_eol_display: str
    preview_headers: list[str]
    preview_rows: list[list[str]]
    had_encoding_replacements: bool = False
    # Phase 35: spreadsheet worksheets ("csv" sources leave this empty).
    available_sheets: list[str] = field(default_factory=list)
    source_format: str = "csv"
    # Phase 36: JSON record-array paths found in the sample and the layout (ndjson|json).
    available_json_paths: list[str] = field(default_factory=list)
    json_layout: str = ""
    # Phase 37: XML record-element paths discovered in the sample.
    available_xml_paths: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ColumnRef:
    """Metadata mapping a logical column in a TableSnapshot to its physical Arrow IPC file."""

    col_id: str
    name: str
    ipc_path: Path | None
    physical_name: str
    dtype: pl.DataType
    is_date: bool = False


FilterCombinator = Literal["and", "or"]


@dataclass(frozen=True, slots=True)
class FilterCondition:
    """Single column filter rule combined via logical AND/OR within ordered stages."""

    col_id: str
    op: FilterOperator
    value: Any = None
    value2: Any = None
    case_sensitive: bool = False
    stage: int = 0
    combinator: FilterCombinator = "and"


@dataclass(frozen=True, slots=True)
class SortSpec:
    """Single sort key specification within a multi-column sort."""

    col_id: str
    descending: bool = False
    nulls_last: bool = True


@dataclass(frozen=True, slots=True)
class SelectionStats:
    """Quick summary statistics displayed in the Calc-like status bar."""

    cell_count: int
    non_empty_count: int
    numeric_count: int
    sum_val: float | None = None
    avg_val: float | None = None
    min_val: float | None = None
    max_val: float | None = None


@dataclass(frozen=True, slots=True)
class TableSnapshot:
    """Immutable document checkpoint enabling O(1) Undo/Redo without full data copies."""

    description: str
    physical_row_count: int
    columns: tuple[ColumnRef, ...]
    base_row_ids_path: Path | None
    total_rows: int
    view_row_ids_path: Path | None
    visible_rows: int
    active_filters: tuple[FilterCondition, ...] = ()
    active_sorts: tuple[SortSpec, ...] = ()
    overlay_version: int = 0


MemoryMode = Literal["eco", "auto", "turbo"]


@dataclass(frozen=True, slots=True)
class ImportDiagnostics:
    """Diagnostics captured during CSV import regarding jagged rows, decoding, and quotes."""

    header_col_count: int = 0
    max_col_count: int = 0
    too_long_row_count: int = 0
    too_short_row_count: int = 0
    decoding_error_count: int = 0
    nul_byte_count: int = 0
    unclosed_quote_at_eof: bool = False
    suspicious_multiline_cell_count: int = 0
    skipped_record_count: int = 0  # Phase 36: unparsable NDJSON lines that were skipped
    formula_error_cell_count: int = 0  # Phase 39: spreadsheet error/missing formula cache cells
    # Phase 53c (Option C/E): oversized-cell telemetry (> OVERSIZED_CELL_DIAGNOSTIC_CHARS)
    oversized_cell_count: int = 0
    max_cell_chars: int = 0
    max_row_bytes: int = 0
    truncated_cell_count: int = 0

    @property
    def has_oversized_cells(self) -> bool:
        return self.oversized_cell_count > 0

    @property
    def jagged_row_count(self) -> int:
        return self.too_long_row_count + self.too_short_row_count

    @property
    def has_jagged_rows(self) -> bool:
        return self.jagged_row_count > 0

    @property
    def has_decoding_errors(self) -> bool:
        return self.decoding_error_count > 0

    @property
    def has_nul_bytes(self) -> bool:
        return self.nul_byte_count > 0

    @property
    def has_quote_anomalies(self) -> bool:
        return self.unclosed_quote_at_eof or self.suspicious_multiline_cell_count > 0

    @property
    def has_integrity_warnings(self) -> bool:
        return self.has_decoding_errors or self.has_nul_bytes or self.has_quote_anomalies


@dataclass(frozen=True, slots=True)
class ExpressionRunStats:
    """Telemetry captured during `apply_expression_column` execution."""

    row_count: int = 0
    error_count: int = 0
    first_error_row: int | None = None
    first_error_code: str | None = None
    first_error_detail: str | None = None
    vectorized: bool = True


@dataclass(frozen=True, slots=True)
class MemoryStatus:
    """Live RAM and LRU column-block cache telemetry for adaptive memory modes."""

    mode: MemoryMode
    rss_bytes: int
    cache_used_bytes: int
    cache_budget_bytes: int
    hit_count: int
    miss_count: int
    in_memory_files: int = 0
    spilled_files: int = 0
    disk_read_count: int = 0
    disk_write_count: int = 0
