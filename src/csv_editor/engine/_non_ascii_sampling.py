"""Shared deterministic, budgeted non-ASCII sampling core for the mojibake samplers.

Used by both the multi-column sampler (`_columns.sample_non_ascii_values_multi_op`) and the
single-column sampler (`mojibake.collect_non_ascii_sample_from_snapshot`).

Guarantees:
- Physical rows shadowed by an `EditOverlay` edit never leak their stale IPC value
  (no phantom mojibake after a manual fix).
- Giant cells are windowed *inside Polars* (around the first non-ASCII char) before
  `.unique(maintain_order=True)` / `.to_list()`; the whole sample stays within
  `SAMPLE_TEXT_BUDGET_BYTES`.
- Deterministic order (`maintain_order=True`, batch-major, stable column order).
- Two-stage early-stop: batch 0 is always scanned; automatic follow-up batches run only
  while evidence is insufficient and within a hard batch/time budget; `deep_scan=True`
  skips the evidence early-stop and continues until the table ends or the hard sample
  budget is reached (cooperative `CancelToken`).
- The live-row membership is computed by the caller (exactly once) and passed in.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa

from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    INSERTED_ROW_BIT,
    CancelToken,
    ColumnRef,
    ProgressCallback,
    TableSnapshot,
    noop_progress,
)
from csv_editor.i18n import t

# Window kept around the first non-ASCII character of a (possibly giant) cell.
SAMPLE_WINDOW_BEFORE_CHARS: int = 96
SAMPLE_WINDOW_AFTER_CHARS: int = 159
SAMPLE_CELL_MAX_CHARS: int = SAMPLE_WINDOW_BEFORE_CHARS + 1 + SAMPLE_WINDOW_AFTER_CHARS  # 256

# Hard upper bounds for one sample.
SAMPLE_TEXT_BUDGET_BYTES: int = 32 * 1024
SAMPLE_MAX_VALUES: int = 500
SAMPLE_MAX_NON_ASCII_CHARS: int = 2_000

# Evidence thresholds: enough to rank hypotheses, so no further scanning is needed.
EVIDENCE_MIN_UNIQUE_VALUES: int = 30
EVIDENCE_MIN_NON_ASCII_CHARS: int = 200

# Automatic follow-up scan after batch 0 (the explicit deep scan ignores both limits).
AUTO_SCAN_MAX_BATCHES: int = 20
AUTO_SCAN_TIME_BUDGET_S: float = 0.5

_NON_ASCII_POLARS_RE: str = r"[^\x00-\x7F]"
_WINDOW_POLARS_RE: str = (
    rf"(?s)([\x00-\x7F]{{0,{SAMPLE_WINDOW_BEFORE_CHARS}}}[^\x00-\x7F]"
    rf".{{0,{SAMPLE_WINDOW_AFTER_CHARS}}})"
)
_NON_ASCII_PY_RE = re.compile(r"[^\x00-\x7F]")


@dataclass(frozen=True, slots=True)
class NonAsciiSampleResult:
    """Outcome of a budgeted non-ASCII sampling run (headers tagged apart from cells)."""

    header_samples: list[str]
    cell_samples: list[str]
    scanned_batches: int = 0
    total_batches: int = 0
    non_ascii_chars: int = 0
    text_bytes: int = 0
    has_unscanned_batches: bool = False
    cell_sample_cols: list[str] = field(default_factory=list)
    hit_sample_limit: bool = False

    @property
    def samples(self) -> list[str]:
        """Headers first, then cell values (backward-compatible flat list)."""
        return [*self.header_samples, *self.cell_samples]

    @property
    def unique_count(self) -> int:
        return len(self.header_samples) + len(self.cell_samples)

    @property
    def is_partial_scan(self) -> bool:
        """True when the UI should offer an explicit deep scan of the whole table.

        Exactly when unscanned batches remain AND fewer than 30 unique non-ASCII values AND
        fewer than 200 non-ASCII characters were found.
        """
        return (
            self.has_unscanned_batches
            and self.unique_count < EVIDENCE_MIN_UNIQUE_VALUES
            and self.non_ascii_chars < EVIDENCE_MIN_NON_ASCII_CHARS
        )


def cap_cell_window(text: str) -> str:
    """Return `text` unchanged, or a short window around its first non-ASCII character."""
    if len(text) <= SAMPLE_CELL_MAX_CHARS:
        return text
    m = _NON_ASCII_PY_RE.search(text)
    if m is None:
        return text[:SAMPLE_CELL_MAX_CHARS]
    start = max(0, m.start() - SAMPLE_WINDOW_BEFORE_CHARS)
    end = m.start() + 1 + SAMPLE_WINDOW_AFTER_CHARS
    return text[start:end]


def cap_series_windows(non_ascii: pl.Series) -> pl.Series:
    """Window oversized strings in Polars (before `.unique()` / `.to_list()`)."""
    long_idx = (non_ascii.str.len_chars() > SAMPLE_CELL_MAX_CHARS).arg_true()
    if len(long_idx) == 0:
        return non_ascii
    long_vals = non_ascii.gather(long_idx)
    capped = long_vals.str.extract(_WINDOW_POLARS_RE, 1).fill_null(
        long_vals.str.slice(0, SAMPLE_CELL_MAX_CHARS)
    )
    return non_ascii.scatter(long_idx, capped)


def _count_non_ascii_chars(text: str) -> int:
    return sum(1 for ch in text if ord(ch) >= 128)


class _SampleCollector:
    """Dedupes samples and enforces value-count / non-ASCII-char / byte budgets."""

    def __init__(
        self,
        max_values: int,
        per_col_limit: int,
        col_ids: list[str],
        col_names: dict[str, str] | None = None,
    ) -> None:
        self.max_values = max_values
        self.per_col_limit = per_col_limit
        self.seen: set[str] = set()
        self.headers: list[str] = []
        self.cells: list[str] = []
        self.cell_cols: list[str] = []
        self.col_names: dict[str, str] = col_names or {}
        self.col_counts: dict[str, int] = dict.fromkeys(col_ids, 0)
        self.text_bytes = 0
        self.non_ascii_chars = 0
        self.full = False

    @property
    def unique_count(self) -> int:
        return len(self.headers) + len(self.cells)

    def evidence_reached(self) -> bool:
        return (
            self.unique_count >= EVIDENCE_MIN_UNIQUE_VALUES
            or self.non_ascii_chars >= EVIDENCE_MIN_NON_ASCII_CHARS
        )

    def _accept(self, text: str) -> bool:
        nbytes = len(text.encode("utf-8", errors="replace"))
        if self.text_bytes + nbytes > SAMPLE_TEXT_BUDGET_BYTES:
            self.full = True
            return False
        self.seen.add(text)
        self.text_bytes += nbytes
        self.non_ascii_chars += _count_non_ascii_chars(text)
        if (
            self.unique_count + 1 >= self.max_values
            or self.non_ascii_chars >= SAMPLE_MAX_NON_ASCII_CHARS
            or self.text_bytes >= SAMPLE_TEXT_BUDGET_BYTES
        ):
            self.full = True
        return True

    def add_header(self, name: str) -> None:
        if self.full or not name or name.isascii():
            return
        text = cap_cell_window(name)
        if text in self.seen or not self._accept(text):
            return
        self.headers.append(text)

    def add_cell(self, cid: str, val: Any) -> bool:
        """Add one cell value; returns True when the whole collector is full."""
        if self.full:
            return True
        if val is None or self.col_counts[cid] >= self.per_col_limit:
            return self.full
        raw = val if isinstance(val, str) else str(val)
        if not raw or raw.isascii():
            return self.full
        text = cap_cell_window(raw)
        if text in self.seen:
            return self.full
        if self._accept(text):
            self.cells.append(text)
            self.cell_cols.append(self.col_names.get(cid, cid))
            self.col_counts[cid] += 1
        return self.full


def scan_non_ascii_samples(
    snapshot: TableSnapshot,
    col_refs: list[ColumnRef],
    overlay: EditOverlay,
    temp_store: TempStore,
    *,
    live_phys_mask: np.ndarray | None,
    live_inserted_set: set[int] | None,
    max_samples: int = 200,
    max_scan_batches: int = AUTO_SCAN_MAX_BATCHES,
    deep_scan: bool = False,
    include_headers: bool = True,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    time_budget_s: float | None = AUTO_SCAN_TIME_BUDGET_S,
) -> NonAsciiSampleResult:
    """Collect a budgeted, deterministic sample of unique non-ASCII values (see module doc)."""
    if not col_refs or max_samples <= 0:
        return NonAsciiSampleResult([], [])

    max_values = min(int(max_samples), SAMPLE_MAX_VALUES)
    per_col_limit = min(
        max_values,
        max(EVIDENCE_MIN_UNIQUE_VALUES, (max_values + len(col_refs) - 1) // len(col_refs)),
    )
    collector = _SampleCollector(
        max_values,
        per_col_limit,
        [c.col_id for c in col_refs],
        col_names={c.col_id: c.name for c in col_refs},
    )

    # 1. Non-ASCII column headers (tagged separately from cell values)
    if include_headers:
        for col_ref in col_refs:
            if cancel is not None:
                cancel.raise_if_cancelled()
            collector.add_header(col_ref.name)

    phys_count = snapshot.physical_row_count

    # 2. Overlay edits: sample the live edited values first AND remember which physical rows
    #    are shadowed so their stale IPC values are hidden during the batch scan.
    shadow: dict[str, dict[int, list[int]]] = {}
    for col_ref in col_refs:
        cid = col_ref.col_id
        col_edits = overlay.get(cid)
        if not col_edits:
            continue
        col_shadow: dict[int, list[int]] = {}
        for pid, val in sorted(col_edits.items()):
            if cancel is not None:
                cancel.raise_if_cancelled()
            if 0 <= pid < phys_count:
                col_shadow.setdefault(pid // BATCH_SIZE, []).append(pid % BATCH_SIZE)
                if live_phys_mask is not None and not live_phys_mask[pid]:
                    continue
            elif pid >= INSERTED_ROW_BIT:
                if live_inserted_set is not None and pid not in live_inserted_set:
                    continue
            else:
                continue
            collector.add_cell(cid, val)
        if col_shadow:
            shadow[cid] = col_shadow

    if phys_count <= 0 or (not deep_scan and max_scan_batches <= 0) or collector.full:
        return _result(collector, 0, 0, False)

    # 3. Group string columns by IPC file
    groups: dict[Any, list[ColumnRef]] = {}
    for col_ref in col_refs:
        if col_ref.ipc_path is not None:
            groups.setdefault(col_ref.ipc_path, []).append(col_ref)

    max_phys_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE
    active: list[tuple[Any, list[ColumnRef], int]] = []
    for g_path, g_cols in groups.items():
        reader = temp_store.open_reader(g_path)
        schema = reader.schema
        str_cols: list[ColumnRef] = []
        for col_ref in g_cols:
            f_idx = schema.get_field_index(col_ref.physical_name)
            if f_idx < 0:
                continue
            f_type = schema.field(f_idx).type
            if pa.types.is_string(f_type) or pa.types.is_large_string(f_type):
                str_cols.append(col_ref)
        if str_cols:
            active.append((g_path, str_cols, min(reader.num_record_batches, max_phys_batches)))

    total_batches = max((n for _p, _c, n in active), default=0)
    if total_batches == 0:
        return _result(collector, 0, 0, False)

    started = time.monotonic()
    scanned = 0
    exhausted_needs = False
    for b_idx in range(total_batches):
        if cancel is not None:
            cancel.raise_if_cancelled()
        if collector.full:
            break
        if b_idx >= 1:
            # Stage 2: automatic follow-up scan stops on sufficient evidence or batch/time cap.
            # Explicit deep_scan ("Search Further") skips evidence early-stop and continues
            # until the table ends or the hard sample budget fills.
            if not deep_scan:
                if collector.evidence_reached():
                    break
                if b_idx >= max_scan_batches:
                    break
                if time_budget_s is not None and time.monotonic() - started > time_budget_s:
                    break
        any_needed = False
        for g_path, g_cols, g_batches in active:
            if b_idx >= g_batches:
                continue
            needed = [c for c in g_cols if collector.col_counts[c.col_id] < per_col_limit]
            if not needed:
                continue
            any_needed = True
            _scan_batch(
                g_path, needed, b_idx, phys_count, temp_store, collector, shadow,
                live_phys_mask, cancel,
            )
            if collector.full:
                break
        if not any_needed:
            exhausted_needs = True
            break
        scanned = b_idx + 1
        pct = min(99, (scanned * 100) // total_batches)
        progress(pct, t("engine.mojibake.scan_progress", batch=scanned, total=total_batches))

    if scanned > 0:
        progress(100, t("engine.mojibake.scan_progress", batch=scanned, total=total_batches))
    has_unscanned = scanned < total_batches and not exhausted_needs and not collector.full
    hit_limit = (collector.full or exhausted_needs) and scanned < total_batches
    return _result(collector, scanned, total_batches, has_unscanned, hit_limit)


def _result(
    collector: _SampleCollector,
    scanned: int,
    total: int,
    has_unscanned: bool,
    hit_sample_limit: bool = False,
) -> NonAsciiSampleResult:
    return NonAsciiSampleResult(
        header_samples=list(collector.headers),
        cell_samples=list(collector.cells),
        scanned_batches=scanned,
        total_batches=total,
        non_ascii_chars=collector.non_ascii_chars,
        text_bytes=collector.text_bytes,
        has_unscanned_batches=has_unscanned,
        cell_sample_cols=list(collector.cell_cols),
        hit_sample_limit=hit_sample_limit,
    )


def _scan_batch(
    g_path: Any,
    cols: list[ColumnRef],
    b_idx: int,
    phys_count: int,
    temp_store: TempStore,
    collector: _SampleCollector,
    shadow: dict[str, dict[int, list[int]]],
    live_phys_mask: np.ndarray | None,
    cancel: CancelToken | None,
) -> None:
    b_start = b_idx * BATCH_SIZE
    expected = min(BATCH_SIZE, phys_count - b_start)
    if expected <= 0:
        return
    live_slice = (
        live_phys_mask[b_start : b_start + expected] if live_phys_mask is not None else None
    )
    arrs = temp_store.get_columns_batch(
        g_path, b_idx, [c.physical_name for c in cols], use_cache=False
    )
    for col_ref, arr in zip(cols, arrs, strict=True):
        if cancel is not None:
            cancel.raise_if_cancelled()
        cid = col_ref.col_id
        rem_col = collector.per_col_limit - collector.col_counts[cid]
        if rem_col <= 0:
            continue
        if len(arr) > expected:
            arr = arr.slice(0, expected)
        s_raw = pl.from_arrow(arr)
        if not isinstance(s_raw, pl.Series) or s_raw.dtype != pl.String:
            continue

        keep = live_slice
        shadow_offs = shadow.get(cid, {}).get(b_idx)
        if shadow_offs:
            keep = live_slice.copy() if live_slice is not None else np.ones(expected, np.bool_)
            valid_offs = [o for o in shadow_offs if 0 <= o < len(keep)]
            if valid_offs:
                keep[valid_offs] = False
        if keep is not None and len(keep) == len(s_raw):
            s_raw = s_raw.filter(pl.Series("_m", keep))
        if len(s_raw) == 0:
            continue

        non_ascii = s_raw.filter(s_raw.str.contains(_NON_ASCII_POLARS_RE).fill_null(False))
        if len(non_ascii) == 0:
            continue
        non_ascii = cap_series_windows(non_ascii)
        head_n = rem_col + len(collector.seen)
        for val in non_ascii.unique(maintain_order=True).head(head_n).to_list():
            if collector.add_cell(cid, val):
                return
            if collector.col_counts[cid] >= collector.per_col_limit:
                break
