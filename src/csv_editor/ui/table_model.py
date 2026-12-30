"""Virtual Qt table model backed by an LRU PageCache of plain Python lists.

Designed for 1M-10M+ rows at 60 FPS:
- `data()` performs ZERO disk I/O and ZERO PyArrow/Rust FFI calls.
- Cache hits resolve in < 1 µs from `OrderedDict[int, dict[str, list[Any]]]`.
- Cache misses return `""` immediately and schedule a debounced LIFO background fetch
  (target page + adjacent page), emitting `dataChanged` upon completion.
"""

from __future__ import annotations

import functools
import logging
import math
import re
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    Qt,
    Signal,
)
from PySide6.QtGui import QBrush, QColor, QFont, QGuiApplication, QPalette

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import (
    DISPLAY_TRUNCATION_CHARS,
    PAGE_SIZE,
    CancelToken,
    NumberDisplayFormat,
    TableSnapshot,
    excel_col_name,
)
from csv_editor.i18n import t
from csv_editor.ui._text_safety import safe_tooltip
from csv_editor.ui.workers import (
    DebouncedPageFetcher,
    PreparedPagePayload,
    estimate_col_values_bytes,
)

logger = logging.getLogger(__name__)

MAX_CACHED_PAGES: int = 8
PAGE_CACHE_BYTE_CAP_ECO: int = 48 * 1024 * 1024
PAGE_CACHE_BYTE_CAP_DEFAULT: int = 192 * 1024 * 1024
HORIZONTAL_COL_BUFFER: int = 8
PHANTOM_EXTRA_COLS: int = 10
PHANTOM_EXTRA_ROWS: int = 10
PHANTOM_ASYNC_ROW_THRESHOLD: int = 50_000


def _estimate_col_values_bytes(vals: Sequence[Any]) -> int:
    """Fast approximate Python heap byte estimate for one cached page column list."""
    return estimate_col_values_bytes(vals)


def _estimate_single_value_bytes(v: Any) -> int:
    """Fast approximate Python heap byte estimate for a single cached cell value."""
    if v is None:
        return 0
    if isinstance(v, str):
        return 56 + len(v)
    if isinstance(v, (int, float)):
        return 28
    return 48

VALID_NUMBER_DISPLAY_FORMATS: frozenset[str] = frozenset(
    {"international", "german", "dot_only", "comma_only"}
)

_ALIGN_LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
_ALIGN_RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
_ROLE_DISPLAY = Qt.ItemDataRole.DisplayRole
_ROLE_FOREGROUND = Qt.ItemDataRole.ForegroundRole
_ROLE_FONT = Qt.ItemDataRole.FontRole
_ROLE_TOOLTIP = Qt.ItemDataRole.ToolTipRole
_ORIENT_HORIZONTAL = Qt.Orientation.Horizontal
_ORIENT_VERTICAL = Qt.Orientation.Vertical

_DATE_VALUE_RE = re.compile(
    r"^(?:"
    r"\d{1,4}[./-]\d{1,2}(?:[./-]\d{1,4})?"
    r"(?:[ T]\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:[Zz]|[+-]\d{2}:?\d{2})?)?"
    r"|\d{8}"
    r"|\d{1,2}\.?\s+[A-Za-zÄÖÜäöüß]{3,12}\.?\s+\d{2,4}"
    r"|[A-Za-zÄÖÜäöüß]{3,12}\s+\d{2,4}"
    r"|Q[1-4]\s*[/\- ]?\s*\d{2,4}"
    r"|KW\s*\d{1,2}(?:\s*[/\- ]\s*\d{2,4})?"
    r"|\d{4}-W\d{1,2}"
    r")$"
)


@functools.lru_cache(maxsize=4096)
def _is_recognized_date_text(val: str) -> bool:
    """Return True if a non-empty string matches a recognized date/datetime display pattern."""
    s = val.strip()
    return bool(s and _DATE_VALUE_RE.match(s))


def format_number_display(val: int | float, fmt: NumberDisplayFormat) -> str:
    """Format a Python int/float (excluding bool) for DisplayRole in < 1 µs."""
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        if fmt == "international":
            return f"{val:,}"
        if fmt == "german":
            return f"{val:,}".replace(",", ".")
        return str(val)
    # float: preserve full shortest-representation precision from Python str(float)
    s = str(val)
    if fmt == "dot_only":
        return s
    if not math.isfinite(val):
        return s
    if "e" in s or "E" in s:
        return s.replace(".", ",") if fmt in ("german", "comma_only") else s
    if fmt == "comma_only":
        return s.replace(".", ",")
    int_part, sep, frac_part = s.partition(".")
    needs_group = len(int_part) > (4 if int_part.startswith("-") else 3)
    if fmt == "international":
        if not needs_group:
            return s
        grouped = f"{int(int_part):,}"
        return f"{grouped}.{frac_part}" if sep else grouped
    # "german"
    if not needs_group:
        return f"{int_part},{frac_part}" if sep else int_part
    grouped = f"{int(int_part):,}".replace(",", ".")
    return f"{grouped},{frac_part}" if sep else grouped


def format_number_edit(val: int | float, fmt: NumberDisplayFormat) -> str:
    """Format a Python int/float (excluding bool) for EditRole without thousands separators."""
    if isinstance(val, bool) or isinstance(val, int):
        return str(val)
    s = str(val)
    if fmt in ("german", "comma_only") and math.isfinite(val):
        return s.replace(".", ",")
    return s

ModelTaskRunnerCallback = Callable[
    [str, str, Callable[[CancelToken, Callable[[int, str], None]], Any], Callable[[Any], None]],
    None,
]


def _resolve_filtered_row_header_brush() -> QBrush:
    """Return a theme-compatible Calc/Excel-style blue highlight brush for filtered row headers."""
    app = QGuiApplication.instance()
    if isinstance(app, QGuiApplication):
        bg = app.palette().color(QPalette.ColorRole.Window)
        if bg.lightness() < 128:
            return QBrush(QColor("#7CC4FA"))
    return QBrush(QColor("#1A5FB4"))


class VirtualCsvTableModel(QAbstractTableModel):
    """High-performance virtual QAbstractTableModel with 8-page LRU cache."""

    snapshot_changed = Signal(object)
    page_fetch_failed = Signal(int, str)
    formula_cell_entered = Signal(int, int, str)

    def __init__(
        self,
        engine: CsvEngine,
        parent: QObject | None = None,
        page_size: int = PAGE_SIZE,
        max_cached_pages: int = MAX_CACHED_PAGES,
        debounce_ms: int = 21,
        phantom_enabled: bool = True,
        number_display_format: NumberDisplayFormat = "dot_only",
        max_cached_bytes: int | None = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._page_size = page_size
        self._max_cached_pages = max(1, max_cached_pages)
        if max_cached_bytes is None:
            mem_mode = engine.get_memory_status().mode
            default_cap = (
                PAGE_CACHE_BYTE_CAP_ECO if mem_mode == "eco" else PAGE_CACHE_BYTE_CAP_DEFAULT
            )
            self._max_cached_bytes = default_cap
        else:
            self._max_cached_bytes = max(4096, int(max_cached_bytes))
        self._read_only: bool = False
        self._phantom_enabled: bool = bool(phantom_enabled)
        self._number_display_format: NumberDisplayFormat = (
            number_display_format
            if number_display_format in VALID_NUMBER_DISPLAY_FORMATS
            else "dot_only"
        )
        self._phantom_header_brush = QBrush(QColor("#888888"))
        self._filtered_row_header_brush = _resolve_filtered_row_header_brush()
        self._filtered_header_font = QFont()
        self._filtered_header_font.setBold(True)
        self._task_runner: ModelTaskRunnerCallback | None = None

        self._snapshot: TableSnapshot | None = None
        self._row_count: int = 0
        self._total_rows: int = 0
        self._col_count: int = 0
        self._max_page: int = -1
        self._filtered_unsorted: bool = False
        self._col_ids: tuple[str, ...] = ()
        self._col_id_to_idx: dict[str, int] = {}
        self._col_is_numeric: tuple[bool, ...] = ()
        self._col_is_date: tuple[bool, ...] = ()
        self._header_labels: tuple[str, ...] = ()
        self._header_tooltips: tuple[str, ...] = ()
        self._filtered_col_ids: frozenset[str] = frozenset()
        self._regex_filtered_col_ids: frozenset[str] = frozenset()
        self._sort_directions: dict[str, bool] = {}

        self._viewport_first_row: int = 0
        self._viewport_last_row: int = 0
        self._visible_col_range: tuple[int, int] | None = None
        self._frozen_col_count: int = 0

        self._generation: int = 0
        self._page_cache: OrderedDict[int, dict[str, list[Any]]] = OrderedDict()
        self._page_col_bytes: dict[int, dict[str, int]] = {}
        self._page_row_numbers: dict[int, list[int]] = {}
        self._page_row_num_bytes: dict[int, int] = {}
        self._cached_bytes: int = 0
        self._page_formulas: dict[int, dict[tuple[int, str], str]] = {}
        self._page_truncated: dict[int, set[tuple[int, str]]] = {}
        self._known_formulas: dict[tuple[int, str], str] = {}
        self._formulas_by_snapshot_key: OrderedDict[
            tuple[int, object, object], dict[tuple[int, str], str]
        ] = OrderedDict()

        self._fetcher = DebouncedPageFetcher(
            engine=engine,
            page_size=page_size,
            debounce_ms=debounce_ms,
            parent=self,
        )
        self._fetcher.page_loaded.connect(self._on_page_loaded)
        self._fetcher.page_failed.connect(self._on_page_failed)

    @property
    def engine(self) -> CsvEngine:
        return self._engine

    def wait_for_done(self, timeout_ms: int = 5000) -> bool:
        """Wait for all in-flight viewport page fetches to finish."""
        return self._fetcher.wait_for_done(timeout_ms=timeout_ms)

    def shutdown(self, timeout_ms: int = 5000) -> bool:
        """Invalidate pending viewport fetches and drain `DebouncedPageFetcher` before close."""
        self._generation += 1
        return self._fetcher.shutdown(timeout_ms=timeout_ms)

    @property
    def snapshot(self) -> TableSnapshot | None:
        return self._snapshot

    @property
    def data_row_count(self) -> int:
        """Number of real CSV rows currently visible (excluding trailing phantom rows)."""
        return self._row_count

    @property
    def total_row_count(self) -> int:
        """Total unfiltered row count in the active snapshot (or 0 if none)."""
        return self._total_rows

    @property
    def is_filtered_unsorted(self) -> bool:
        """True when a filter is active without sorting (Calc-style original row numbers)."""
        return self._filtered_unsorted

    def display_row_number(self, visual_row: int) -> int | None:
        """Return the 1-based row number shown in the vertical header for `visual_row` (O(1)).

        In filter-only mode, returns the cached 1-based unfiltered row number (or `None` while
        the page is still loading). For phantom rows, returns `total_rows + 1 + offset` in
        filter-only mode and `visual_row + 1` otherwise.
        """
        if visual_row < 0:
            return None
        if 0 <= visual_row < self._row_count:
            if not self._filtered_unsorted:
                return visual_row + 1
            page_idx = visual_row // self._page_size
            nums = self._page_row_numbers.get(page_idx)
            if nums is not None:
                local = visual_row - page_idx * self._page_size
                if local < len(nums):
                    return nums[local]
            return None
        if self.is_phantom_row(visual_row):
            if self._filtered_unsorted:
                return self._total_rows + 1 + (visual_row - self._row_count)
            return visual_row + 1
        return None

    @property
    def data_col_count(self) -> int:
        """Number of real CSV columns (excluding trailing phantom columns)."""
        return self._col_count

    @property
    def read_only(self) -> bool:
        """Whether cell edits and phantom materialization are centrally blocked."""
        return self._read_only

    def set_read_only(self, read_only: bool) -> None:
        """Enable or disable central read-only enforcement on the table model."""
        new_ro = bool(read_only)
        if new_ro == self._read_only:
            return
        self._read_only = new_ro
        self.set_phantom_enabled(not new_ro)

    @property
    def phantom_enabled(self) -> bool:
        """Whether trailing phantom rows/columns are exposed (False in read-only mode)."""
        return self._phantom_enabled

    @property
    def phantom_row_count(self) -> int:
        """Number of extra virtual phantom rows currently shown below the real data."""
        return PHANTOM_EXTRA_ROWS if (self._snapshot is not None and self._phantom_enabled) else 0

    @property
    def phantom_col_count(self) -> int:
        """Number of extra virtual phantom columns currently shown right of the real data."""
        return PHANTOM_EXTRA_COLS if (self._snapshot is not None and self._phantom_enabled) else 0

    def is_phantom_row(self, row: int) -> bool:
        """Return True if `row` lies in the virtual phantom area below the real data."""
        return (
            self._snapshot is not None
            and self._phantom_enabled
            and self._row_count <= row < self._row_count + PHANTOM_EXTRA_ROWS
        )

    def is_phantom_col(self, col: int) -> bool:
        """Return True if `col` lies in the virtual phantom area right of the real data."""
        return (
            self._snapshot is not None
            and self._phantom_enabled
            and self._col_count <= col < self._col_count + PHANTOM_EXTRA_COLS
        )

    def is_phantom_cell(self, row: int, col: int) -> bool:
        """Return True if `(row, col)` lies in a phantom row or phantom column."""
        return self.is_phantom_row(row) or self.is_phantom_col(col)

    def set_phantom_enabled(self, enabled: bool) -> None:
        """Enable or disable phantom rows/columns (e.g. disabled in read-only mode)."""
        new_state = bool(enabled)
        if new_state == self._phantom_enabled:
            return
        if self._snapshot is None:
            self._phantom_enabled = new_state
            return
        self.beginResetModel()
        self._phantom_enabled = new_state
        self.endResetModel()

    def set_task_runner(self, task_runner: ModelTaskRunnerCallback | None) -> None:
        """Attach an async task runner used when materializing phantom rows on >500k tables."""
        self._task_runner = task_runner

    def col_id_at(self, col_idx: int) -> str | None:
        """Return the stable `col_id` for visual column index `col_idx`, or None."""
        if 0 <= col_idx < self._col_count:
            return self._col_ids[col_idx]
        return None

    @property
    def cached_page_indices(self) -> list[int]:
        """Return currently cached page indices in LRU -> MRU order."""
        return list(self._page_cache.keys())

    @property
    def number_display_format(self) -> NumberDisplayFormat:
        """Return the active global number display format for numeric cells."""
        return self._number_display_format

    def set_number_display_format(self, fmt: NumberDisplayFormat) -> None:
        """Switch global numeric display formatting immediately without invalidating PageCache."""
        if fmt not in VALID_NUMBER_DISPLAY_FORMATS:
            raise ValueError(f"Unsupported number display format: {fmt!r}")
        if fmt == self._number_display_format:
            return
        self._number_display_format = fmt
        if self._row_count > 0 and self._col_count > 0:
            self.dataChanged.emit(
                self.index(0, 0),
                self.index(self._row_count - 1, self._col_count - 1),
                [Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole],
            )

    @property
    def max_cached_pages(self) -> int:
        return self._max_cached_pages

    @property
    def max_cached_bytes(self) -> int:
        return self._max_cached_bytes

    @property
    def cached_bytes(self) -> int:
        return self._cached_bytes

    def set_max_cached_pages(self, max_pages: int) -> None:
        """Dynamically adjust the PageCache capacity (e.g. 8 in Eco, 64 in Auto/Turbo >= 2 GB)."""
        self._max_cached_pages = max(1, int(max_pages))
        self._evict_if_needed()

    def set_max_cached_bytes(self, max_bytes: int) -> None:
        """Dynamically adjust the hard PageCache byte cap (48 MB in Eco, 192 MB in Auto/Turbo)."""
        self._max_cached_bytes = max(4096, int(max_bytes))
        self._evict_if_needed()

    def _desired_col_ids(self, include_col_id: str | None = None) -> tuple[str, ...] | None:
        """Return projected column IDs for the active viewport window, or None for all columns."""
        if self._col_count <= 0:
            return ()
        if self._visible_col_range is None:
            return None
        first_c, last_c = self._visible_col_range
        lo = max(0, first_c - HORIZONTAL_COL_BUFFER)
        hi = min(self._col_count - 1, last_c + HORIZONTAL_COL_BUFFER)
        frozen = min(self._col_count, max(0, self._frozen_col_count))
        if lo <= frozen and hi >= self._col_count - 1:
            return None
        indices: list[int] = list(range(frozen))
        for c in range(max(frozen, lo), hi + 1):
            indices.append(c)
        out = [self._col_ids[c] for c in indices]
        if include_col_id is not None and include_col_id in self._col_id_to_idx:
            if include_col_id not in out:
                out.append(include_col_id)
        return tuple(out)

    def _viewport_page_indices(self) -> list[int]:
        """Return up to 3 page indices covering the currently tracked viewport row range."""
        if self._max_page < 0:
            return []
        p_lo = max(0, min(self._max_page, self._viewport_first_row // self._page_size))
        p_hi = max(p_lo, min(self._max_page, self._viewport_last_row // self._page_size))
        p_hi = min(p_hi, p_lo + 2)
        return list(range(p_lo, p_hi + 1))

    def set_viewport_window(
        self,
        first_row: int,
        last_row: int,
        first_col: int,
        last_col: int,
        frozen_cols: int = 0,
    ) -> None:
        """Report the visible row/column viewport window from the table view."""
        new_first_r = max(0, int(first_row))
        new_last_r = max(new_first_r, int(last_row))
        new_col_range = (max(0, int(first_col)), max(0, int(last_col)))
        new_frozen = max(0, int(frozen_cols))

        cols_changed = (
            new_col_range != self._visible_col_range or new_frozen != self._frozen_col_count
        )
        self._viewport_first_row = new_first_r
        self._viewport_last_row = new_last_r
        self._visible_col_range = new_col_range
        self._frozen_col_count = new_frozen

        if not cols_changed or self._row_count <= 0 or self._col_count <= 0:
            return

        desired = self._desired_col_ids()
        desired_list = self._col_ids if desired is None else desired
        for p_idx in self._viewport_page_indices():
            page = self._page_cache.get(p_idx)
            if page is None:
                continue
            missing = tuple(cid for cid in desired_list if cid not in page)
            if missing:
                self._fetcher.request_page(
                    p_idx,
                    self._generation,
                    self._max_page,
                    cached_pages=(),
                    col_ids=missing,
                )

    def set_visible_columns(
        self, first_col: int, last_col: int, frozen_cols: int = 0
    ) -> None:
        """Report the visible horizontal column range (+ frozen count) for column projection."""
        self.set_viewport_window(
            self._viewport_first_row,
            self._viewport_last_row,
            first_col,
            last_col,
            frozen_cols=frozen_cols,
        )

    def is_cell_truncated(self, row: int, col: int) -> bool:
        """O(1) Main-Thread check whether cached display cell ``(row, col)`` was truncated."""
        if not (0 <= row < self._row_count and 0 <= col < self._col_count):
            return False
        page_idx = row // self._page_size
        trunc = self._page_truncated.get(page_idx)
        if not trunc:
            return False
        return (row, self._col_ids[col]) in trunc

    def has_formula_at(self, row: int, col: int) -> bool:
        """O(1) Main-Thread check whether ``(row, col)`` holds an active cell formula."""
        if not (0 <= row < self._row_count and 0 <= col < self._col_count):
            return False
        col_id = self._col_ids[col]
        if (row, col_id) in self._known_formulas:
            return True
        page_idx = row // self._page_size
        pf = self._page_formulas.get(page_idx)
        return bool(pf is not None and (row, col_id) in pf)

    def has_truncated_in_ranges(
        self, ranges: Sequence[tuple[int, int, int, int]]
    ) -> bool:
        """O(1)-to-small-k check whether any cached truncated cell intersects ``ranges``."""
        if not self._page_truncated or not ranges:
            return False
        for trunc in self._page_truncated.values():
            for r, cid in trunc:
                c = self._col_id_to_idx.get(cid)
                if c is None:
                    continue
                for rt, rb, rl, rr in ranges:
                    if rt <= r <= rb and rl <= c <= rr:
                        return True
        return False

    def is_range_fully_cached(
        self, ranges: Sequence[tuple[int, int, int, int]]
    ) -> bool:
        """O(pages*cols) check whether every cell in ``ranges`` is loaded in `_page_cache`."""
        if not ranges:
            return True
        checked_pages: dict[int, set[str]] = {}
        for rt, rb, rl, rr in ranges:
            p_start = max(0, rt) // self._page_size
            p_end = max(0, rb) // self._page_size
            if p_end - p_start > 16:
                return False
            c_lo = max(0, rl)
            c_hi = min(self._col_count - 1, rr)
            for p_idx in range(p_start, p_end + 1):
                page = self._page_cache.get(p_idx)
                if page is None:
                    return False
                seen_cols = checked_pages.setdefault(p_idx, set())
                for c in range(c_lo, c_hi + 1):
                    cid = self._col_ids[c]
                    if cid not in seen_cols:
                        if cid not in page:
                            return False
                        seen_cols.add(cid)
        return True

    def _evict_page(self, page_idx: int) -> None:
        self._page_cache.pop(page_idx, None)
        self._page_formulas.pop(page_idx, None)
        self._page_truncated.pop(page_idx, None)
        self._page_row_numbers.pop(page_idx, None)
        col_bytes = self._page_col_bytes.pop(page_idx, None)
        row_num_bytes = self._page_row_num_bytes.pop(page_idx, 0)
        removed = (sum(col_bytes.values()) if col_bytes else 0) + row_num_bytes
        if removed:
            self._cached_bytes = max(0, self._cached_bytes - removed)

    def _evict_if_needed(self, keep_page: int | None = None) -> None:
        while len(self._page_cache) > self._max_cached_pages:
            evict_idx = next(iter(self._page_cache))
            if evict_idx == keep_page and len(self._page_cache) > 1:
                it = iter(self._page_cache)
                next(it)
                evict_idx = next(it)
            self._evict_page(evict_idx)

        while self._cached_bytes > self._max_cached_bytes and len(self._page_cache) > 1:
            evict_idx = next(iter(self._page_cache))
            if evict_idx == keep_page:
                it = iter(self._page_cache)
                next(it)
                evict_idx = next(it)
            self._evict_page(evict_idx)

        # If a single cached page still exceeds the byte cap (e.g. wide horizontal scrolling
        # across 200 columns), trim off-window columns from that page first.
        # When `desired is None`, all columns are visible/desired: never evict them or we
        # trigger an infinite evict -> repaint -> re-fetch loop.
        if self._cached_bytes > self._max_cached_bytes and self._page_cache:
            desired = self._desired_col_ids()
            if desired is not None:
                keep_cols = set(desired)
                for p_idx in list(self._page_cache.keys()):
                    if self._cached_bytes <= self._max_cached_bytes:
                        break
                    page = self._page_cache.get(p_idx)
                    col_bytes = self._page_col_bytes.get(p_idx)
                    if not page or not col_bytes:
                        continue
                    for cid in list(page.keys()):
                        if self._cached_bytes <= self._max_cached_bytes or len(page) <= 1:
                            break
                        if cid in keep_cols:
                            continue
                        page.pop(cid, None)
                        removed_b = col_bytes.pop(cid, 0)
                        self._cached_bytes = max(0, self._cached_bytes - removed_b)
                        pf = self._page_formulas.get(p_idx)
                        if pf:
                            for fk in [k for k in pf if k[1] == cid]:
                                pf.pop(fk, None)

    @staticmethod
    def _build_header_labels(snapshot: TableSnapshot) -> tuple[str, ...]:
        filtered_ids = {f.col_id for f in snapshot.active_filters}
        regex_filtered_ids = {
            f.col_id for f in snapshot.active_filters if f.op in ("regex", "not_regex")
        }
        sort_dirs = {s.col_id: s.descending for s in snapshot.active_sorts}
        labels: list[str] = []
        for idx, col in enumerate(snapshot.columns):
            base = f"{excel_col_name(idx)}: {col.name}"
            suffix_parts: list[str] = []
            if col.col_id in sort_dirs:
                suffix_parts.append("▼" if sort_dirs[col.col_id] else "▲")
            if col.col_id in regex_filtered_ids:
                suffix_parts.append("⏷ [.*]")
            elif col.col_id in filtered_ids:
                suffix_parts.append("⏷")
            if suffix_parts:
                base = f"{base} {' '.join(suffix_parts)}"
            labels.append(base)
        return tuple(labels)

    @staticmethod
    def _build_header_tooltips(snapshot: TableSnapshot) -> tuple[str, ...]:
        filters_by_col: dict[str, list[str]] = {}
        for f in snapshot.active_filters:
            if f.op == "regex":
                cs = t("table.header_filter_case") if f.case_sensitive else ""
                desc = t("table.header_filter_regex", pattern=f.value, cs=cs)
            elif f.op == "not_regex":
                cs = t("table.header_filter_case") if f.case_sensitive else ""
                desc = t("table.header_filter_not_regex", pattern=f.value, cs=cs)
            elif f.op == "is_empty":
                desc = t("table.header_filter_empty")
            elif f.op == "not_empty":
                desc = t("table.header_filter_not_empty")
            elif f.op == "non_unique":
                cs = t("table.header_filter_case") if f.case_sensitive else ""
                desc = t("table.header_filter_non_unique", cs=cs)
            elif f.op == "is_unique":
                cs = t("table.header_filter_case") if f.case_sensitive else ""
                desc = t("table.header_filter_is_unique", cs=cs)
            elif f.op == "between":
                desc = t("table.header_filter_between", v1=f.value, v2=f.value2)
            else:
                desc = f"{f.op}: {f.value}"
            filters_by_col.setdefault(f.col_id, []).append(desc)

        tooltips: list[str] = []
        for col in snapshot.columns:
            parts = filters_by_col.get(col.col_id)
            if parts:
                tooltips.append(
                    safe_tooltip(
                        t("table.header_filter_active", items="\n".join(f"• {p}" for p in parts))
                    )
                )
            else:
                tooltips.append("")
        return tuple(tooltips)

    def is_column_filtered(self, col_idx: int) -> bool:
        if 0 <= col_idx < self._col_count:
            return self._col_ids[col_idx] in self._filtered_col_ids
        return False

    def is_column_regex_filtered(self, col_idx: int) -> bool:
        if 0 <= col_idx < self._col_count:
            return self._col_ids[col_idx] in self._regex_filtered_col_ids
        return False

    def column_name(self, col_idx: int) -> str:
        """Return the raw column header name for `col_idx` in O(1)."""
        if self._snapshot is not None and 0 <= col_idx < self._col_count:
            return self._snapshot.columns[col_idx].name
        return ""

    def column_sort_descending(self, col_idx: int) -> bool | None:
        """Return `False` (asc), `True` (desc), or `None` (unsorted) for `col_idx` in O(1)."""
        if 0 <= col_idx < self._col_count:
            return self._sort_directions.get(self._col_ids[col_idx])
        return None

    def header_tooltip(self, col_idx: int) -> str:
        """Return active filter tooltip for `col_idx` (or `""`) in O(1)."""
        if 0 <= col_idx < self._col_count:
            return self._header_tooltips[col_idx]
        return ""

    def rename_column(self, col_idx: int, new_name: str) -> bool:
        """Atomically rename a single column header via `CsvEngine.rename_column`."""
        if self._read_only or self._snapshot is None or not (0 <= col_idx < self._col_count):
            return False
        col = self._snapshot.columns[col_idx]
        if col.name == new_name:
            return False
        new_snap = self._engine.rename_column(col.col_id, new_name)
        self.apply_snapshot(new_snap)
        return True

    def rename_columns(self, renames_by_idx: Mapping[int, str]) -> bool:
        """Atomically rename multiple column headers in one undo step via `rename_columns`."""
        if self._read_only or self._snapshot is None or not renames_by_idx:
            return False
        by_id: dict[str, str] = {}
        for col_idx, new_name in renames_by_idx.items():
            if 0 <= col_idx < self._col_count:
                col = self._snapshot.columns[col_idx]
                if col.name != new_name:
                    by_id[col.col_id] = new_name
        if not by_id:
            return False
        new_snap = self._engine.rename_columns(by_id)
        self.apply_snapshot(new_snap)
        return True

    @staticmethod
    def _formula_cache_key(snapshot: TableSnapshot) -> tuple[int, object, object]:
        return (
            snapshot.overlay_version,
            snapshot.base_row_ids_path,
            snapshot.view_row_ids_path,
        )

    def _remember_known_formulas(self, snapshot: TableSnapshot | None) -> None:
        if snapshot is None:
            return
        key = self._formula_cache_key(snapshot)
        self._formulas_by_snapshot_key[key] = dict(self._known_formulas)
        self._formulas_by_snapshot_key.move_to_end(key)
        while len(self._formulas_by_snapshot_key) > 32:
            self._formulas_by_snapshot_key.popitem(last=False)

    def set_snapshot(self, snapshot: TableSnapshot | None) -> None:
        """Reset the model to display `snapshot` and clear the LRU page cache."""
        self.beginResetModel()
        new_filtered_unsorted = (
            bool(snapshot.active_filters) and not bool(snapshot.active_sorts)
            if snapshot is not None
            else False
        )
        self._generation += 1
        self._fetcher.set_generation(
            self._generation, include_row_numbers=new_filtered_unsorted
        )
        self._page_cache.clear()
        self._page_col_bytes.clear()
        self._page_row_numbers.clear()
        self._page_row_num_bytes.clear()
        self._cached_bytes = 0
        self._page_formulas.clear()
        self._page_truncated.clear()
        if snapshot is None or snapshot.overlay_version == 0:
            self._formulas_by_snapshot_key.clear()
            self._known_formulas.clear()
        else:
            cached_f = self._formulas_by_snapshot_key.get(self._formula_cache_key(snapshot))
            self._known_formulas = dict(cached_f) if cached_f is not None else {}
        self._snapshot = snapshot
        self._filtered_unsorted = new_filtered_unsorted

        if snapshot is None:
            self._row_count = 0
            self._total_rows = 0
            self._col_count = 0
            self._max_page = -1
            self._col_ids = ()
            self._col_id_to_idx = {}
            self._col_is_numeric = ()
            self._col_is_date = ()
            self._header_labels = ()
            self._header_tooltips = ()
            self._filtered_col_ids = frozenset()
            self._regex_filtered_col_ids = frozenset()
            self._sort_directions = {}
            self._viewport_first_row = 0
            self._viewport_last_row = 0
        else:
            self._row_count = snapshot.visible_rows
            self._total_rows = snapshot.total_rows
            self._col_count = len(snapshot.columns)
            self._max_page = (
                (self._row_count - 1) // self._page_size if self._row_count > 0 else -1
            )
            self._col_ids = tuple(col.col_id for col in snapshot.columns)
            self._col_id_to_idx = {cid: idx for idx, cid in enumerate(self._col_ids)}
            self._col_is_numeric = tuple(bool(col.dtype.is_numeric()) for col in snapshot.columns)
            self._col_is_date = tuple(bool(col.is_date) for col in snapshot.columns)
            self._filtered_col_ids = frozenset(f.col_id for f in snapshot.active_filters)
            self._regex_filtered_col_ids = frozenset(
                f.col_id for f in snapshot.active_filters if f.op in ("regex", "not_regex")
            )
            self._sort_directions = {s.col_id: s.descending for s in snapshot.active_sorts}
            self._header_labels = self._build_header_labels(snapshot)
            self._header_tooltips = self._build_header_tooltips(snapshot)
            self._viewport_first_row = 0
            self._viewport_last_row = 0

        self.endResetModel()
        self.snapshot_changed.emit(snapshot)

        # Kick off an immediate fetch of page 0 so the initial viewport populates right away
        if self._row_count > 0 and self._col_count > 0:
            self._fetcher.request_page(
                0,
                self._generation,
                self._max_page,
                self._page_cache.keys(),
                col_ids=self._desired_col_ids(),
            )

    def apply_snapshot(self, snapshot: TableSnapshot | None) -> None:
        """Update the model to `snapshot`, preserving selection when structure is unchanged."""
        if snapshot is None or self._snapshot is None:
            self.set_snapshot(snapshot)
            return

        new_col_ids = tuple(col.col_id for col in snapshot.columns)
        if (
            snapshot.visible_rows != self._row_count
            or len(snapshot.columns) != self._col_count
            or new_col_ids != self._col_ids
        ):
            self.set_snapshot(snapshot)
            return

        new_filtered = frozenset(f.col_id for f in snapshot.active_filters)
        new_regex_filtered = frozenset(
            f.col_id for f in snapshot.active_filters if f.op in ("regex", "not_regex")
        )
        new_sorts = {s.col_id: s.descending for s in snapshot.active_sorts}
        new_filtered_unsorted = bool(snapshot.active_filters) and not bool(snapshot.active_sorts)
        new_headers = self._build_header_labels(snapshot)
        new_tooltips = self._build_header_tooltips(snapshot)
        headers_changed = (
            new_headers != self._header_labels
            or new_tooltips != self._header_tooltips
            or new_filtered != self._filtered_col_ids
            or new_regex_filtered != self._regex_filtered_col_ids
            or new_sorts != self._sort_directions
        )
        vheader_changed = (
            new_filtered_unsorted != self._filtered_unsorted
            or snapshot.total_rows != self._total_rows
        )
        self._snapshot = snapshot
        self._total_rows = snapshot.total_rows
        self._filtered_unsorted = new_filtered_unsorted
        self._col_is_numeric = tuple(bool(col.dtype.is_numeric()) for col in snapshot.columns)
        self._col_is_date = tuple(bool(col.is_date) for col in snapshot.columns)
        self._filtered_col_ids = new_filtered
        self._regex_filtered_col_ids = new_regex_filtered
        self._sort_directions = new_sorts
        self._header_labels = new_headers
        self._header_tooltips = new_tooltips

        if headers_changed and self._col_count > 0:
            self.headerDataChanged.emit(
                Qt.Orientation.Horizontal,
                0,
                self._col_count - 1,
            )
        if vheader_changed and self.rowCount() > 0:
            self.headerDataChanged.emit(
                Qt.Orientation.Vertical,
                0,
                self.rowCount() - 1,
            )

        self.invalidate_cache()
        cached_f = self._formulas_by_snapshot_key.get(self._formula_cache_key(snapshot))
        if cached_f is not None:
            self._known_formulas = dict(cached_f)
        self.snapshot_changed.emit(snapshot)

    def apply_snapshot_with_fill_patch(
        self,
        snapshot: TableSnapshot,
        row_slice: slice,
        col_ids: Sequence[str],
        value: str,
    ) -> None:
        """Apply a same-structure rectangular fill snapshot, patching cached pages in-place."""
        old_snap = self._snapshot
        if (
            old_snap is None
            or value.startswith("=")
            or self._known_formulas
            or snapshot.active_filters
            or snapshot.active_sorts
            or old_snap.active_filters
            or old_snap.active_sorts
            or snapshot.visible_rows != self._row_count
            or len(snapshot.columns) != self._col_count
            or tuple(c.col_id for c in snapshot.columns) != self._col_ids
            or tuple(c.dtype for c in snapshot.columns) != tuple(c.dtype for c in old_snap.columns)
            or not self._page_cache
        ):
            self.apply_snapshot(snapshot)
            return

        # Only patch in-place for string columns or empty clears on numeric columns
        col_dtype_by_id = {c.col_id: c.dtype for c in snapshot.columns}
        fill_by_col: dict[str, Any] = {}
        for cid in col_ids:
            dt = col_dtype_by_id.get(cid)
            if dt is None:
                self.apply_snapshot(snapshot)
                return
            if dt.is_numeric() or str(dt) == "Boolean":
                if value != "":
                    self.apply_snapshot(snapshot)
                    return
                fill_by_col[cid] = None
            else:
                fill_by_col[cid] = value

        self._snapshot = snapshot
        self._generation += 1
        self._fetcher.set_generation(
            self._generation, include_row_numbers=self._filtered_unsorted
        )
        start_r = max(0, row_slice.start or 0)
        stop_r = min(self._row_count, row_slice.stop or 0)
        first_page = start_r // self._page_size
        last_page = (stop_r - 1) // self._page_size if stop_r > start_r else first_page - 1
        for page_idx in range(first_page, last_page + 1):
            page = self._page_cache.get(page_idx)
            if page is None:
                continue
            p_start = page_idx * self._page_size
            lo = max(start_r, p_start) - p_start
            hi = min(stop_r, p_start + self._page_size) - p_start
            col_bytes = self._page_col_bytes.setdefault(page_idx, {})
            for cid, fill_val in fill_by_col.items():
                col_vals = page.get(cid)
                if col_vals is not None:
                    hi_clamped = min(hi, len(col_vals))
                    for off in range(lo, hi_clamped):
                        col_vals[off] = fill_val
                    old_b = col_bytes.get(cid, 0)
                    new_b = _estimate_col_values_bytes(col_vals)
                    col_bytes[cid] = new_b
                    self._cached_bytes = max(0, self._cached_bytes - old_b + new_b)

        self._evict_if_needed()

        if stop_r > start_r and self._col_count > 0:
            filled_indices = [
                self._col_id_to_idx[cid] for cid in fill_by_col if cid in self._col_id_to_idx
            ]
            left_c = min(filled_indices) if filled_indices else 0
            right_c = max(filled_indices) if filled_indices else self._col_count - 1
            self.dataChanged.emit(
                self.index(start_r, left_c),
                self.index(stop_r - 1, right_c),
                [Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole],
            )
        self.snapshot_changed.emit(snapshot)

    def invalidate_cache(self) -> None:
        """Clear cached pages without resetting the entire model structure."""
        self._generation += 1
        self._fetcher.set_generation(
            self._generation, include_row_numbers=self._filtered_unsorted
        )
        self._page_cache.clear()
        self._page_col_bytes.clear()
        self._page_row_numbers.clear()
        self._page_row_num_bytes.clear()
        self._cached_bytes = 0
        self._page_formulas.clear()
        self._page_truncated.clear()
        self._known_formulas.clear()
        if self._row_count > 0 and self._col_count > 0:
            self.dataChanged.emit(
                self.index(0, 0),
                self.index(self._row_count - 1, self._col_count - 1),
                [
                    Qt.ItemDataRole.DisplayRole,
                    Qt.ItemDataRole.EditRole,
                    Qt.ItemDataRole.TextAlignmentRole,
                ],
            )
            desired_cols = self._desired_col_ids()
            vp_pages = self._viewport_page_indices() or [0]
            for p_idx in vp_pages:
                self._fetcher.request_page(
                    p_idx,
                    self._generation,
                    self._max_page,
                    self._page_cache.keys(),
                    col_ids=desired_cols,
                )

    def rowCount(
        self,
        parent: QModelIndex | QPersistentModelIndex = QModelIndex(),  # noqa: B008
    ) -> int:
        if parent.isValid() or self._snapshot is None:
            return 0
        return self._row_count + (PHANTOM_EXTRA_ROWS if self._phantom_enabled else 0)

    def columnCount(
        self,
        parent: QModelIndex | QPersistentModelIndex = QModelIndex(),  # noqa: B008
    ) -> int:
        if parent.isValid() or self._snapshot is None:
            return 0
        return self._col_count + (PHANTOM_EXTRA_COLS if self._phantom_enabled else 0)

    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if role == _ROLE_DISPLAY:
            if orientation == _ORIENT_HORIZONTAL:
                if 0 <= section < self._col_count:
                    return self._header_labels[section]
                if self.is_phantom_col(section):
                    return excel_col_name(section)
                return None
            if 0 <= section < self._row_count:
                if self._filtered_unsorted:
                    page_idx = section // self._page_size
                    nums = self._page_row_numbers.get(page_idx)
                    if nums is not None:
                        local = section - page_idx * self._page_size
                        if local < len(nums):
                            return str(nums[local])
                    return "…"
                return str(section + 1)
            if self.is_phantom_row(section):
                if self._filtered_unsorted:
                    return str(self._total_rows + 1 + (section - self._row_count))
                return str(section + 1)
            return None
        if role == _ROLE_FOREGROUND:
            if orientation == _ORIENT_VERTICAL:
                if 0 <= section < self._row_count:
                    if self._filtered_unsorted:
                        return self._filtered_row_header_brush
                    return None
                if self.is_phantom_row(section):
                    return self._phantom_header_brush
                return None
            if orientation == _ORIENT_HORIZONTAL and self.is_phantom_col(section):
                return self._phantom_header_brush
            return None
        if role == _ROLE_FONT and orientation == _ORIENT_HORIZONTAL:
            if 0 <= section < self._col_count and self._col_ids[section] in self._filtered_col_ids:
                return self._filtered_header_font
            return None
        if role == _ROLE_TOOLTIP and orientation == _ORIENT_HORIZONTAL:
            if 0 <= section < self._col_count:
                tip = self._header_tooltips[section]
                return tip or None
            return None
        return None

    def flags(
        self,
        index: QModelIndex | QPersistentModelIndex,
    ) -> Qt.ItemFlag:
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        base_flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if self._read_only:
            return base_flags
        row = index.row()
        col = index.column()
        if 0 <= row < self._row_count and 0 <= col < self._col_count:
            page_idx = row // self._page_size
            col_id = self._col_ids[col]
            page = self._page_cache.get(page_idx)
            if page is None:
                # Guard EditRole on cache miss: schedule fetch and prevent editing with stale ""
                self._fetcher.request_page(
                    page_idx,
                    self._generation,
                    self._max_page,
                    self._page_cache.keys(),
                    col_ids=self._desired_col_ids(include_col_id=col_id),
                )
                return base_flags
            if col_id not in page:
                desired = self._desired_col_ids(include_col_id=col_id)
                desired_all = self._col_ids if desired is None else desired
                missing = tuple(c for c in desired_all if c not in page)
                if missing:
                    self._fetcher.request_page(
                        page_idx,
                        self._generation,
                        self._max_page,
                        cached_pages=(),
                        col_ids=missing,
                    )
                return base_flags
        return base_flags | Qt.ItemFlag.ItemIsEditable

    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if (
            role
            not in (
                Qt.ItemDataRole.DisplayRole,
                Qt.ItemDataRole.EditRole,
                Qt.ItemDataRole.TextAlignmentRole,
            )
            or not index.isValid()
        ):
            return None

        row = index.row()
        col = index.column()
        if row < 0 or col < 0:
            return None

        # O(1) < 1 µs phantom fast path: zero PageCache lookup, zero background worker calls
        if row >= self._row_count or col >= self._col_count:
            if (
                self._snapshot is not None
                and self._phantom_enabled
                and row < self._row_count + PHANTOM_EXTRA_ROWS
                and col < self._col_count + PHANTOM_EXTRA_COLS
            ):
                if role == Qt.ItemDataRole.TextAlignmentRole:
                    return _ALIGN_LEFT
                return ""
            return None

        col_id = self._col_ids[col]

        if role == Qt.ItemDataRole.TextAlignmentRole:
            page_idx = row // self._page_size
            page = self._page_cache.get(page_idx)
            if page is not None:
                col_vals = page.get(col_id)
                if col_vals is not None:
                    local_row = row - page_idx * self._page_size
                    if local_row < len(col_vals):
                        val = col_vals[local_row]
                        if val is not None:
                            if isinstance(val, bool):
                                return _ALIGN_LEFT
                            if isinstance(val, (int, float)):
                                return _ALIGN_RIGHT
                            if isinstance(val, str):
                                if not val:
                                    return (
                                        _ALIGN_RIGHT
                                        if (self._col_is_numeric[col] or self._col_is_date[col])
                                        else _ALIGN_LEFT
                                    )
                                if self._col_is_date[col] and _is_recognized_date_text(val):
                                    return _ALIGN_RIGHT
                                return _ALIGN_LEFT
                            return _ALIGN_LEFT
            return (
                _ALIGN_RIGHT
                if (self._col_is_numeric[col] or self._col_is_date[col])
                else _ALIGN_LEFT
            )

        page_idx = row // self._page_size
        if role == Qt.ItemDataRole.EditRole:
            known_formula = self._known_formulas.get((row, col_id))
            if known_formula is not None:
                return known_formula
            page_formulas = self._page_formulas.get(page_idx)
            if page_formulas is not None:
                cached_formula = page_formulas.get((row, col_id))
                if cached_formula is not None:
                    return cached_formula

        page = self._page_cache.get(page_idx)
        if page is not None:
            self._page_cache.move_to_end(page_idx)
            col_vals = page.get(col_id)
            if col_vals is None:
                desired = self._desired_col_ids(include_col_id=col_id)
                desired_all = self._col_ids if desired is None else desired
                missing = tuple(c for c in desired_all if c not in page)
                if missing:
                    self._fetcher.request_page(
                        page_idx,
                        self._generation,
                        self._max_page,
                        cached_pages=(),
                        col_ids=missing,
                    )
                return ""
            local_row = row - page_idx * self._page_size
            if local_row >= len(col_vals):
                return ""
            val = col_vals[local_row]
            if val is None:
                return ""
            if isinstance(val, str):
                return val
            if isinstance(val, bool):
                return str(val)
            if isinstance(val, (int, float)):
                if role == Qt.ItemDataRole.EditRole:
                    return format_number_edit(val, self._number_display_format)
                return format_number_display(val, self._number_display_format)
            return str(val)

        # Cache miss (DisplayRole OR EditRole): NEVER block UI thread with synchronous engine
        # lock/disk I/O; schedule debounced background fetch and return "" immediately.
        self._fetcher.request_page(
            page_idx,
            self._generation,
            self._max_page,
            self._page_cache.keys(),
            col_ids=self._desired_col_ids(include_col_id=col_id),
        )
        return ""

    def _update_cached_cell_bytes(
        self, page_idx: int, col_id: str, old_val: Any, new_val: Any
    ) -> None:
        delta = _estimate_single_value_bytes(new_val) - _estimate_single_value_bytes(old_val)
        if not delta:
            return
        col_bytes = self._page_col_bytes.get(page_idx)
        if col_bytes is not None and col_id in col_bytes:
            old_b = col_bytes[col_id]
            new_b = max(0, old_b + delta)
            col_bytes[col_id] = new_b
            self._cached_bytes = max(0, self._cached_bytes - old_b + new_b)

    def _requeue_in_flight_pages(
        self, prior_in_flight: list[tuple[int, tuple[str, ...] | None]]
    ) -> None:
        for p_idx_if, cols_if in prior_in_flight:
            if 0 <= p_idx_if <= self._max_page:
                existing_p = self._page_cache.get(p_idx_if)
                if existing_p is None:
                    self._fetcher.request_page(
                        p_idx_if,
                        self._generation,
                        self._max_page,
                        self._page_cache.keys(),
                        col_ids=cols_if,
                    )
                elif cols_if is not None:
                    still_missing = tuple(c for c in cols_if if c not in existing_p)
                    if still_missing:
                        self._fetcher.request_page(
                            p_idx_if,
                            self._generation,
                            self._max_page,
                            cached_pages=(),
                            col_ids=still_missing,
                        )

    def _apply_materialized_edit(
        self,
        new_snap: TableSnapshot,
        edit_row: int,
        edit_col: int,
        raw_value: Any,
    ) -> None:
        """Incrementally grow model dimensions after phantom materialization (preserves cursor)."""
        old_unfiltered_total = self._total_rows
        prior_in_flight = self._fetcher.in_flight_pages()
        self._filtered_unsorted = bool(new_snap.active_filters) and not bool(
            new_snap.active_sorts
        )
        self._total_rows = new_snap.total_rows
        self._generation += 1
        self._fetcher.set_generation(
            self._generation, include_row_numbers=self._filtered_unsorted
        )

        old_data_rows = self._row_count
        old_data_cols = self._col_count
        old_total_rows = self.rowCount()
        old_total_cols = self.columnCount()

        new_data_rows = new_snap.visible_rows
        new_data_cols = len(new_snap.columns)
        extra_phantom_rows = PHANTOM_EXTRA_ROWS if self._phantom_enabled else 0
        extra_phantom_cols = PHANTOM_EXTRA_COLS if self._phantom_enabled else 0
        new_total_rows = new_data_rows + extra_phantom_rows
        new_total_cols = new_data_cols + extra_phantom_cols

        new_col_ids = tuple(c.col_id for c in new_snap.columns)
        new_col_is_numeric = tuple(bool(c.dtype.is_numeric()) for c in new_snap.columns)
        new_col_is_date = tuple(bool(c.is_date) for c in new_snap.columns)
        added_col_ids = new_col_ids[old_data_cols:]

        if new_total_cols > old_total_cols:
            self.beginInsertColumns(QModelIndex(), old_total_cols, new_total_cols - 1)
            self._col_count = new_data_cols
            self._col_ids = new_col_ids
            self._col_id_to_idx = {cid: idx for idx, cid in enumerate(new_col_ids)}
            self._col_is_numeric = new_col_is_numeric
            self._col_is_date = new_col_is_date
            self._header_labels = self._build_header_labels(new_snap)
            self._header_tooltips = self._build_header_tooltips(new_snap)
            self._snapshot = new_snap
            self.endInsertColumns()
        else:
            self._col_count = new_data_cols
            self._col_ids = new_col_ids
            self._col_id_to_idx = {cid: idx for idx, cid in enumerate(new_col_ids)}
            self._col_is_numeric = new_col_is_numeric
            self._col_is_date = new_col_is_date
            self._header_labels = self._build_header_labels(new_snap)
            self._header_tooltips = self._build_header_tooltips(new_snap)
            self._snapshot = new_snap

        if new_total_rows > old_total_rows:
            self.beginInsertRows(QModelIndex(), old_total_rows, new_total_rows - 1)
            self._row_count = new_data_rows
            self._max_page = (
                (self._row_count - 1) // self._page_size if self._row_count > 0 else -1
            )
            self._snapshot = new_snap
            self.endInsertRows()
        else:
            self._row_count = new_data_rows
            self._max_page = (
                (self._row_count - 1) // self._page_size if self._row_count > 0 else -1
            )

        self._filtered_col_ids = frozenset(f.col_id for f in new_snap.active_filters)
        self._regex_filtered_col_ids = frozenset(
            f.col_id for f in new_snap.active_filters if f.op in ("regex", "not_regex")
        )
        self._sort_directions = {s.col_id: s.descending for s in new_snap.active_sorts}

        # Resolve display value (for formulas or numeric columns, read evaluated/coerced value)
        target_col_id = new_col_ids[edit_col]
        if (isinstance(raw_value, str) and raw_value.startswith("=")) or self._col_is_numeric[
            edit_col
        ]:
            fetched = self._engine.fetch_page(edit_row, 1, [target_col_id]).get(target_col_id)
            display_val = fetched[0] if fetched else raw_value
        else:
            display_val = raw_value

        # Patch existing cached pages in-place so zero flicker occurs
        added_col_id_set = set(added_col_ids)
        if added_col_ids:
            for p_idx, page in self._page_cache.items():
                p_len = min(self._page_size, max(0, old_data_rows - p_idx * self._page_size))
                col_bytes = self._page_col_bytes.setdefault(p_idx, {})
                for new_cid in added_col_ids:
                    new_list = [None] * p_len
                    page[new_cid] = new_list
                    old_b = col_bytes.get(new_cid, 0)
                    new_b = _estimate_col_values_bytes(new_list)
                    col_bytes[new_cid] = new_b
                    self._cached_bytes = max(0, self._cached_bytes - old_b + new_b)

        if new_data_rows > old_data_rows:
            if (
                old_data_rows == 0
                and new_data_rows <= self._page_size
                and 0 not in self._page_cache
            ):
                appended_nums = (
                    list(range(old_unfiltered_total + 1, old_unfiltered_total + 1 + new_data_rows))
                    if self._filtered_unsorted
                    else None
                )
                self._store_page(
                    0,
                    {cid: [None] * new_data_rows for cid in new_col_ids},
                    page_row_numbers=appended_nums,
                )
            else:
                last_old_page = (old_data_rows - 1) // self._page_size if old_data_rows > 0 else 0
                if last_old_page in self._page_cache:
                    tail_page = self._page_cache[last_old_page]
                    tail_col_bytes = self._page_col_bytes.setdefault(last_old_page, {})
                    target_len = min(
                        self._page_size, new_data_rows - last_old_page * self._page_size
                    )
                    for cid in new_col_ids:
                        col_list = tail_page.get(cid)
                        if col_list is None:
                            # Never synthesize [None]*target_len for unloaded pre-existing columns
                            # on wide horizontally-projected tables; only newly appended columns
                            # are genuinely empty across all existing rows.
                            if cid in added_col_id_set:
                                new_list = [None] * target_len
                                tail_page[cid] = new_list
                                old_b = tail_col_bytes.get(cid, 0)
                                new_b = _estimate_col_values_bytes(new_list)
                                tail_col_bytes[cid] = new_b
                                self._cached_bytes = max(0, self._cached_bytes - old_b + new_b)
                        elif len(col_list) < target_len:
                            extra = target_len - len(col_list)
                            col_list.extend([None] * extra)
                            old_b = tail_col_bytes.get(cid, 0)
                            new_b = _estimate_col_values_bytes(col_list)
                            tail_col_bytes[cid] = new_b
                            self._cached_bytes = max(0, self._cached_bytes - old_b + new_b)
                    if self._filtered_unsorted:
                        tail_nums = self._page_row_numbers.get(last_old_page)
                        if tail_nums is not None and len(tail_nums) < target_len:
                            extra_on_tail = target_len - len(tail_nums)
                            tail_nums.extend(
                                range(
                                    old_unfiltered_total + 1,
                                    old_unfiltered_total + 1 + extra_on_tail,
                                )
                            )
                            old_rb = self._page_row_num_bytes.get(last_old_page, 0)
                            new_rb = _estimate_col_values_bytes(tail_nums)
                            self._page_row_num_bytes[last_old_page] = new_rb
                            self._cached_bytes = max(0, self._cached_bytes - old_rb + new_rb)

        edit_page_idx = edit_row // self._page_size
        if isinstance(raw_value, str) and raw_value.startswith("="):
            self._known_formulas[(edit_row, target_col_id)] = raw_value
            if edit_page_idx in self._page_formulas:
                self._page_formulas[edit_page_idx][(edit_row, target_col_id)] = raw_value
        else:
            self._known_formulas.pop((edit_row, target_col_id), None)
            if edit_page_idx in self._page_formulas:
                self._page_formulas[edit_page_idx].pop((edit_row, target_col_id), None)
        self._remember_known_formulas(new_snap)

        self._patch_cached_cell(edit_page_idx, edit_row, target_col_id, display_val)

        dep_bounds = self._apply_recalc_updates_to_cache(
            new_snap, skip_coord=(edit_row, edit_col)
        )
        self._evict_if_needed(keep_page=edit_page_idx)
        self._requeue_in_flight_pages(prior_in_flight)

        if new_data_cols > old_data_cols and new_total_cols > 0:
            self.headerDataChanged.emit(
                Qt.Orientation.Horizontal,
                old_data_cols,
                new_total_cols - 1,
            )
        if new_data_rows > old_data_rows and new_total_rows > 0:
            self.headerDataChanged.emit(
                Qt.Orientation.Vertical,
                old_data_rows,
                new_total_rows - 1,
            )

        edit_idx = self.index(edit_row, edit_col)
        self.dataChanged.emit(
            edit_idx,
            edit_idx,
            [
                Qt.ItemDataRole.DisplayRole,
                Qt.ItemDataRole.EditRole,
                Qt.ItemDataRole.TextAlignmentRole,
            ],
        )
        if dep_bounds is not None:
            r_min, c_min, r_max, c_max = dep_bounds
            self.dataChanged.emit(
                self.index(r_min, c_min),
                self.index(r_max, c_max),
                [
                    Qt.ItemDataRole.DisplayRole,
                    Qt.ItemDataRole.TextAlignmentRole,
                ],
            )
        self.snapshot_changed.emit(new_snap)
        if isinstance(raw_value, str) and raw_value.startswith("="):
            self.formula_cell_entered.emit(edit_row, edit_col, raw_value)

    def _patch_cached_cell(
        self,
        page_idx: int,
        row: int,
        col_id: str,
        display_val: Any,
    ) -> None:
        """Patch one cached cell in `_page_cache` with `DISPLAY_TRUNCATION_CHARS` enforcement."""
        page = self._page_cache.get(page_idx)
        if page is None:
            return
        col_vals = page.get(col_id)
        local_row = row - page_idx * self._page_size
        if col_vals is None or not (0 <= local_row < len(col_vals)):
            return
        old_val = col_vals[local_row]
        if isinstance(display_val, str) and len(display_val) > DISPLAY_TRUNCATION_CHARS:
            cached_disp: Any = f"{display_val[:DISPLAY_TRUNCATION_CHARS]}…"
            self._page_truncated.setdefault(page_idx, set()).add((row, col_id))
        else:
            cached_disp = display_val
            pt = self._page_truncated.get(page_idx)
            if pt is not None:
                pt.discard((row, col_id))
        col_vals[local_row] = cached_disp
        self._update_cached_cell_bytes(page_idx, col_id, old_val, cached_disp)

    def _apply_recalc_updates_to_cache(
        self,
        snapshot: TableSnapshot,
        *,
        skip_coord: tuple[int, int] | None = None,
    ) -> tuple[int, int, int, int] | None:
        """Patch cached viewport pages with reactive formula recalc updates (O(1) when none)."""
        updates = self._engine.get_recalc_updates_for_snapshot(snapshot)
        if not updates:
            return None
        r_min = r_max = c_min = c_max = -1
        for u_col_id, u_row, u_val in updates:
            u_col = self._col_id_to_idx.get(u_col_id)
            if u_col is None or u_row < 0 or u_row >= self._row_count:
                continue
            p_idx = u_row // self._page_size
            self._patch_cached_cell(p_idx, u_row, u_col_id, u_val)
            if skip_coord is not None and (u_row, u_col) == skip_coord:
                continue
            if r_min < 0:
                r_min = r_max = u_row
                c_min = c_max = u_col
            else:
                if u_row < r_min:
                    r_min = u_row
                if u_row > r_max:
                    r_max = u_row
                if u_col < c_min:
                    c_min = u_col
                if u_col > c_max:
                    c_max = u_col
        return (r_min, c_min, r_max, c_max) if r_min >= 0 else None

    def setData(
        self,
        index: QModelIndex | QPersistentModelIndex,
        value: Any,
        role: int = Qt.ItemDataRole.EditRole,
    ) -> bool:
        if (
            self._read_only
            or role != Qt.ItemDataRole.EditRole
            or not index.isValid()
            or self._snapshot is None
        ):
            return False

        row = index.row()
        col = index.column()
        if row < 0 or col < 0 or row >= self.rowCount() or col >= self.columnCount():
            return False

        # Lazy materialization when typing a non-empty value into a phantom cell
        if row >= self._row_count or col >= self._col_count:
            if not self._phantom_enabled:
                return False
            if value is None or (isinstance(value, str) and value == ""):
                return False

            # Guard against UI stalls when appending rows to very large (>500k row) tables
            if (
                row >= self._row_count
                and self._row_count > PHANTOM_ASYNC_ROW_THRESHOLD
                and self._task_runner is not None
            ):
                self._task_runner(
                    t("tasks.append_rows_title"),
                    t("tasks.append_rows_init"),
                    lambda cancel, progress: self._engine.materialize_and_set_cells(
                        [(row, col, value)],
                        cancel=cancel,
                        progress=progress,
                    ),
                    lambda snap: self._apply_materialized_edit(snap, row, col, value),
                )
                return True

            new_snap = self._engine.materialize_and_set_cells([(row, col, value)])
            self._apply_materialized_edit(new_snap, row, col, value)
            return True

        col_id = self._col_ids[col]
        new_snap = self._engine.set_cells([(row, col_id, value)])
        self._snapshot = new_snap
        # Bump generation so stale pre-edit fetches are discarded, while re-queuing
        # any in-flight adjacent viewport page fetches so they are not silently dropped.
        prior_in_flight = self._fetcher.in_flight_pages()
        self._generation += 1
        self._fetcher.set_generation(
            self._generation, include_row_numbers=self._filtered_unsorted
        )
        self._requeue_in_flight_pages(prior_in_flight)

        if (isinstance(value, str) and value.startswith("=")) or self._col_is_numeric[col]:
            fetched = self._engine.fetch_page(row, 1, [col_id]).get(col_id)
            display_val = fetched[0] if fetched else value
        else:
            display_val = value

        # Patch the cached page & formula cache in-place so the edited cell updates immediately
        page_idx = row // self._page_size
        if isinstance(value, str) and value.startswith("="):
            self._known_formulas[(row, col_id)] = value
            if page_idx in self._page_formulas:
                self._page_formulas[page_idx][(row, col_id)] = value
        else:
            self._known_formulas.pop((row, col_id), None)
            if page_idx in self._page_formulas:
                self._page_formulas[page_idx].pop((row, col_id), None)
        self._remember_known_formulas(new_snap)

        self._patch_cached_cell(page_idx, row, col_id, display_val)

        dep_bounds = self._apply_recalc_updates_to_cache(
            new_snap, skip_coord=(row, col)
        )
        self._evict_if_needed(keep_page=page_idx)

        self.dataChanged.emit(
            index,
            index,
            [
                Qt.ItemDataRole.DisplayRole,
                Qt.ItemDataRole.EditRole,
                Qt.ItemDataRole.TextAlignmentRole,
            ],
        )
        if dep_bounds is not None:
            r_min, c_min, r_max, c_max = dep_bounds
            self.dataChanged.emit(
                self.index(r_min, c_min),
                self.index(r_max, c_max),
                [
                    Qt.ItemDataRole.DisplayRole,
                    Qt.ItemDataRole.TextAlignmentRole,
                ],
            )
        self.snapshot_changed.emit(new_snap)
        if isinstance(value, str) and value.startswith("="):
            self.formula_cell_entered.emit(row, col, value)
        return True

    def _store_page(
        self,
        page_idx: int,
        page_data: dict[str, list[Any]],
        page_formulas: dict[tuple[int, str], str] | None = None,
        page_row_numbers: list[int] | None = None,
        *,
        col_byte_estimates: Mapping[str, int] | None = None,
        row_numbers_bytes: int | None = None,
        truncated_cells: frozenset[tuple[int, str]] | None = None,
    ) -> None:
        existing = self._page_cache.get(page_idx)
        col_bytes = self._page_col_bytes.setdefault(page_idx, {})
        if existing is None:
            stored_page = dict(page_data)
            self._page_cache[page_idx] = stored_page
            for cid, vals in stored_page.items():
                b = (
                    col_byte_estimates[cid]
                    if (col_byte_estimates is not None and cid in col_byte_estimates)
                    else _estimate_col_values_bytes(vals)
                )
                col_bytes[cid] = b
                self._cached_bytes += b
        else:
            for cid, vals in page_data.items():
                old_b = col_bytes.get(cid, 0)
                new_b = (
                    col_byte_estimates[cid]
                    if (col_byte_estimates is not None and cid in col_byte_estimates)
                    else _estimate_col_values_bytes(vals)
                )
                existing[cid] = vals
                col_bytes[cid] = new_b
                self._cached_bytes = max(0, self._cached_bytes - old_b + new_b)
        self._page_cache.move_to_end(page_idx)

        if page_row_numbers is not None:
            old_rb = self._page_row_num_bytes.get(page_idx, 0)
            nums_copy = list(page_row_numbers)
            new_rb = (
                row_numbers_bytes
                if row_numbers_bytes is not None
                else _estimate_col_values_bytes(nums_copy)
            )
            self._page_row_numbers[page_idx] = nums_copy
            self._page_row_num_bytes[page_idx] = new_rb
            self._cached_bytes = max(0, self._cached_bytes - old_rb + new_rb)
        elif existing is None:
            old_rb = self._page_row_num_bytes.pop(page_idx, 0)
            self._page_row_numbers.pop(page_idx, None)
            if old_rb:
                self._cached_bytes = max(0, self._cached_bytes - old_rb)

        if page_formulas:
            existing_f = self._page_formulas.get(page_idx)
            if existing_f is None:
                self._page_formulas[page_idx] = dict(page_formulas)
            else:
                existing_f.update(page_formulas)
        elif existing is None:
            self._page_formulas.pop(page_idx, None)

        fetched_cols = set(page_data.keys())
        existing_trunc = self._page_truncated.get(page_idx)
        if existing_trunc is not None:
            existing_trunc = {item for item in existing_trunc if item[1] not in fetched_cols}
        if truncated_cells:
            if existing_trunc is None:
                self._page_truncated[page_idx] = set(truncated_cells)
            else:
                existing_trunc.update(truncated_cells)
                self._page_truncated[page_idx] = existing_trunc
        elif existing_trunc:
            self._page_truncated[page_idx] = existing_trunc
        else:
            self._page_truncated.pop(page_idx, None)

        self._evict_if_needed(keep_page=page_idx)

    def _on_page_failed(self, generation: int, page_idx: int, error: str) -> None:
        if generation != self._generation:
            return
        logger.warning("Failed to fetch viewport page %d: %s", page_idx, error)
        self.page_fetch_failed.emit(page_idx, error)

    def _on_page_loaded(self, generation: int, page_idx: int, payload: object) -> None:
        if generation != self._generation:
            return
        page_formulas: dict[tuple[int, str], str] | None = None
        page_row_numbers: list[int] | None = None
        col_byte_estimates: Mapping[str, int] | None = None
        row_numbers_bytes: int | None = None
        truncated_cells: frozenset[tuple[int, str]] | None = None
        if isinstance(payload, PreparedPagePayload):
            page_data = payload.page_data
            page_formulas = payload.page_formulas
            page_row_numbers = payload.page_row_numbers
            col_byte_estimates = payload.col_byte_estimates
            row_numbers_bytes = payload.row_numbers_bytes
            truncated_cells = payload.truncated_cells
        elif isinstance(payload, tuple) and len(payload) == 3 and isinstance(payload[0], dict):
            page_data = payload[0]
            if isinstance(payload[1], dict):
                page_formulas = payload[1]
            if isinstance(payload[2], list):
                page_row_numbers = payload[2]
        elif isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[0], dict):
            page_data = payload[0]
            if isinstance(payload[1], dict):
                page_formulas = payload[1]
        elif isinstance(payload, dict):
            page_data = payload
        else:
            return
        self._store_page(
            page_idx,
            page_data,
            page_formulas,
            page_row_numbers,
            col_byte_estimates=col_byte_estimates,
            row_numbers_bytes=row_numbers_bytes,
            truncated_cells=truncated_cells,
        )

        top_row = page_idx * self._page_size
        if top_row >= self._row_count or self._col_count <= 0:
            return
        bottom_row = min(self._row_count - 1, top_row + self._page_size - 1)
        if page_row_numbers is not None or self._filtered_unsorted:
            self.headerDataChanged.emit(Qt.Orientation.Vertical, top_row, bottom_row)
        loaded_col_indices = [
            self._col_id_to_idx[cid] for cid in page_data if cid in self._col_id_to_idx
        ]
        left_col = min(loaded_col_indices) if loaded_col_indices else 0
        right_col = max(loaded_col_indices) if loaded_col_indices else self._col_count - 1
        self.dataChanged.emit(
            self.index(top_row, left_col),
            self.index(bottom_row, right_col),
            [
                Qt.ItemDataRole.DisplayRole,
                Qt.ItemDataRole.EditRole,
                Qt.ItemDataRole.TextAlignmentRole,
            ],
        )
