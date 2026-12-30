"""Background Qt worker infrastructure, progress dialog, and debounced LIFO page fetcher.

NOTE:
No `pyarrow` imports and no blocking file I/O on the Qt main thread are permitted here.
"""

from __future__ import annotations

import functools
from collections import OrderedDict
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import (
    DISPLAY_TRUNCATION_CHARS,
    PAGE_SIZE,
    CancelToken,
    OperationCancelledError,
    ProgressCallback,
)
from csv_editor.i18n import t

TaskCallable = Callable[[CancelToken, ProgressCallback], Any]


class TaskSignals(QObject):
    """Qt signals emitted from a background `TaskWorker`."""

    progress = Signal(int, str)
    finished = Signal(object)
    cancelled = Signal()
    failed = Signal(str)


class TaskWorker(QRunnable):
    """Background `QRunnable` executing an engine task with cooperative cancellation."""

    def __init__(
        self,
        fn: TaskCallable,
        cancel_token: CancelToken | None = None,
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._fn = fn
        self.cancel_token = cancel_token if cancel_token is not None else CancelToken()
        self.signals = TaskSignals()

    def _emit_progress(self, percent: int, message: str) -> None:
        clamped = max(0, min(100, int(percent)))
        self.signals.progress.emit(clamped, message)

    def run(self) -> None:
        try:
            self.cancel_token.raise_if_cancelled()
            result = self._fn(self.cancel_token, self._emit_progress)
        except OperationCancelledError:
            self.signals.cancelled.emit()
        except Exception as exc:  # noqa: BLE001
            self.signals.failed.emit(str(exc))
        else:
            self.signals.finished.emit(result)


class ProgressDialog(QDialog):
    """Modal or non-modal progress dialog with an immediately active Cancel button."""

    def __init__(
        self,
        title: str,
        initial_message: str,
        cancel_token: CancelToken,
        parent: QWidget | None = None,
        modal: bool = True,
    ) -> None:
        super().__init__(parent)
        self._cancel_token = cancel_token
        self._finished = False

        self.setWindowTitle(title)
        self.setModal(modal)
        self.setMinimumWidth(420)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        self._status_label = QLabel(initial_message, self)
        self._status_label.setTextFormat(Qt.TextFormat.PlainText)
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        self._progress_bar = QProgressBar(self)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        layout.addWidget(self._progress_bar)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self._cancel_button = QPushButton(t("common.cancel"), self)
        self._cancel_button.clicked.connect(self.request_cancel)
        btn_row.addWidget(self._cancel_button)
        layout.addLayout(btn_row)

    @property
    def cancel_button(self) -> QPushButton:
        return self._cancel_button

    @property
    def progress_bar(self) -> QProgressBar:
        return self._progress_bar

    def update_progress(self, percent: int, message: str) -> None:
        """Update progress bar and status label (safe to connect to `TaskSignals.progress`)."""
        self._progress_bar.setValue(max(0, min(100, percent)))
        if message:
            self._status_label.setText(message)

    def request_cancel(self) -> None:
        """Immediately trigger cooperative cancellation."""
        if not self._cancel_token.is_cancelled:
            self._cancel_token.cancel()
        self._cancel_button.setEnabled(False)
        self._status_label.setText(t("workers.cancelling"))

    def mark_finished(self) -> None:
        """Allow the dialog to close cleanly once the background task has terminated."""
        self._finished = True
        self.accept()

    def reject(self) -> None:
        if self._finished:
            super().reject()
        else:
            self.request_cancel()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._finished:
            event.accept()
        else:
            self.request_cancel()
            event.ignore()


class _PageFetchSignals(QObject):
    """Internal signal bridge for a single background page fetch."""

    loaded = Signal(int, int, object)
    failed = Signal(int, int, str)
    done = Signal(int, int, object, object)


@dataclass(frozen=True, slots=True)
class PreparedPagePayload:
    """Background-fetched viewport page with pre-computed heap byte estimates.

    Supports legacy tuple unpacking (`data, formulas = payload` or
    `data, formulas, row_numbers = payload`) for full backward compatibility.
    """

    page_data: dict[str, list[Any]]
    page_formulas: dict[tuple[int, str], str] | None = None
    page_row_numbers: list[int] | None = None
    col_byte_estimates: dict[str, int] | None = None
    row_numbers_bytes: int | None = None
    truncated_cells: frozenset[tuple[int, str]] | None = None

    def _as_legacy_tuple(self) -> tuple[Any, ...]:
        if self.page_row_numbers is not None:
            return (self.page_data, self.page_formulas, self.page_row_numbers)
        return (self.page_data, self.page_formulas)

    def __iter__(self) -> Any:
        return iter(self._as_legacy_tuple())

    def __len__(self) -> int:
        return 3 if self.page_row_numbers is not None else 2

    def __getitem__(self, idx: int) -> Any:
        return self._as_legacy_tuple()[idx]


def estimate_col_values_bytes(vals: Sequence[Any]) -> int:
    """Fast approximate Python heap byte estimate for one cached page column list."""
    n = len(vals)
    total = 64 + n * 8
    for v in vals:
        if v is None:
            continue
        if isinstance(v, str):
            total += 56 + len(v)
        elif isinstance(v, (int, float)):
            total += 28
        else:
            total += 48
    return total


class _PageFetchRunnable(QRunnable):
    """Background runnable that fetches one viewport page (or column slice) from `CsvEngine`."""

    def __init__(
        self,
        engine: CsvEngine,
        generation: int,
        page_idx: int,
        page_size: int,
        signals: _PageFetchSignals,
        col_ids: tuple[str, ...] | None = None,
        is_stale: Callable[[], bool] | None = None,
        include_row_numbers: bool = False,
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._engine = engine
        self._generation = generation
        self._page_idx = page_idx
        self._page_size = page_size
        self._signals = signals
        self._col_ids = col_ids
        self._is_stale = is_stale
        self._include_row_numbers = bool(include_row_numbers)

    def run(self) -> None:
        if self._is_stale is not None and self._is_stale():
            self._signals.done.emit(
                self._generation, self._page_idx, self._col_ids, self._signals
            )
            return
        try:
            start_row = self._page_idx * self._page_size
            col_list = list(self._col_ids) if self._col_ids is not None else None
            truncated_set: set[tuple[int, str]] = set()
            if self._include_row_numbers:
                page_data, page_formulas, page_row_numbers = self._engine.fetch_page_bundle(
                    start_row,
                    self._page_size,
                    col_ids=col_list,
                    max_display_chars=DISPLAY_TRUNCATION_CHARS,
                    truncated_out=truncated_set,
                )
            else:
                page_data, page_formulas = self._engine.fetch_page_with_formulas(
                    start_row,
                    self._page_size,
                    col_ids=col_list,
                    max_display_chars=DISPLAY_TRUNCATION_CHARS,
                    truncated_out=truncated_set,
                )
                page_row_numbers = None
            col_byte_estimates = {
                cid: estimate_col_values_bytes(vals) for cid, vals in page_data.items()
            }
            row_numbers_bytes = (
                estimate_col_values_bytes(page_row_numbers)
                if page_row_numbers is not None
                else None
            )
            payload: object = PreparedPagePayload(
                page_data=page_data,
                page_formulas=page_formulas,
                page_row_numbers=page_row_numbers,
                col_byte_estimates=col_byte_estimates,
                row_numbers_bytes=row_numbers_bytes,
                truncated_cells=frozenset(truncated_set) if truncated_set else None,
            )
        except Exception as exc:  # noqa: BLE001
            self._signals.failed.emit(self._generation, self._page_idx, str(exc))
        else:
            if self._is_stale is None or not self._is_stale():
                self._signals.loaded.emit(self._generation, self._page_idx, payload)
        self._signals.done.emit(
            self._generation, self._page_idx, self._col_ids, self._signals
        )


class CellValueFetchSignals(QObject):
    """Qt signals for asynchronous single-cell full-value fetches (Editor / FormulaBar)."""

    loaded = Signal(int, int, str, object)
    failed = Signal(int, int, str, str)


class CellValueFetchRunnable(QRunnable):
    """Background runnable that fetches one full, untruncated cell value with CancelToken."""

    def __init__(
        self,
        engine: CsvEngine,
        request_seq: int,
        visual_row: int,
        col_id: str,
        cancel_token: CancelToken,
        signals: CellValueFetchSignals,
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._engine = engine
        self._request_seq = request_seq
        self._visual_row = visual_row
        self._col_id = col_id
        self._cancel = cancel_token
        self._signals = signals

    def run(self) -> None:
        if self._cancel.is_cancelled:
            return
        try:
            val = self._engine.get_cell_value(self._visual_row, self._col_id)
        except Exception as exc:  # noqa: BLE001
            if not self._cancel.is_cancelled:
                self._signals.failed.emit(
                    self._request_seq, self._visual_row, self._col_id, str(exc)
                )
            return
        if not self._cancel.is_cancelled:
            self._signals.loaded.emit(self._request_seq, self._visual_row, self._col_id, val)


def _merge_col_ids(
    existing: tuple[str, ...] | None, incoming: tuple[str, ...] | None
) -> tuple[str, ...] | None:
    if existing is None or incoming is None:
        return None
    if existing == incoming:
        return existing
    merged = list(existing)
    seen = set(existing)
    for cid in incoming:
        if cid not in seen:
            seen.add(cid)
            merged.append(cid)
    return tuple(merged)


class DebouncedPageFetcher(QObject):
    """Debounced page fetcher with dedicated 2-thread pool and multi-page viewport set."""

    page_loaded = Signal(int, int, object)
    page_failed = Signal(int, int, str)

    MAX_PENDING_PAGES: int = 8

    def __init__(
        self,
        engine: CsvEngine,
        page_size: int = PAGE_SIZE,
        debounce_ms: int = 21,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._page_size = page_size
        self._debounce_ms = debounce_ms

        self._generation = 0
        self._include_row_numbers: bool = False
        self._pending_pages: OrderedDict[int, tuple[str, ...] | None] = OrderedDict()
        self._pending_max_page: int = 0
        self._cached_hint: Collection[int] | None = None
        self._last_target_page: int | None = None
        # Maps (generation, page_idx) -> None (all cols) or set of in-flight col_ids
        self._in_flight: dict[tuple[int, int], set[str] | None] = {}
        # Tracks each individual active request signal so partial->full upgrades do not race
        self._in_flight_reqs: dict[
            tuple[int, int], dict[_PageFetchSignals, tuple[str, ...] | None]
        ] = {}
        self._active_signals: set[_PageFetchSignals] = set()

        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(2)

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._dispatch_pending)

    @property
    def thread_pool(self) -> QThreadPool:
        """Dedicated bounded thread pool for viewport page fetches."""
        return self._pool

    @property
    def _pending_page(self) -> int | None:
        if not self._pending_pages:
            return None
        return next(reversed(self._pending_pages))

    @_pending_page.setter
    def _pending_page(self, value: int | None) -> None:
        self._pending_pages.clear()
        if value is not None:
            self._pending_pages[value] = None

    def in_flight_pages(self) -> list[tuple[int, tuple[str, ...] | None]]:
        """Return currently in-flight `(page_idx, col_ids)` pairs for the active generation."""
        gen = self._generation
        out: list[tuple[int, tuple[str, ...] | None]] = []
        for (g, p_idx), cols in self._in_flight.items():
            if g == gen:
                out.append((p_idx, tuple(sorted(cols)) if cols is not None else None))
        for p_idx, cols_t in self._pending_pages.items():
            out.append((p_idx, cols_t))
        return out

    def set_generation(self, generation: int, *, include_row_numbers: bool = False) -> None:
        """Invalidate any pending or in-flight fetches from older model snapshots."""
        self._generation = generation
        self._include_row_numbers = bool(include_row_numbers)
        self._pending_pages.clear()
        self._cached_hint = None
        self._last_target_page = None
        self._timer.stop()

    def wait_for_done(self, timeout_ms: int = 5000) -> bool:
        """Wait for all active runnables in the dedicated page-fetch thread pool."""
        return bool(self._pool.waitForDone(timeout_ms))

    def shutdown(self, timeout_ms: int = 5000) -> bool:
        """Stop pending timers, invalidate queued fetches, and drain the fetcher thread pool."""
        self._generation += 1
        self._pending_pages.clear()
        self._cached_hint = None
        self._last_target_page = None
        self._timer.stop()
        return self.wait_for_done(timeout_ms=timeout_ms)

    def request_page(
        self,
        page_idx: int,
        generation: int,
        max_page: int,
        cached_pages: Collection[int] | None = None,
        col_ids: Sequence[str] | None = None,
    ) -> None:
        """Queue viewport page fetches: keep adjacent boundary pages together, LIFO on far jumps."""
        if generation != self._generation or page_idx < 0 or page_idx > max_page:
            return
        col_tuple: tuple[str, ...] | None = tuple(col_ids) if col_ids is not None else None
        if col_tuple is not None and not col_tuple:
            return

        if page_idx in self._pending_pages:
            merged = _merge_col_ids(self._pending_pages[page_idx], col_tuple)
            if (
                merged == self._pending_pages[page_idx]
                and self._debounce_ms > 0
                and self._timer.isActive()
            ):
                self._pending_pages.move_to_end(page_idx)
                return
            self._pending_pages[page_idx] = merged
            self._pending_pages.move_to_end(page_idx)
            restart_timer = not self._timer.isActive()
        else:
            # Drop stale pending pages that are far outside the new viewport (> 2 pages away,
            # keeping 3-page tall viewports intact while still LIFO-coalescing far jumps).
            far_pages = [p for p in self._pending_pages if abs(p - page_idx) > 2]
            for fp in far_pages:
                self._pending_pages.pop(fp, None)
            self._pending_pages[page_idx] = col_tuple
            while len(self._pending_pages) > self.MAX_PENDING_PAGES:
                self._pending_pages.popitem(last=False)
            # Restart debounce timer on far jumps (LIFO coalescing); keep running on boundary pair
            restart_timer = bool(far_pages) or not self._timer.isActive()

        self._pending_max_page = max_page
        self._cached_hint = cached_pages
        if self._debounce_ms <= 0:
            self._dispatch_pending()
        elif restart_timer:
            self._timer.start(self._debounce_ms)

    def _is_generation_stale(self, generation: int) -> bool:
        return generation != self._generation

    def _dispatch_pending(self) -> None:
        if not self._pending_pages:
            return
        pending_items = list(self._pending_pages.items())
        self._pending_pages.clear()
        max_page = self._pending_max_page
        generation = self._generation
        cached_hint: Collection[int] = self._cached_hint if self._cached_hint is not None else ()

        # Determine scroll direction from the most recently requested page and prefetch its neighbor
        target, target_cols = pending_items[-1]
        if self._last_target_page is not None and target < self._last_target_page:
            neighbor = target - 1 if target > 0 else target + 1
        else:
            neighbor = target + 1 if target < max_page else target - 1
        self._last_target_page = target

        pending_page_set = {p for p, _ in pending_items}
        if (
            0 <= neighbor <= max_page
            and neighbor not in pending_page_set
            and neighbor not in cached_hint
        ):
            pending_items.append((neighbor, target_cols))

        for p_idx, req_cols in pending_items:
            key = (generation, p_idx)
            in_flight_cols = self._in_flight.get(key)
            if key in self._in_flight:
                if in_flight_cols is None:
                    # Full page already in-flight
                    continue
                if req_cols is not None:
                    missing = tuple(c for c in req_cols if c not in in_flight_cols)
                    if not missing:
                        continue
                    req_cols = missing

            sig = _PageFetchSignals(self)
            self._active_signals.add(sig)
            reqs_for_key = self._in_flight_reqs.setdefault(key, {})
            reqs_for_key[sig] = req_cols
            self._recompute_in_flight_key(key)
            sig.loaded.connect(self._on_loaded, Qt.ConnectionType.QueuedConnection)
            sig.failed.connect(self._on_failed, Qt.ConnectionType.QueuedConnection)
            sig.done.connect(self._on_done, Qt.ConnectionType.QueuedConnection)
            runnable = _PageFetchRunnable(
                engine=self._engine,
                generation=generation,
                page_idx=p_idx,
                page_size=self._page_size,
                signals=sig,
                col_ids=req_cols,
                is_stale=functools.partial(self._is_generation_stale, generation),
                include_row_numbers=self._include_row_numbers,
            )
            self._pool.start(runnable)

    def _recompute_in_flight_key(self, key: tuple[int, int]) -> None:
        reqs = self._in_flight_reqs.get(key)
        if not reqs:
            self._in_flight_reqs.pop(key, None)
            self._in_flight.pop(key, None)
            return
        cols: set[str] = set()
        for req_cols in reqs.values():
            if req_cols is None:
                self._in_flight[key] = None
                return
            cols.update(req_cols)
        self._in_flight[key] = cols

    def _on_loaded(self, generation: int, page_idx: int, data: object) -> None:
        if generation == self._generation:
            self.page_loaded.emit(generation, page_idx, data)

    def _on_failed(self, generation: int, page_idx: int, error: str) -> None:
        if generation == self._generation:
            self.page_failed.emit(generation, page_idx, error)

    def _on_done(
        self, generation: int, page_idx: int, col_ids: object, sig: object
    ) -> None:
        key = (generation, page_idx)
        reqs = self._in_flight_reqs.get(key)
        if reqs is not None and isinstance(sig, _PageFetchSignals):
            reqs.pop(sig, None)
            self._recompute_in_flight_key(key)
        elif reqs is None:
            cur = self._in_flight.get(key)
            if cur is None:
                self._in_flight.pop(key, None)
            elif isinstance(col_ids, tuple):
                cur.difference_update(col_ids)
                if not cur:
                    self._in_flight.pop(key, None)
            else:
                self._in_flight.pop(key, None)
        if isinstance(sig, _PageFetchSignals):
            self._active_signals.discard(sig)
            sig.deleteLater()
