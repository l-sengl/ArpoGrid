"""Background Qt worker infrastructure, progress dialog, and debounced LIFO page fetcher.

NOTE:
No `pyarrow` imports and no blocking file I/O on the Qt main thread are permitted here.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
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
            self.cancel_token.raise_if_cancelled()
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
    done = Signal(int, int, object)


class _PageFetchRunnable(QRunnable):
    """Background runnable that fetches one viewport page from `CsvEngine`."""

    def __init__(
        self,
        engine: CsvEngine,
        generation: int,
        page_idx: int,
        page_size: int,
        signals: _PageFetchSignals,
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._engine = engine
        self._generation = generation
        self._page_idx = page_idx
        self._page_size = page_size
        self._signals = signals

    def run(self) -> None:
        try:
            start_row = self._page_idx * self._page_size
            payload: object = self._engine.fetch_page_with_formulas(
                start_row, self._page_size
            )
        except Exception as exc:  # noqa: BLE001
            self._signals.failed.emit(self._generation, self._page_idx, str(exc))
        else:
            self._signals.loaded.emit(self._generation, self._page_idx, payload)
        self._signals.done.emit(self._generation, self._page_idx, self._signals)


class DebouncedPageFetcher(QObject):
    """Debounced LIFO background page fetcher that loads the target page + adjacent page."""

    page_loaded = Signal(int, int, object)
    page_failed = Signal(int, int, str)

    def __init__(
        self,
        engine: CsvEngine,
        page_size: int = PAGE_SIZE,
        debounce_ms: int = 15,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._page_size = page_size
        self._debounce_ms = debounce_ms

        self._generation = 0
        self._pending_page: int | None = None
        self._pending_max_page: int = 0
        self._cached_hint: Collection[int] | None = None
        self._last_target_page: int | None = None
        self._in_flight: set[tuple[int, int]] = set()
        self._active_signals: set[_PageFetchSignals] = set()

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._dispatch_pending)

    def set_generation(self, generation: int) -> None:
        """Invalidate any pending or in-flight fetches from older model snapshots."""
        self._generation = generation
        self._pending_page = None
        self._cached_hint = None
        self._last_target_page = None
        self._timer.stop()

    def request_page(
        self,
        page_idx: int,
        generation: int,
        max_page: int,
        cached_pages: Collection[int] | None = None,
    ) -> None:
        """Queue a LIFO page fetch (latest requested page wins)."""
        if generation != self._generation or page_idx < 0 or page_idx > max_page:
            return
        if (
            self._debounce_ms > 0
            and self._pending_page == page_idx
            and self._timer.isActive()
        ):
            return
        self._pending_page = page_idx
        self._pending_max_page = max_page
        self._cached_hint = cached_pages
        if self._debounce_ms <= 0:
            self._dispatch_pending()
        else:
            self._timer.start(self._debounce_ms)

    def _dispatch_pending(self) -> None:
        if self._pending_page is None:
            return
        target = self._pending_page
        max_page = self._pending_max_page
        generation = self._generation
        cached_hint: Collection[int] = self._cached_hint if self._cached_hint is not None else ()
        self._pending_page = None

        # Choose adjacent prefetch page based on scroll direction (default: next page)
        if self._last_target_page is not None and target < self._last_target_page:
            neighbor = target - 1 if target > 0 else target + 1
        else:
            neighbor = target + 1 if target < max_page else target - 1
        self._last_target_page = target

        pages_to_fetch = [target]
        if 0 <= neighbor <= max_page and neighbor != target and neighbor not in cached_hint:
            pages_to_fetch.append(neighbor)

        pool = QThreadPool.globalInstance()
        for p_idx in pages_to_fetch:
            key = (generation, p_idx)
            if key in self._in_flight or p_idx in cached_hint:
                continue
            self._in_flight.add(key)
            sig = _PageFetchSignals(self)
            self._active_signals.add(sig)
            sig.loaded.connect(self._on_loaded, Qt.ConnectionType.QueuedConnection)
            sig.failed.connect(self._on_failed, Qt.ConnectionType.QueuedConnection)
            sig.done.connect(self._on_done, Qt.ConnectionType.QueuedConnection)
            runnable = _PageFetchRunnable(
                engine=self._engine,
                generation=generation,
                page_idx=p_idx,
                page_size=self._page_size,
                signals=sig,
            )
            pool.start(runnable)

    def _on_loaded(self, generation: int, page_idx: int, data: object) -> None:
        if generation == self._generation:
            self.page_loaded.emit(generation, page_idx, data)

    def _on_failed(self, generation: int, page_idx: int, error: str) -> None:
        if generation == self._generation:
            self.page_failed.emit(generation, page_idx, error)

    def _on_done(self, generation: int, page_idx: int, sig: object) -> None:
        self._in_flight.discard((generation, page_idx))
        if isinstance(sig, _PageFetchSignals):
            self._active_signals.discard(sig)
            sig.deleteLater()
