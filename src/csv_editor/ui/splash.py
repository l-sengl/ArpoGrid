"""Lightweight startup splash screen, QApplication shell, and GUI crash dialog.

IMPORTANT:
Do NOT import `csv_editor.engine`, `polars`, `pyarrow`, or `main_window` at module
top-level so the splash screen can appear immediately (< 250 ms) while heavy
modules load lazily afterwards.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from PySide6.QtCore import QEvent, QObject, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFileOpenEvent,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QApplication, QMessageBox, QSplashScreen

from csv_editor import __version__
from csv_editor.i18n import SETTINGS_ORG, t
from csv_editor.ui._text_safety import safe_plain_dialog_text

SPLASH_WIDTH: int = 440
SPLASH_HEIGHT: int = 230


class _ExternalFileOpener(Protocol):
    def handle_external_file_open(self, path: Path) -> bool: ...


def is_offscreen_platform() -> bool:
    """Return True when Qt runs headless/offscreen (e.g. CI or automated tests)."""
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return True
    app = QApplication.instance()
    if app is not None:
        return QApplication.platformName().strip().lower() == "offscreen"
    return False


def show_crash_dialog(exc_value: BaseException, log_path: Path, tb_text: str) -> None:
    """Display a localized critical error dialog when a visible GUI QApplication exists."""
    if QApplication.instance() is None or is_offscreen_platform():
        return
    QMessageBox.critical(
        None,
        t("dialogs.crash.title"),
        safe_plain_dialog_text(
            t(
                "dialogs.crash.msg",
                error=exc_value,
                log_path=log_path,
                traceback=tb_text[:1000],
            )
        ),
    )


def _default_is_supported_open_file(path: Path) -> bool:
    from csv_editor.ui.main_window import is_supported_open_file

    return is_supported_open_file(path)


class FileOpenEventController(QObject):
    """Handles macOS Finder/Dock `QFileOpenEvent` deliveries (before and after window startup)."""

    file_open_requested = Signal(Path)

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        file_validator: Callable[[Path], bool] | None = None,
    ) -> None:
        super().__init__(parent)
        self._main_window: _ExternalFileOpener | None = None
        self._pending_files: list[Path] = []
        self._file_validator = file_validator or _default_is_supported_open_file

    @property
    def pending_files(self) -> tuple[Path, ...]:
        return tuple(self._pending_files)

    def attach_main_window(self, window: _ExternalFileOpener) -> None:
        """Bind `window` and flush any `QFileOpenEvent` paths queued during application startup."""
        self._main_window = window
        if self._pending_files:
            queued = list(self._pending_files)
            self._pending_files.clear()
            for path in queued:
                QTimer.singleShot(0, lambda p=path: self._dispatch(p))

    def _dispatch(self, path: Path) -> None:
        if self._main_window is not None:
            self._main_window.handle_external_file_open(path)

    def handle_event(self, event: QEvent) -> bool:
        """Process a `QFileOpenEvent`; returns True when a supported local file was accepted."""
        if event.type() != QEvent.Type.FileOpen or not isinstance(event, QFileOpenEvent):
            return False
        raw_path = event.file()
        if not raw_path and event.url().isLocalFile():
            raw_path = event.url().toLocalFile()
        if not raw_path:
            return False
        path = Path(raw_path)
        if not path.is_file() or not self._file_validator(path):
            return False
        self.file_open_requested.emit(path)
        if self._main_window is not None:
            QTimer.singleShot(0, lambda p=path: self._dispatch(p))
        else:
            self._pending_files.append(path)
        event.accept()
        return True

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if self.handle_event(event):
            return True
        return super().eventFilter(watched, event)


class ArpoGridApplication(QApplication):
    """QApplication subclass routing macOS Finder/Dock `QFileOpenEvent` to `MainWindow`."""

    file_open_requested = Signal(Path)

    def __init__(self, argv: list[str]) -> None:
        self._file_open_controller: FileOpenEventController | None = None
        super().__init__(argv)
        controller = FileOpenEventController(self)
        controller.file_open_requested.connect(self.file_open_requested)
        self._file_open_controller = controller

    @property
    def file_open_controller(self) -> FileOpenEventController:
        assert self._file_open_controller is not None
        return self._file_open_controller

    def attach_main_window(self, window: _ExternalFileOpener) -> None:
        if self._file_open_controller is not None:
            self._file_open_controller.attach_main_window(window)

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.FileOpen:
            controller = getattr(self, "_file_open_controller", None)
            if controller is not None and controller.handle_event(event):
                return True
        return super().event(event)


def create_gui_application(argv: list[str] | None = None) -> tuple[QApplication, bool]:
    """Return the active `QApplication`, creating `ArpoGridApplication` if needed."""
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing, False

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = ArpoGridApplication(sys.argv if argv is None else list(argv))
    app.setApplicationName(t("window.app_name"))
    app.setApplicationDisplayName("ArpoGrid")
    app.setOrganizationName(SETTINGS_ORG)
    app.setStyle("Fusion")
    return app, True


def _is_dark_theme() -> bool:
    app = QApplication.instance()
    if isinstance(app, QApplication):
        bg = app.palette().color(QPalette.ColorRole.Window)
        return bg.lightness() < 128
    return False


def _render_splash_background(*, width: int, height: int, dpr: float, dark: bool) -> QPixmap:
    """Render a crisp, theme-aware background card with vector ArpoGrid logo."""
    scale = max(1.0, float(dpr))
    pm = QPixmap(int(round(width * scale)), int(round(height * scale)))
    pm.setDevicePixelRatio(scale)
    pm.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    # Card background & subtle border
    card_rect = QRectF(1.0, 1.0, width - 2.0, height - 2.0)
    card_path = QPainterPath()
    card_path.addRoundedRect(card_rect, 12.0, 12.0)

    if dark:
        bg_top = QColor("#1E242E")
        bg_bottom = QColor("#151A22")
        border_col = QColor("#323D4E")
        title_col = QColor("#F3F6FA")
        subtitle_col = QColor("#A6B4C8")
        badge_bg = QColor("#283548")
        badge_fg = QColor("#9EC5FE")
    else:
        bg_top = QColor("#FFFFFF")
        bg_bottom = QColor("#F4F7FB")
        border_col = QColor("#D5DFEC")
        title_col = QColor("#162133")
        subtitle_col = QColor("#53637A")
        badge_bg = QColor("#E6F0FC")
        badge_fg = QColor("#1B5EBF")

    bg_grad = QLinearGradient(0.0, 0.0, 0.0, float(height))
    bg_grad.setColorAt(0.0, bg_top)
    bg_grad.setColorAt(1.0, bg_bottom)
    painter.fillPath(card_path, bg_grad)

    painter.setPen(QPen(border_col, 1.25))
    painter.drawPath(card_path)

    # Vector ArpoGrid logo badge (top-left)
    logo_rect = QRectF(28.0, 32.0, 56.0, 56.0)
    logo_path = QPainterPath()
    logo_path.addRoundedRect(logo_rect, 12.0, 12.0)
    logo_grad = QLinearGradient(logo_rect.topLeft(), logo_rect.bottomRight())
    logo_grad.setColorAt(0.0, QColor("#2563EB"))
    logo_grad.setColorAt(1.0, QColor("#0EA5E9"))
    painter.fillPath(logo_path, logo_grad)

    # Stylized 3x3 spreadsheet grid inside logo badge
    painter.setPen(QPen(QColor("#FFFFFF"), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    gx, gy, gw, gh = 40.0, 44.0, 32.0, 32.0
    painter.drawRoundedRect(QRectF(gx, gy, gw, gh), 3.0, 3.0)
    # Header row highlight
    painter.fillRect(QRectF(gx + 1.0, gy + 1.0, gw - 2.0, 9.0), QColor(255, 255, 255, 70))
    # Inner grid lines
    painter.drawLine(int(gx), int(gy + 11), int(gx + gw), int(gy + 11))
    painter.drawLine(int(gx), int(gy + 21), int(gx + gw), int(gy + 21))
    painter.drawLine(int(gx + 11), int(gy + 11), int(gx + 11), int(gy + gh))
    painter.drawLine(int(gx + 22), int(gy + 11), int(gx + 22), int(gy + gh))

    # App title
    title_font = QFont()
    title_font.setPointSize(20)
    title_font.setBold(True)
    painter.setFont(title_font)
    painter.setPen(title_col)
    painter.drawText(
        QRectF(100.0, 30.0, width - 190.0, 34.0),
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        "ArpoGrid",
    )

    # Version pill (top-right)
    version_text = f"v{__version__}"
    ver_font = QFont()
    ver_font.setPointSize(9)
    ver_font.setBold(True)
    painter.setFont(ver_font)
    ver_rect = QRectF(width - 96.0, 36.0, 68.0, 22.0)
    ver_path = QPainterPath()
    ver_path.addRoundedRect(ver_rect, 11.0, 11.0)
    painter.fillPath(ver_path, badge_bg)
    painter.setPen(badge_fg)
    painter.drawText(ver_rect, Qt.AlignmentFlag.AlignCenter, version_text)

    # Subtitle
    sub_font = QFont()
    sub_font.setPointSize(10)
    painter.setFont(sub_font)
    painter.setPen(subtitle_col)
    painter.drawText(
        QRectF(100.0, 66.0, width - 128.0, 40.0),
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
        t("startup.subtitle"),
    )

    painter.end()
    return pm


class StartupSplash(QSplashScreen):
    """Lightweight cross-platform splash screen shown while heavy modules initialize."""

    def __init__(self, *, initial_status: str | None = None) -> None:
        self._dark = _is_dark_theme()
        app = QApplication.instance()
        dpr = 1.0
        if isinstance(app, QApplication) and app.primaryScreen() is not None:
            dpr = float(app.primaryScreen().devicePixelRatio())

        pixmap = _render_splash_background(
            width=SPLASH_WIDTH,
            height=SPLASH_HEIGHT,
            dpr=dpr,
            dark=self._dark,
        )
        super().__init__(
            pixmap,
            Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.FramelessWindowHint,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._status_text: str = (
            initial_status if initial_status is not None else t("startup.starting")
        )
        self._progress: float = 0.15

    @property
    def status_text(self) -> str:
        """Return the currently displayed startup status message."""
        return self._status_text

    def set_status(
        self,
        message: str,
        *,
        progress: float | None = None,
        process_events: bool = True,
    ) -> None:
        """Update the localized startup status line and flush paint events."""
        self._status_text = message
        if progress is not None:
            self._progress = max(0.0, min(1.0, float(progress)))
        self.repaint()
        if process_events:
            app = QApplication.instance()
            if app is not None:
                app.processEvents()

    def safe_close(self) -> None:
        """Close the splash screen safely and idempotently."""
        try:
            self.close()
        except RuntimeError:
            pass

    def drawContents(self, painter: QPainter) -> None:  # noqa: N802
        """Draw the dynamic status message and subtle progress bar over the splash card."""
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        if self._dark:
            track_col = QColor("#2A3342")
            fill_col = QColor("#3B82F6")
            status_col = QColor("#C6D2E3")
        else:
            track_col = QColor("#E2EAF4")
            fill_col = QColor("#2563EB")
            status_col = QColor("#3D4E66")

        bar_x = 28.0
        bar_w = float(SPLASH_WIDTH - 56)
        bar_y = float(SPLASH_HEIGHT - 60)
        bar_h = 5.0

        track_path = QPainterPath()
        track_path.addRoundedRect(QRectF(bar_x, bar_y, bar_w, bar_h), 2.5, 2.5)
        painter.fillPath(track_path, track_col)

        fill_w = max(12.0, bar_w * self._progress)
        fill_path = QPainterPath()
        fill_path.addRoundedRect(QRectF(bar_x, bar_y, min(bar_w, fill_w), bar_h), 2.5, 2.5)
        painter.fillPath(fill_path, fill_col)

        status_font = QFont()
        status_font.setPointSize(9)
        painter.setFont(status_font)
        painter.setPen(status_col)
        text_rect = QRectF(bar_x, bar_y + 12.0, bar_w, 28.0)
        elided = painter.fontMetrics().elidedText(
            self._status_text,
            Qt.TextElideMode.ElideRight,
            int(bar_w),
        )
        painter.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            elided,
        )
        painter.restore()
