"""Pinned, Calc-like editable header row bar and corner badge for SpreadsheetTableView.

Renders column names directly below the A/B/C letter bar in a fixed 22 px band that stays
pinned while scrolling vertically through 10M+ rows, stays horizontally aligned with both the
main view and `_FrozenOverlayTableView`, and hosts clickable Autofilter dropdown buttons (`▾`)
plus an inline `QLineEdit` editor without touching data row indices.

No `pyarrow` imports are permitted in this module.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

import shiboken6
from PySide6.QtCore import QEvent, QPoint, QRect, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QFocusEvent,
    QFont,
    QHelpEvent,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPalette,
    QPen,
)
from PySide6.QtWidgets import QHeaderView, QLineEdit, QToolTip, QWidget

from csv_editor.engine.types import excel_col_name
from csv_editor.i18n import t
from csv_editor.ui._text_safety import MAX_EDITOR_TEXT_LENGTH, safe_tooltip
from csv_editor.ui.table_model import VirtualCsvTableModel

if TYPE_CHECKING:
    from csv_editor.ui.table_view import SpreadsheetTableView

HEADER_ROW_HEIGHT_PX: int = 22


class HeaderRowCornerBadge(QWidget):
    """Left-aligned badge next to the pinned header row (above row numbers `1..N`)."""

    clicked = Signal()
    context_menu_requested = Signal(QPoint)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(HEADER_ROW_HEIGHT_PX)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(safe_tooltip(t("table.header_row_badge_tooltip")))

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        painter = QPainter(self)
        rect = self.rect()
        pal = self.palette()
        base_col = pal.color(QPalette.ColorRole.Button)
        bg = base_col.darker(104) if base_col.lightness() > 128 else base_col.lighter(115)
        painter.fillRect(rect, bg)

        border_col = pal.color(QPalette.ColorRole.Mid)
        painter.setPen(border_col)
        painter.drawLine(rect.right(), rect.top(), rect.right(), rect.bottom())
        painter.setPen(QPen(QColor("#888888"), 1))
        painter.drawLine(rect.left(), rect.bottom(), rect.right(), rect.bottom())

        font = QFont(self.font())
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(pal.color(QPalette.ColorRole.ButtonText))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, t("table.header_row_badge"))
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:  # noqa: N802
        self.context_menu_requested.emit(event.globalPos())
        event.accept()


class _HeaderInlineLineEdit(QLineEdit):
    """Inline editor for a single header cell with Enter/Tab/Shift+Tab/Escape handling."""

    commit_requested = Signal(str, str)  # (new_text, nav_action: "down"|"right"|"left"|"stay")
    cancel_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._finished: bool = False
        self.setFrame(False)
        self.setMaxLength(MAX_EDITOR_TEXT_LENGTH)

    def mark_finished(self) -> None:
        self._finished = True

    def focusNextPrevChild(self, next: bool) -> bool:  # noqa: A002, N802
        # Tab/Shift+Tab navigate between header cells, never through the widget focus chain.
        return False

    def event(self, event: QEvent) -> bool:
        # QWidget::event() consumes Tab/Backtab for focus-chain traversal before
        # keyPressEvent() is reached; route them to our header navigation instead.
        if event.type() == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
            if event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
                self.keyPressEvent(event)
                return True
        return super().event(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        mods = event.modifiers()
        if key == Qt.Key.Key_Tab and (mods & Qt.KeyboardModifier.ShiftModifier):
            key = Qt.Key.Key_Backtab
        if key == Qt.Key.Key_Escape:
            if not self._finished:
                self._finished = True
                self.cancel_requested.emit()
            event.accept()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not self._finished:
                self._finished = True
                nav = "stay" if (mods & Qt.KeyboardModifier.ShiftModifier) else "down"
                self.commit_requested.emit(self.text(), nav)
            event.accept()
            return
        if key == Qt.Key.Key_Tab:
            if not self._finished:
                self._finished = True
                self.commit_requested.emit(self.text(), "right")
            event.accept()
            return
        if key == Qt.Key.Key_Backtab:
            if not self._finished:
                self._finished = True
                self.commit_requested.emit(self.text(), "left")
            event.accept()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        super().focusOutEvent(event)
        if not self._finished:
            self._finished = True
            self.commit_requested.emit(self.text(), "stay")


class PinnedHeaderRowBar(QWidget):
    """Horizontally-synced, vertically-pinned editable header row with Autofilter buttons."""

    filter_clicked = Signal(int)
    cell_clicked = Signal(int, object)  # (col_idx, Qt.KeyboardModifiers)
    cell_double_clicked = Signal(int)
    context_menu_requested = Signal(int, QPoint)
    edit_committed = Signal(int, str, str)  # (col_idx, new_text, nav_action)
    edit_cancelled = Signal(int)

    _BUTTON_WIDTH: int = 18

    def __init__(
        self,
        table: SpreadsheetTableView,
        header_view: QHeaderView,
        *,
        is_frozen: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._table_ref: weakref.ref[SpreadsheetTableView] = weakref.ref(table)
        self._header_view_ref: weakref.ref[QHeaderView] = weakref.ref(header_view)
        self._is_frozen = is_frozen
        self._editor: _HeaderInlineLineEdit | None = None
        self._editing_col: int = -1
        self.setFixedHeight(HEADER_ROW_HEIGHT_PX)
        self.setMouseTracking(True)

    def _get_table(self) -> SpreadsheetTableView | None:
        tbl = self._table_ref()
        if tbl is None or not shiboken6.isValid(tbl):
            return None
        return tbl

    def _get_header_view(self) -> QHeaderView | None:
        hv = self._header_view_ref()
        if hv is None or not shiboken6.isValid(hv):
            return None
        return hv

    @property
    def is_editing(self) -> bool:
        return self._editor is not None

    @property
    def editing_col(self) -> int:
        return self._editing_col

    @property
    def active_editor(self) -> QLineEdit | None:
        return self._editor

    def _get_vmodel(self) -> VirtualCsvTableModel | None:
        tbl = self._get_table()
        if tbl is None:
            return None
        model = tbl.model()
        return model if isinstance(model, VirtualCsvTableModel) else None

    def cell_rect(self, col_idx: int) -> QRect:
        """Return this bar's local rect for column `col_idx`, or invalid QRect if hidden."""
        tbl = self._get_table()
        hv = self._get_header_view()
        if tbl is None or hv is None or col_idx < 0 or hv.isSectionHidden(col_idx):
            return QRect()
        if self._is_frozen and col_idx >= tbl.frozen_column_count:
            return QRect()
        w = hv.sectionSize(col_idx)
        if w <= 0:
            return QRect()
        x = hv.sectionViewportPosition(col_idx)
        return QRect(x, 0, w, self.height())

    def filter_button_rect(self, col_idx: int) -> QRect:
        """Return the clickable `▾` Autofilter button rect for `col_idx`, or empty QRect."""
        tbl = self._get_table()
        if tbl is None or not tbl.autofilter_enabled:
            return QRect()
        vmodel = self._get_vmodel()
        if vmodel is None or vmodel.snapshot is None or vmodel.is_phantom_col(col_idx):
            return QRect()
        if col_idx < 0 or col_idx >= vmodel.data_col_count:
            return QRect()
        rect = self.cell_rect(col_idx)
        if not rect.isValid() or rect.width() < 28:
            return QRect()
        btn_w = min(self._BUTTON_WIDTH, max(12, rect.width() // 4))
        margin = 2
        return QRect(
            rect.right() - btn_w - margin,
            rect.top() + margin,
            btn_w,
            max(10, rect.height() - 2 * margin - 1),
        )

    def start_edit(self, col_idx: int, initial_text: str | None = None) -> bool:
        """Open an inline `QLineEdit` over header cell `col_idx`."""
        vmodel = self._get_vmodel()
        if vmodel is None or vmodel.snapshot is None or vmodel.read_only:
            return False
        if not (0 <= col_idx < vmodel.data_col_count):
            return False
        rect = self.cell_rect(col_idx)
        if not rect.isValid():
            return False

        self.cancel_edit()
        editor = _HeaderInlineLineEdit(self)
        editor.setGeometry(rect.adjusted(1, 1, -1, -2))
        font = QFont(self.font())
        font.setBold(True)
        editor.setFont(font)
        if initial_text is None:
            col_name = vmodel.column_name(col_idx)
            if len(col_name) > MAX_EDITOR_TEXT_LENGTH:
                editor.setMaxLength(len(col_name) + 1024)
            editor.setText(col_name)
            editor.selectAll()
        else:
            if len(initial_text) > MAX_EDITOR_TEXT_LENGTH:
                editor.setMaxLength(len(initial_text) + 1024)
            editor.setText(initial_text)
            editor.setCursorPosition(len(initial_text))
        editor.commit_requested.connect(self._on_editor_commit)
        editor.cancel_requested.connect(self._on_editor_cancel)
        self._editor = editor
        self._editing_col = col_idx
        editor.show()
        editor.raise_()
        editor.setFocus(Qt.FocusReason.OtherFocusReason)
        return True

    def sync_editor_geometry(self) -> None:
        """Reposition an open inline header editor after scrolling or column resize."""
        if self._editor is None or self._editing_col < 0:
            return
        rect = self.cell_rect(self._editing_col)
        if rect.isValid():
            self._editor.setGeometry(rect.adjusted(1, 1, -1, -2))
        else:
            self.cancel_edit()

    def commit_edit(self, nav_action: str = "stay") -> None:
        if self._editor is None:
            return
        text = self._editor.text()
        self._editor.mark_finished()
        self._on_editor_commit(text, nav_action)

    def cancel_edit(self) -> None:
        if self._editor is None:
            return
        col = self._editing_col
        ed = self._editor
        ed.mark_finished()
        self._editor = None
        self._editing_col = -1
        ed.hide()
        ed.deleteLater()
        self.update()
        if col >= 0:
            self.edit_cancelled.emit(col)

    def _on_editor_commit(self, text: str, nav_action: str) -> None:
        col = self._editing_col
        ed = self._editor
        self._editor = None
        self._editing_col = -1
        if ed is not None:
            ed.hide()
            ed.deleteLater()
        self.update()
        if col >= 0:
            self.edit_committed.emit(col, text, nav_action)

    def _on_editor_cancel(self) -> None:
        self.cancel_edit()

    def _visible_columns(self) -> list[int]:
        tbl = self._get_table()
        hv = self._get_header_view()
        if tbl is None or hv is None:
            return []
        model = tbl.model()
        if model is None:
            return []
        col_count = model.columnCount()
        if col_count <= 0:
            return []
        if self._is_frozen:
            limit = min(tbl.frozen_column_count, col_count)
            return [c for c in range(limit) if not hv.isSectionHidden(c)]

        width = self.width()
        if width <= 0:
            return []
        first = hv.logicalIndexAt(0)
        if first < 0:
            first = 0
        cols: list[int] = []
        for c in range(first, col_count):
            if hv.isSectionHidden(c):
                continue
            x = hv.sectionViewportPosition(c)
            if x > width:
                break
            w = hv.sectionSize(c)
            if x + w > 0:
                cols.append(c)
        return cols

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        tbl = self._get_table()
        if tbl is None:
            return
        painter = QPainter(self)
        pal = self.palette()
        base_col = pal.color(QPalette.ColorRole.Base)
        is_light = base_col.lightness() > 128

        # Subtle header-band surface tint clearly distinguishing header row from data rows
        header_bg = QColor("#EEF3F9") if is_light else base_col.lighter(122)
        phantom_bg = QColor("#F5F6F8") if is_light else base_col.lighter(110)
        grid_role = QPalette.ColorRole.Midlight if is_light else QPalette.ColorRole.Mid
        grid_pen = QPen(pal.color(grid_role), 1)
        bottom_pen = QPen(QColor("#888888"), 1)
        highlight_col = pal.color(QPalette.ColorRole.Highlight)
        sel_tint = QColor(highlight_col.red(), highlight_col.green(), highlight_col.blue(), 58)

        painter.fillRect(self.rect(), phantom_bg)

        vmodel = self._get_vmodel()
        autofilter_on = tbl.autofilter_enabled
        has_header_mode = tbl.has_header_mode
        active_col = tbl.header_focus_col

        bold_font = QFont(self.font())
        bold_font.setBold(True)
        no_header_font = QFont(self.font())
        no_header_font.setItalic(True)
        badge_font = QFont(self.font())
        badge_font.setPointSize(max(7, badge_font.pointSize() - 1))

        for c in self._visible_columns():
            rect = self.cell_rect(c)
            if not rect.isValid():
                continue

            is_phantom = vmodel is None or vmodel.snapshot is None or vmodel.is_phantom_col(c)
            painter.fillRect(rect, phantom_bg if is_phantom else header_bg)

            if not is_phantom and tbl.is_header_col_selected(c):
                painter.fillRect(rect, sel_tint)

            # Vertical cell divider
            painter.setPen(grid_pen)
            painter.drawLine(rect.right(), rect.top(), rect.right(), rect.bottom())

            if not is_phantom and vmodel is not None:
                text_right = rect.right() - 4

                # Clickable Autofilter dropdown button (`▾`)
                btn_rect = self.filter_button_rect(c)
                is_filtered = vmodel.is_column_filtered(c)
                is_regex = vmodel.is_column_regex_filtered(c)
                if btn_rect.isValid():
                    text_right = btn_rect.left() - 3
                    painter.save()
                    if is_regex:
                        painter.fillRect(btn_rect, QColor("#6A1B9A"))
                        painter.setPen(QColor("#FFFFFF"))
                    elif is_filtered:
                        painter.fillRect(btn_rect, QColor("#1976D2"))
                        painter.setPen(QColor("#FFFFFF"))
                    else:
                        btn_tint = QColor(0, 0, 0, 20) if is_light else QColor(255, 255, 255, 26)
                        painter.fillRect(btn_rect, btn_tint)
                        painter.setPen(
                            QColor("#444444") if is_light else pal.color(QPalette.ColorRole.Text)
                        )
                    painter.drawText(btn_rect, Qt.AlignmentFlag.AlignCenter, "▾")
                    painter.restore()
                elif not autofilter_on and is_filtered:
                    # Subtle indicator when a filter is active even if dropdown buttons are hidden
                    ind_txt = "[.*]" if is_regex else "⏷"
                    painter.save()
                    painter.setFont(badge_font)
                    ind_w = painter.fontMetrics().horizontalAdvance(ind_txt) + 4
                    ind_rect = QRect(text_right - ind_w, rect.top() + 1, ind_w, rect.height() - 2)
                    painter.setPen(QColor("#6A1B9A") if is_regex else QColor("#1976D2"))
                    painter.drawText(ind_rect, Qt.AlignmentFlag.AlignCenter, ind_txt)
                    text_right = ind_rect.left() - 2
                    painter.restore()

                # Regex badge next to button when regex filter is active
                if btn_rect.isValid() and is_regex and text_right - rect.left() > 42:
                    painter.save()
                    painter.setFont(badge_font)
                    rx_w = painter.fontMetrics().horizontalAdvance("[.*]") + 2
                    rx_rect = QRect(text_right - rx_w, rect.top() + 1, rx_w, rect.height() - 2)
                    painter.setPen(QColor("#6A1B9A") if is_light else QColor("#CE93D8"))
                    painter.drawText(rx_rect, Qt.AlignmentFlag.AlignCenter, "[.*]")
                    text_right = rx_rect.left() - 2
                    painter.restore()

                # Active sort arrow (`▲` / `▼`)
                sort_desc = vmodel.column_sort_descending(c)
                if sort_desc is not None and text_right - rect.left() > 24:
                    arrow = "▼" if sort_desc else "▲"
                    painter.save()
                    painter.setFont(badge_font)
                    arr_w = painter.fontMetrics().horizontalAdvance(arrow) + 2
                    arr_rect = QRect(text_right - arr_w, rect.top() + 1, arr_w, rect.height() - 2)
                    painter.setPen(QColor("#1565C0") if is_light else QColor("#64B5F6"))
                    painter.drawText(arr_rect, Qt.AlignmentFlag.AlignCenter, arrow)
                    text_right = arr_rect.left() - 2
                    painter.restore()

                # Header cell name
                text_rect = QRect(
                    rect.left() + 5,
                    rect.top(),
                    max(0, text_right - (rect.left() + 5)),
                    rect.height() - 1,
                )
                if text_rect.width() > 2:
                    col_name = vmodel.column_name(c)
                    painter.save()
                    if has_header_mode:
                        painter.setFont(bold_font)
                        painter.setPen(pal.color(QPalette.ColorRole.Text))
                    else:
                        painter.setFont(no_header_font)
                        painter.setPen(pal.color(QPalette.ColorRole.PlaceholderText))
                    elided = painter.fontMetrics().elidedText(
                        col_name, Qt.TextElideMode.ElideRight, text_rect.width()
                    )
                    painter.drawText(
                        text_rect,
                        Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                        elided,
                    )
                    painter.restore()

                # Active focus frame
                if active_col == c:
                    painter.save()
                    painter.setPen(QPen(highlight_col, 2))
                    painter.drawRect(rect.adjusted(1, 1, -1, -2))
                    painter.restore()

        # Bottom divider separating the pinned header row from data row 0
        painter.setPen(bottom_pen)
        painter.drawLine(0, self.height() - 1, self.width(), self.height() - 1)

        if self._is_frozen:
            painter.setPen(QPen(QColor("#888888"), 2))
            painter.drawLine(self.width() - 1, 0, self.width() - 1, self.height())

        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        hv = self._get_header_view()
        if event.button() == Qt.MouseButton.LeftButton and hv is not None:
            pos = event.position().toPoint()
            col_idx = hv.logicalIndexAt(pos.x())
            if col_idx >= 0:
                if self.filter_button_rect(col_idx).contains(pos):
                    if self.is_editing:
                        self.commit_edit("stay")
                    self.filter_clicked.emit(col_idx)
                    event.accept()
                    return
                self.cell_clicked.emit(col_idx, event.modifiers())
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        hv = self._get_header_view()
        if event.button() == Qt.MouseButton.LeftButton and hv is not None:
            pos = event.position().toPoint()
            col_idx = hv.logicalIndexAt(pos.x())
            if col_idx >= 0:
                if self.filter_button_rect(col_idx).contains(pos):
                    event.accept()
                    return
                self.cell_double_clicked.emit(col_idx)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:  # noqa: N802
        hv = self._get_header_view()
        if hv is not None:
            col_idx = hv.logicalIndexAt(event.pos().x())
            if col_idx >= 0:
                self.context_menu_requested.emit(col_idx, event.globalPos())
                event.accept()
                return
        super().contextMenuEvent(event)

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ToolTip and isinstance(event, QHelpEvent):
            hv = self._get_header_view()
            tbl = self._get_table()
            vmodel = self._get_vmodel()
            col_idx = hv.logicalIndexAt(event.pos().x()) if hv is not None else -1
            if vmodel is not None and tbl is not None and 0 <= col_idx < vmodel.data_col_count:
                parts = [f"{excel_col_name(col_idx)}: {vmodel.column_name(col_idx)}"]
                filter_tip = vmodel.header_tooltip(col_idx)
                if filter_tip:
                    parts.append(filter_tip)
                if not tbl.has_header_mode:
                    parts.append(t("table.no_header_mode_tooltip"))
                QToolTip.showText(event.globalPos(), safe_tooltip("\n".join(parts)), self)
            else:
                QToolTip.hideText()
            return True
        return super().event(event)
