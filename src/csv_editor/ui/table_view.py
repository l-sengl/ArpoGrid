"""High-performance spreadsheet QTableView with keyboard nav, TSV clipboard, and frozen columns.

NOTE:
No `pyarrow` imports and no blocking full-table scans on the Qt main thread are permitted here.
"""

from __future__ import annotations

import csv
import io
import logging
import re
import sys
from collections.abc import Callable, Sequence
from typing import Any

import shiboken6
from PySide6.QtCore import (
    QAbstractItemModel,
    QEvent,
    QItemSelection,
    QItemSelectionModel,
    QItemSelectionRange,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    QPoint,
    QRect,
    QSize,
    Qt,
    QThreadPool,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QFocusEvent,
    QFont,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPalette,
    QPen,
    QResizeEvent,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFrame,
    QHeaderView,
    QInputDialog,
    QLineEdit,
    QMenu,
    QMessageBox,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionHeader,
    QStyleOptionViewItem,
    QTableView,
    QWidget,
)

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import (
    PAGE_SIZE,
    CancelToken,
    TableSnapshot,
    excel_col_name,
    noop_progress,
)
from csv_editor.i18n import t
from csv_editor.ui._header_row_bar import (
    HEADER_ROW_HEIGHT_PX,
    HeaderRowCornerBadge,
    PinnedHeaderRowBar,
)
from csv_editor.ui._text_safety import MAX_EDITOR_TEXT_LENGTH
from csv_editor.ui.table_model import VirtualCsvTableModel
from csv_editor.ui.workers import CellValueFetchRunnable, CellValueFetchSignals

# Windows-safe CSV field size limit (C long is 32-bit on 64-bit Windows).
csv.field_size_limit(min(sys.maxsize, 2_147_483_647))

ROW_HEIGHT_PX: int = 22
COPY_ROW_WARNING_THRESHOLD: int = 200_000
ASYNC_CELL_THRESHOLD: int = 50_000

TaskRunnerCallback = Callable[
    [str, str, Callable[[CancelToken, Callable[[int, str], None]], Any], Callable[[Any], None]],
    None,
]


def format_tsv(rows: Sequence[Sequence[Any]]) -> str:
    """Format a 2D table of values as RFC-4180 TSV (compatible with LibreOffice Calc & Excel)."""
    buf = io.StringIO(newline="")
    writer = csv.writer(
        buf,
        delimiter="\t",
        quotechar='"',
        quoting=csv.QUOTE_MINIMAL,
        lineterminator="\n",
    )
    for row in rows:
        writer.writerow(
            ["" if val is None else (val if isinstance(val, str) else str(val)) for val in row]
        )
    return buf.getvalue()


def parse_tsv(tsv_text: str) -> list[list[str]]:
    """Parse RFC-4180 TSV text (preserving quoted multi-line cells)."""
    if not tsv_text:
        return []
    reader = csv.reader(io.StringIO(tsv_text, newline=""), delimiter="\t", quotechar='"')
    return [row for row in reader]


def _merge_row_slices(ranges: Sequence[tuple[int, int]]) -> list[slice]:
    """Merge inclusive `(top, bottom)` row spans into sorted disjoint Python `slice` objects."""
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged: list[tuple[int, int]] = []
    cur_s, cur_e = ordered[0]
    for s, e in ordered[1:]:
        if s <= cur_e + 1:
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    return [slice(s, e + 1) for s, e in merged]


def _is_macos_platform(platform: str | None = None) -> bool:
    return (sys.platform if platform is None else platform) == "darwin"


def _is_copy_fill_modifier(
    mods: Qt.KeyboardModifier,
    *,
    platform: str | None = None,
) -> bool:
    """Return True when the fill-handle modifier requests copy-only instead of series fill.

    Windows/Linux use `Ctrl` (`ControlModifier`); macOS additionally accepts `Option`
    (`AltModifier`) alongside `Command` (`ControlModifier`), matching macOS drag-copy habits.
    """
    if mods & Qt.KeyboardModifier.ControlModifier:
        return True
    if _is_macos_platform(platform) and (mods & Qt.KeyboardModifier.AltModifier):
        return True
    return False


def _is_fill_selection_enter_modifier(
    mods: Qt.KeyboardModifier,
    *,
    platform: str | None = None,
) -> bool:
    """Return True for `Ctrl+Enter` (or `Cmd+Enter` / `Control+Enter` on macOS)."""
    if mods & Qt.KeyboardModifier.ControlModifier:
        return True
    if _is_macos_platform(platform) and (mods & Qt.KeyboardModifier.MetaModifier):
        return True
    return False


def _is_column_select_space_modifier(
    mods: Qt.KeyboardModifier,
    *,
    platform: str | None = None,
) -> bool:
    """Return True for `Ctrl+Space` (and `Control+Space` / `MetaModifier` on macOS,
    since `Cmd+Space` is reserved by macOS Spotlight).
    """
    if mods & Qt.KeyboardModifier.ControlModifier:
        return True
    if _is_macos_platform(platform) and (mods & Qt.KeyboardModifier.MetaModifier):
        return True
    return False


_logger = logging.getLogger(__name__)


class _SpreadsheetItemDelegate(QStyledItemDelegate):
    """Delegate that intercepts Ctrl+Enter inside the cell editor to fill all selected cells."""

    def __init__(self, table_view: SpreadsheetTableView) -> None:
        super().__init__(table_view)
        self._table_view = table_view
        self._active_editor: QWidget | None = None
        self._editor_fetch_seq: int = 0
        self._editor_fetch_cancel: CancelToken | None = None
        self._editor_fetch_signals = CellValueFetchSignals(self)
        self._editor_fetch_signals.loaded.connect(self._on_editor_full_value_loaded)
        self._editor_fetch_signals.failed.connect(self._on_editor_full_value_failed)
        self._editor_fetch_target: tuple[int, int, str, TableSnapshot, int] | None = None
        self._pending_typed_text: str | None = None
        self._initial_trigger_event: QEvent | None = None

    @property
    def active_editor(self) -> QWidget | None:
        if self._active_editor is not None and shiboken6.isValid(self._active_editor):
            return self._active_editor
        self._active_editor = None
        return None

    def set_pending_initial_typed_text(
        self, text: str | None, trigger_event: QEvent | None = None
    ) -> None:
        """Record initial printable character from `AnyKeyPressed` while async fetch runs."""
        self._pending_typed_text = text
        self._initial_trigger_event = trigger_event

    def is_editor_fetch_pending(self) -> bool:
        return self._editor_fetch_target is not None

    def createEditor(
        self,
        parent: QWidget,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> QWidget:
        editor = super().createEditor(parent, option, index)
        if isinstance(editor, QLineEdit):
            editor.setMaxLength(MAX_EDITOR_TEXT_LENGTH)
        editor.installEventFilter(self)
        self._active_editor = editor
        return editor

    def _cancel_editor_fetch(self) -> None:
        if self._editor_fetch_cancel is not None:
            self._editor_fetch_cancel.cancel()
            self._editor_fetch_cancel = None
        self._editor_fetch_target = None
        self._pending_typed_text = None
        self._initial_trigger_event = None

    def _on_editor_full_value_failed(
        self, seq: int, row: int, col_id: str, error: str
    ) -> None:
        if seq != self._editor_fetch_seq or self._editor_fetch_target is None:
            return
        t_row, _t_col, t_cid, _t_snap, _t_ver = self._editor_fetch_target
        if t_row != row or t_cid != col_id:
            return
        self._editor_fetch_target = None
        self._pending_typed_text = None
        self._initial_trigger_event = None
        _logger.warning(
            "Inline editor async cell fetch failed at row=%d col_id=%s: %s",
            row,
            col_id,
            error,
        )
        editor = self.active_editor
        if isinstance(editor, QLineEdit):
            editor.setProperty("_oversized_fetching", False)
            editor.setProperty("_oversized_readonly", True)
            editor.setReadOnly(True)
            editor.setToolTip(t("status.operation_failed", error=error))

    def _on_editor_full_value_loaded(
        self, seq: int, row: int, col_id: str, value: object
    ) -> None:
        if seq != self._editor_fetch_seq:
            return
        editor = self.active_editor
        if not isinstance(editor, QLineEdit) or self._editor_fetch_target is None:
            return
        t_row, _t_col, t_cid, t_snap, t_ver = self._editor_fetch_target
        if t_row != row or t_cid != col_id:
            return
        self._editor_fetch_target = None
        pending_typed = self._pending_typed_text
        self._pending_typed_text = None
        self._initial_trigger_event = None
        editor.setProperty("_oversized_fetching", False)

        vmodel = self._table_view._get_virtual_model()
        if (
            self._table_view._is_read_only()
            or vmodel is None
            or vmodel.snapshot is not t_snap
            or vmodel.snapshot.overlay_version != t_ver
        ):
            editor.setReadOnly(True)
            editor.setProperty("_oversized_readonly", True)
            return

        text = "" if value is None else str(value)
        if len(text) > MAX_EDITOR_TEXT_LENGTH:
            cap = max(0, MAX_EDITOR_TEXT_LENGTH - 1)
            preview = f"{text[:cap]}…" if cap > 0 else "…"
            editor.setReadOnly(True)
            editor.setProperty("_oversized_readonly", True)
            editor.setText(preview)
            return
        editor.setReadOnly(False)
        editor.setProperty("_oversized_readonly", False)
        if pending_typed is not None:
            editor.setText(pending_typed)
            editor.setCursorPosition(len(pending_typed))
        else:
            editor.setText(text)
            editor.selectAll()

    def setEditorData(
        self, editor: QWidget, index: QModelIndex | QPersistentModelIndex
    ) -> None:
        if isinstance(editor, QLineEdit):
            pending_typed = self._pending_typed_text
            initial_ev = self._initial_trigger_event
            self._cancel_editor_fetch()
            raw_val = index.data(Qt.ItemDataRole.EditRole)
            text = "" if raw_val is None else str(raw_val)
            vmodel = self._table_view._get_virtual_model()
            engine = self._table_view._get_engine()
            row = index.row()
            col = index.column()
            if (
                vmodel is not None
                and engine is not None
                and vmodel.snapshot is not None
                and 0 <= col < len(vmodel.snapshot.columns)
                and vmodel.is_cell_truncated(row, col)
            ):
                snap = vmodel.snapshot
                col_id = snap.columns[col].col_id
                editor.setReadOnly(True)
                editor.setProperty("_oversized_readonly", True)
                editor.setProperty("_oversized_fetching", True)
                editor.setText(text)
                self._pending_typed_text = pending_typed
                self._initial_trigger_event = initial_ev
                self._editor_fetch_seq += 1
                tok = CancelToken()
                self._editor_fetch_cancel = tok
                self._editor_fetch_target = (row, col, col_id, snap, snap.overlay_version)
                QThreadPool.globalInstance().start(
                    CellValueFetchRunnable(
                        engine=engine,
                        request_seq=self._editor_fetch_seq,
                        visual_row=row,
                        col_id=col_id,
                        cancel_token=tok,
                        signals=self._editor_fetch_signals,
                    )
                )
                return
            if len(text) > MAX_EDITOR_TEXT_LENGTH:
                # Guard against silent truncation on extreme oversized cells
                cap = max(0, MAX_EDITOR_TEXT_LENGTH - 1)
                preview = f"{text[:cap]}…" if cap > 0 else "…"
                editor.setReadOnly(True)
                editor.setProperty("_oversized_readonly", True)
                editor.setProperty("_oversized_fetching", False)
                editor.setText(preview)
                return
            editor.setReadOnly(False)
            editor.setProperty("_oversized_readonly", False)
            editor.setProperty("_oversized_fetching", False)
            editor.setText(text)
            return
        super().setEditorData(editor, index)

    def setModelData(
        self,
        editor: QWidget,
        model: QAbstractItemModel,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        if isinstance(editor, QLineEdit) and bool(editor.property("_oversized_readonly")):
            return
        if isinstance(editor, QLineEdit):
            interceptor = getattr(self._table_view, "_manual_cell_commit_interceptor", None)
            if interceptor is not None:
                new_text = editor.text()
                old_raw = model.data(index, Qt.ItemDataRole.EditRole)
                old_text = "" if old_raw is None else str(old_raw)
                if not interceptor(index.row(), index.column(), new_text, old_text):
                    return
        super().setModelData(editor, model, index)

    def destroyEditor(
        self, editor: QWidget, index: QModelIndex | QPersistentModelIndex
    ) -> None:
        if self._active_editor is editor:
            self._cancel_editor_fetch()
            self._active_editor = None
        super().destroyEditor(editor, index)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
            key = event.key()
            mods = event.modifiers()
            if isinstance(obj, QLineEdit) and bool(obj.property("_oversized_fetching")):
                if event is self._initial_trigger_event:
                    self._initial_trigger_event = None
                    return True
                if key == Qt.Key.Key_Backspace and self._pending_typed_text is not None:
                    self._pending_typed_text = self._pending_typed_text[:-1]
                    return True
                txt = event.text()
                if (
                    txt
                    and txt.isprintable()
                    and not (
                        mods
                        & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier)
                    )
                    and self._pending_typed_text is not None
                ):
                    self._pending_typed_text += txt
                    return True
            if key == Qt.Key.Key_Tab:
                if isinstance(obj, QWidget):
                    self.commitData.emit(obj)
                    self.closeEditor.emit(
                        obj, QStyledItemDelegate.EndEditHint.EditNextItem
                    )
                    return True
            if key == Qt.Key.Key_Backtab:
                if isinstance(obj, QWidget):
                    self.commitData.emit(obj)
                    self.closeEditor.emit(
                        obj, QStyledItemDelegate.EndEditHint.EditPreviousItem
                    )
                    return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                if mods & Qt.KeyboardModifier.AltModifier:
                    if isinstance(obj, QLineEdit):
                        obj.insert("\n")
                    return True
                if _is_fill_selection_enter_modifier(mods):
                    if isinstance(obj, QLineEdit) and bool(obj.property("_oversized_readonly")):
                        return True
                    if isinstance(obj, QLineEdit):
                        text = obj.text()
                    else:
                        text = str(obj.property("text") or "")
                    # Close editor without single-cell setData, then fill entire selection
                    if isinstance(obj, QWidget):
                        self.closeEditor.emit(obj, QStyledItemDelegate.EndEditHint.NoHint)
                    self._table_view.fill_selection_with_value(text)
                    return True
                if isinstance(obj, QWidget):
                    self._table_view._pending_commit_row_delta = (  # noqa: SLF001
                        -1 if (mods & Qt.KeyboardModifier.ShiftModifier) else 1
                    )
                    self.commitData.emit(obj)
                    self.closeEditor.emit(
                        obj, QStyledItemDelegate.EndEditHint.SubmitModelCache
                    )
                    return True
        return super().eventFilter(obj, event)


class _FastVerticalHeaderView(QHeaderView):
    """O(1) vertical row-number header avoiding O(cols) selection probing on 200+ column tables."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Vertical, parent)
        self.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.setMinimumSectionSize(ROW_HEIGHT_PX)
        self.setDefaultSectionSize(ROW_HEIGHT_PX)
        self._cached_digits: int = -1
        self._cached_width: int = 36

    def _compute_width(self) -> int:
        model = self.model()
        rows = model.rowCount() if model is not None else 0
        if isinstance(model, VirtualCsvTableModel):
            max_num = max(rows, model.total_row_count + model.phantom_row_count)
        else:
            max_num = rows
        digits = max(2, len(str(max(1, max_num))))
        if digits != self._cached_digits:
            self._cached_digits = digits
            self._cached_width = max(32, self.fontMetrics().horizontalAdvance("9" * digits) + 16)
        return self._cached_width

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self._compute_width(), super().sizeHint().height())

    def sectionSizeFromContents(self, _logical_index: int) -> QSize:  # noqa: N802
        return QSize(self._compute_width(), ROW_HEIGHT_PX)


class _FilterableHeaderView(QHeaderView):
    """Horizontal header painting a clickable Autofilter button per column + click-to-select."""

    filter_clicked = Signal(int)
    sort_clicked = Signal(int)

    _BUTTON_WIDTH: int = 18

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setSectionsClickable(True)
        self.setHighlightSections(True)
        self._press_pos: QPoint | None = None
        self._press_section: int = -1
        self._letters_only: bool = True

    def set_letters_only(self, letters_only: bool) -> None:
        if self._letters_only != letters_only:
            self._letters_only = letters_only
            self.viewport().update()

    def _filter_button_rect(self, section_rect: QRect) -> QRect:
        btn_w = min(self._BUTTON_WIDTH, max(12, section_rect.width() // 4))
        margin = 3
        return QRect(
            section_rect.right() - btn_w - margin,
            section_rect.top() + margin,
            btn_w,
            max(10, section_rect.height() - 2 * margin),
        )

    def paintSection(self, painter: QPainter, rect: QRect, logical_index: int) -> None:  # noqa: N802
        if not rect.isValid():
            return

        model = self.model()
        opt = QStyleOptionHeader()
        self.initStyleOption(opt)
        opt.rect = rect
        opt.section = logical_index
        opt.orientation = Qt.Orientation.Horizontal
        opt.textAlignment = self.defaultAlignment()

        is_phantom = (
            isinstance(model, VirtualCsvTableModel) and model.is_phantom_col(logical_index)
        )

        if model is not None:
            if self._letters_only:
                opt.text = excel_col_name(logical_index)
                opt.textAlignment = Qt.AlignmentFlag.AlignCenter
            else:
                raw_text = model.headerData(
                    logical_index, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole
                )
                opt.text = "" if raw_text is None else str(raw_text)
            fg_data = model.headerData(
                logical_index, Qt.Orientation.Horizontal, Qt.ItemDataRole.ForegroundRole
            )
            if isinstance(fg_data, QBrush):
                opt.palette.setBrush(QPalette.ColorRole.ButtonText, fg_data)
                opt.palette.setBrush(QPalette.ColorRole.WindowText, fg_data)
            elif isinstance(fg_data, QColor):
                fg_brush = QBrush(fg_data)
                opt.palette.setBrush(QPalette.ColorRole.ButtonText, fg_brush)
                opt.palette.setBrush(QPalette.ColorRole.WindowText, fg_brush)
            font_data = (
                None
                if self._letters_only
                else model.headerData(
                    logical_index, Qt.Orientation.Horizontal, Qt.ItemDataRole.FontRole
                )
            )
            if isinstance(font_data, QFont):
                opt.fontMetrics = painter.fontMetrics()
                painter.save()
                painter.setFont(font_data)
            else:
                painter.save()
        else:
            painter.save()

        # Section position for native border rendering
        visual_idx = self.visualIndex(logical_index)
        count = self.count()
        if count <= 1:
            opt.position = QStyleOptionHeader.SectionPosition.OnlyOneSection
        elif visual_idx == 0:
            opt.position = QStyleOptionHeader.SectionPosition.Beginning
        elif visual_idx == count - 1:
            opt.position = QStyleOptionHeader.SectionPosition.End
        else:
            opt.position = QStyleOptionHeader.SectionPosition.Middle

        # O(1) selection highlight via selection ranges (avoids Qt's O(N) isColumnSelected()
        # which loops over all 1M+ rows calling model.flags() on every repaint).
        sel_model = self.selectionModel()
        if sel_model is not None and self.highlightSections() and model is not None:
            row_count = model.rowCount()
            for sel_range in sel_model.selection():
                if sel_range.left() <= logical_index <= sel_range.right():
                    opt.state |= QStyle.StateFlag.State_On
                    if (
                        row_count > 0
                        and sel_range.top() == 0
                        and sel_range.bottom() >= row_count - 1
                    ):
                        opt.state |= QStyle.StateFlag.State_Sunken
                    break

        # Highlight column letter if that column's pinned header cell is selected
        parent_w = self.parent()
        if isinstance(parent_w, _FrozenOverlayTableView):
            parent_table: SpreadsheetTableView | None = parent_w._parent_table  # noqa: SLF001
        elif isinstance(parent_w, SpreadsheetTableView):
            parent_table = parent_w
        else:
            parent_table = None
        if parent_table is not None and parent_table.is_header_col_selected(logical_index):
            opt.state |= QStyle.StateFlag.State_On

        if self.isEnabled():
            opt.state |= QStyle.StateFlag.State_Enabled
        if self.window().isActiveWindow():
            opt.state |= QStyle.StateFlag.State_Active

        self.style().drawControl(QStyle.ControlElement.CE_Header, opt, painter, self)
        painter.restore()

        if self._letters_only or is_phantom or rect.width() < 28:
            return

        is_filtered = (
            isinstance(model, VirtualCsvTableModel)
            and model.is_column_filtered(logical_index)
        )
        is_regex_filtered = (
            isinstance(model, VirtualCsvTableModel)
            and model.is_column_regex_filtered(logical_index)
        )
        btn_rect = self._filter_button_rect(rect)
        painter.save()
        if is_regex_filtered:
            painter.fillRect(btn_rect, QColor("#6A1B9A"))
            painter.setPen(QColor("#FFFFFF"))
        elif is_filtered:
            painter.fillRect(btn_rect, QColor("#1976D2"))
            painter.setPen(QColor("#FFFFFF"))
        else:
            painter.fillRect(btn_rect, QColor(0, 0, 0, 18))
            painter.setPen(QColor("#555555"))
        painter.drawText(btn_rect, Qt.AlignmentFlag.AlignCenter, "▾")
        painter.restore()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            sec = self.logicalIndexAt(pos)
            self._press_pos = pos
            self._press_section = sec
            model = self.model()
            is_phantom = isinstance(model, VirtualCsvTableModel) and model.is_phantom_col(sec)
            if not self._letters_only and sec >= 0 and not is_phantom:
                sec_rect = QRect(
                    self.sectionViewportPosition(sec),
                    0,
                    self.sectionSize(sec),
                    self.height(),
                )
                if self._filter_button_rect(sec_rect).contains(pos):
                    self._press_section = -1
                    self.filter_clicked.emit(sec)
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._press_pos = None
        self._press_section = -1
        super().mouseReleaseEvent(event)


class _SmartActionMenu(QMenu):
    """QMenu whose submenu parent items run their last-used action on click or Enter.

    Hovering or pressing Right Arrow still opens the submenu to choose another option.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._submenu_defaults: dict[QAction, Callable[[], None]] = {}
        self._triggered_default: Callable[[], None] | None = None

    def register_submenu_default(
        self, menu_action: QAction, callback: Callable[[], None]
    ) -> None:
        self._submenu_defaults[menu_action] = callback

    def consume_triggered_default(self) -> Callable[[], None] | None:
        cb = self._triggered_default
        self._triggered_default = None
        return cb

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            act = self.actionAt(event.position().toPoint())
            if act is not None and act in self._submenu_defaults:
                self._triggered_default = self._submenu_defaults[act]
                self.close()
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            act = self.activeAction()
            if act is not None and act in self._submenu_defaults:
                self._triggered_default = self._submenu_defaults[act]
                self.close()
                event.accept()
                return
        super().keyPressEvent(event)


def _selection_exceeds_threshold(
    selected: QItemSelection,
    deselected: QItemSelection,
    threshold: int = 10_000,
) -> bool:
    """Return True in O(ranges) if `selected` or `deselected` spans > `threshold` cells."""
    total = 0
    for sel in (selected, deselected):
        for r in sel:
            if r.isValid() and not r.isEmpty():
                total += (r.bottom() - r.top() + 1) * (r.right() - r.left() + 1)
                if total > threshold:
                    return True
    return False


class _FrozenOverlayTableView(QTableView):
    """Frozen-column overlay QTableView with O(1) selectionChanged and fill-handle forwarding."""

    def __init__(self, parent_table: SpreadsheetTableView) -> None:
        super().__init__(parent_table)
        self._parent_table = parent_table
        self._in_update_geometries: bool = False
        self.viewport().setMouseTracking(True)

    def updateGeometries(self) -> None:  # noqa: N802
        if self._in_update_geometries or not shiboken6.isValid(self):
            return
        self._in_update_geometries = True
        try:
            super().updateGeometries()
            hh = self.horizontalHeader()
            hh_h = hh.height() if (hh is not None and hh.isVisible()) else 0
            self.setViewportMargins(0, hh_h + HEADER_ROW_HEIGHT_PX, 0, 0)
            bar = getattr(self._parent_table, "_frozen_header_row_bar", None)
            if bar is not None and shiboken6.isValid(bar):
                bar.setGeometry(0, hh_h, self.width(), HEADER_ROW_HEIGHT_PX)
                bar.raise_()
        finally:
            self._in_update_geometries = False

    def selectionChanged(  # noqa: N802
        self, selected: QItemSelection, deselected: QItemSelection
    ) -> None:
        if _selection_exceeds_threshold(selected, deselected):
            # Avoid Qt C++ visualRegionForSelection() and QAccessible 1M-cell index walks
            self.viewport().update()
            self.horizontalHeader().viewport().update()
            return
        super().selectionChanged(selected, deselected)

    def closeEditor(  # noqa: N802
        self,
        editor: QWidget,
        hint: QStyledItemDelegate.EndEditHint,
    ) -> None:
        super().closeEditor(editor, hint)
        if hint == QStyledItemDelegate.EndEditHint.SubmitModelCache:
            delta = self._parent_table._pending_commit_row_delta  # noqa: SLF001
            self._parent_table._pending_commit_row_delta = 1  # noqa: SLF001
            self._parent_table._move_current(row_delta=delta, col_delta=0)  # noqa: SLF001
        elif hint == QStyledItemDelegate.EndEditHint.EditNextItem:
            self._parent_table._move_current(row_delta=0, col_delta=1)  # noqa: SLF001
        elif hint == QStyledItemDelegate.EndEditHint.EditPreviousItem:
            self._parent_table._move_current(row_delta=0, col_delta=-1)  # noqa: SLF001

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        super().paintEvent(event)
        self._parent_table._paint_fill_overlay(  # noqa: SLF001
            self, self._parent_table.frozen_fill_handle_rect()
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._parent_table._nav_anchor = None  # noqa: SLF001
        self._parent_table.clear_header_focus()
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            handle = self._parent_table.frozen_fill_handle_rect().adjusted(-3, -3, 3, 3)
            if handle.isValid() and handle.contains(pos):
                bounds = self._parent_table._selection_bounds()  # noqa: SLF001
                if bounds is not None:
                    self._parent_table._fill_dragging = True  # noqa: SLF001
                    self._parent_table._fill_source_bounds = bounds  # noqa: SLF001
                    self._parent_table._fill_target_row = bounds[1]  # noqa: SLF001
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        pos = event.position().toPoint()
        if (
            self._parent_table._fill_dragging  # noqa: SLF001
            and self._parent_table._fill_source_bounds is not None  # noqa: SLF001
        ):
            idx = self.indexAt(pos)
            if idx.isValid():
                self._parent_table._fill_target_row = idx.row()  # noqa: SLF001
                self.viewport().update()
                self._parent_table.viewport().update()
            event.accept()
            return

        handle = self._parent_table.frozen_fill_handle_rect().adjusted(-3, -3, 3, 3)
        if handle.isValid() and handle.contains(pos):
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.viewport().unsetCursor()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if (
            self._parent_table._fill_dragging  # noqa: SLF001
            and event.button() == Qt.MouseButton.LeftButton
        ):
            self._parent_table.mouseReleaseEvent(event)
            self.viewport().update()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            handle = self._parent_table.frozen_fill_handle_rect().adjusted(-3, -3, 3, 3)
            if handle.isValid() and handle.contains(pos):
                self._parent_table.auto_fill_down_from_selection(
                    copy_only=_is_copy_fill_modifier(event.modifiers())
                )
                event.accept()
                return
        super().mouseDoubleClickEvent(event)


class SpreadsheetTableView(QTableView):
    """Calc-like QTableView with keyboard nav, TSV clipboard, fill handle, and frozen columns."""

    filter_requested = Signal(int)
    sort_requested = Signal(int)
    sort_direction_requested = Signal(int, bool)
    mojibake_requested = Signal(int)
    date_format_requested = Signal(int)
    column_type_requested = Signal(int)
    collapse_overlong_requested = Signal(int, int)
    merge_newline_row_requested = Signal(int, int)
    current_cell_changed = Signal(int, int)
    header_cell_changed = Signal(int)
    header_renamed = Signal()
    autofilter_toggled = Signal(bool)

    _FILL_HANDLE_SIZE: int = 6

    def __init__(
        self,
        engine: CsvEngine | None = None,
        parent: QWidget | None = None,
        task_runner: TaskRunnerCallback | None = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._task_runner = task_runner
        self._frozen_column_count: int = 0
        self._hidden_columns: set[int] = set()
        self._hidden_col_ids: set[str] = set()
        self._syncing_scroll: bool = False
        self._syncing_resize: bool = False
        self._fill_dragging: bool = False
        self._fill_source_bounds: tuple[int, int, int, int] | None = None
        self._fill_target_row: int = -1
        self._pending_commit_row_delta: int = 1
        self._nav_anchor: tuple[int, int] | None = None
        self._last_duplicate_dir: str = "right"
        self._last_move_dir: str = "right"
        self._last_delete_cell_dir: str = "up"
        self._last_main_handle_rect: QRect = QRect()
        self._last_frozen_handle_rect: QRect = QRect()
        self._autofilter_enabled: bool = True
        self._has_header_mode: bool = True
        self._header_focus_col: int = -1
        self._header_sel_anchor: int = -1
        self._header_sel_range: tuple[int, int] | None = None
        self._in_update_geometries: bool = False
        self._suppress_clear_header_on_current: bool = False
        self._connected_model: Any = None
        self._connected_sel_model: Any = None

        # Custom horizontal header with clickable Autofilter buttons + click-to-sort
        self._main_header = _FilterableHeaderView(self)
        self.setHorizontalHeader(self._main_header)
        self._main_header.filter_clicked.connect(self.filter_requested)
        self._main_header.sort_clicked.connect(self.sort_requested)

        # Fast vertical header avoiding O(cols) highlight scans on wide (200+ col) tables
        self._fast_vheader = _FastVerticalHeaderView(self)
        self.setVerticalHeader(self._fast_vheader)

        self._configure_performance_defaults(self)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
            | QAbstractItemView.EditTrigger.AnyKeyPressed
        )
        self.setTabKeyNavigation(False)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.viewport().setMouseTracking(True)

        self._manual_cell_commit_interceptor: (
            Callable[[int, int, str, str], bool] | None
        ) = None
        self._delegate = _SpreadsheetItemDelegate(self)
        self.setItemDelegate(self._delegate)

        # Context menus for table cells, horizontal (column), and vertical (row) headers
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._on_cell_context_menu)

        hheader = self.horizontalHeader()
        hheader.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        hheader.customContextMenuRequested.connect(self._on_column_header_context_menu)
        hheader.sectionResized.connect(self._on_main_section_resized)

        vheader = self.verticalHeader()
        vheader.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        vheader.customContextMenuRequested.connect(self._on_row_header_context_menu)
        vheader.sectionResized.connect(self._on_vertical_header_resized)

        # Frozen-column overlay view (standard Qt frozen-column pattern)
        self._frozen_view = _FrozenOverlayTableView(self)
        self._configure_frozen_view()

        # Pinned, editable header row bar directly below the A/B/C letter header
        self._header_row_corner = HeaderRowCornerBadge(self)
        self._header_row_corner.clicked.connect(self.select_entire_header_row)
        self._header_row_corner.context_menu_requested.connect(self._show_header_row_corner_menu)

        self._header_row_bar = PinnedHeaderRowBar(
            self, self._main_header, is_frozen=False, parent=self
        )
        self._header_row_bar.filter_clicked.connect(self.filter_requested)
        self._header_row_bar.cell_clicked.connect(self._on_header_cell_clicked)
        self._header_row_bar.cell_double_clicked.connect(self._on_header_cell_double_clicked)
        self._header_row_bar.context_menu_requested.connect(self._show_column_header_menu)
        self._header_row_bar.edit_committed.connect(self._on_header_edit_committed)
        self._header_row_bar.edit_cancelled.connect(self._on_header_edit_cancelled)
        self._header_row_bar.stackUnder(self._frozen_view)

        self._frozen_header_row_bar = PinnedHeaderRowBar(
            self, self._frozen_header, is_frozen=True, parent=self._frozen_view
        )
        self._frozen_header_row_bar.filter_clicked.connect(self.filter_requested)
        self._frozen_header_row_bar.cell_clicked.connect(self._on_header_cell_clicked)
        self._frozen_header_row_bar.cell_double_clicked.connect(
            self._on_header_cell_double_clicked
        )
        self._frozen_header_row_bar.context_menu_requested.connect(self._show_column_header_menu)
        self._frozen_header_row_bar.edit_committed.connect(self._on_header_edit_committed)
        self._frozen_header_row_bar.edit_cancelled.connect(self._on_header_edit_cancelled)
        self._frozen_header_row_bar.raise_()

        self.horizontalScrollBar().valueChanged.connect(self._on_horizontal_scroll_changed)

    # ------------------------------------------------------------------
    # Configuration & Properties
    # ------------------------------------------------------------------

    def set_manual_cell_commit_interceptor(
        self, callback: Callable[[int, int, str, str], bool] | None
    ) -> None:
        """Install a hook called on manual inline cell commit; returning False discards commit."""
        self._manual_cell_commit_interceptor = callback

    @staticmethod
    def _configure_performance_defaults(view: QTableView) -> None:
        """Apply strict 10M-row Qt settings (fixed row height, no ResizeToContents)."""
        view.setWordWrap(False)
        view.setAlternatingRowColors(True)

        vheader = view.verticalHeader()
        vheader.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        vheader.setMinimumSectionSize(ROW_HEIGHT_PX)
        vheader.setDefaultSectionSize(ROW_HEIGHT_PX)

        hheader = view.horizontalHeader()
        hheader.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hheader.setDefaultSectionSize(140)
        hheader.setStretchLastSection(False)

    def _configure_frozen_view(self) -> None:
        fv = self._frozen_view
        self._frozen_header = _FilterableHeaderView(fv)
        fv.setHorizontalHeader(self._frozen_header)
        self._frozen_header.filter_clicked.connect(self.filter_requested)
        self._frozen_header.sort_clicked.connect(self.sort_requested)
        self._configure_performance_defaults(fv)
        fv.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        fv.verticalHeader().hide()
        fv.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        fv.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        fv.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        fv.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        fv.setFrameStyle(QFrame.Shape.NoFrame)
        fv.setStyleSheet(
            "QTableView { border: none; border-right: 2px solid #888888; }"
        )
        fv.setEditTriggers(self.editTriggers())
        self._frozen_delegate = _SpreadsheetItemDelegate(self)
        fv.setItemDelegate(self._frozen_delegate)

        fv.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        fv.customContextMenuRequested.connect(self._on_frozen_cell_context_menu)

        fh = fv.horizontalHeader()
        fh.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        fh.customContextMenuRequested.connect(self._on_frozen_header_context_menu)
        fh.sectionResized.connect(self._on_frozen_section_resized)

        # Bidirectional vertical scrollbar sync
        self.verticalScrollBar().valueChanged.connect(self._sync_frozen_vscroll)
        fv.verticalScrollBar().valueChanged.connect(self._sync_main_vscroll)

        self.viewport().stackUnder(fv)
        fv.hide()

    @property
    def frozen_view(self) -> QTableView:
        return self._frozen_view

    @property
    def header_row_bar(self) -> PinnedHeaderRowBar:
        return self._header_row_bar

    @property
    def frozen_header_row_bar(self) -> PinnedHeaderRowBar:
        return self._frozen_header_row_bar

    @property
    def header_row_corner(self) -> HeaderRowCornerBadge:
        return self._header_row_corner

    @property
    def autofilter_enabled(self) -> bool:
        return self._autofilter_enabled

    def set_autofilter_enabled(self, enabled: bool) -> None:
        flag = bool(enabled)
        if self._autofilter_enabled == flag:
            return
        self._autofilter_enabled = flag
        self._update_header_bars()
        self.autofilter_toggled.emit(flag)

    @property
    def has_header_mode(self) -> bool:
        return self._has_header_mode

    def set_has_header_mode(self, has_header: bool) -> None:
        flag = bool(has_header)
        if self._has_header_mode != flag:
            self._has_header_mode = flag
            self._update_header_bars()

    @property
    def header_focus_col(self) -> int:
        return self._header_focus_col

    def is_header_focused(self) -> bool:
        return self._header_focus_col >= 0

    def header_selection_range(self) -> tuple[int, int] | None:
        return self._header_sel_range

    def is_header_col_selected(self, col_idx: int) -> bool:
        if self._header_sel_range is not None:
            left, right = self._header_sel_range
            return left <= col_idx <= right
        return self._header_focus_col >= 0 and self._header_focus_col == col_idx

    def _update_header_bars(self) -> None:
        self._header_row_bar.update()
        self._frozen_header_row_bar.update()
        self._header_row_corner.update()
        self._main_header.viewport().update()
        self._frozen_header.viewport().update()

    def _cancel_active_header_editors(self) -> None:
        if self._header_row_bar.is_editing:
            self._header_row_bar.cancel_edit()
        if self._frozen_header_row_bar.is_editing:
            self._frozen_header_row_bar.cancel_edit()

    def _commit_active_header_editors(self) -> None:
        if self._header_row_bar.is_editing:
            self._header_row_bar.commit_edit("stay")
        if self._frozen_header_row_bar.is_editing:
            self._frozen_header_row_bar.commit_edit("stay")

    def commit_active_editor(self) -> bool:
        """Commit any open inline header or cell editor before saving or closing."""
        committed = False
        if self._header_row_bar.is_editing or self._frozen_header_row_bar.is_editing:
            self._commit_active_header_editors()
            committed = True
        for view, delegate in (
            (self, self._delegate),
            (self._frozen_view, self._frozen_delegate),
        ):
            if view.state() == QAbstractItemView.State.EditingState:
                ed = delegate.active_editor
                if ed is not None:
                    delegate.commitData.emit(ed)
                    delegate.closeEditor.emit(ed, QStyledItemDelegate.EndEditHint.NoHint)
                    committed = True
        return committed

    def _ensure_header_col_visible(self, col_idx: int) -> None:
        model = self.model()
        if model is None or col_idx < 0 or col_idx >= model.columnCount():
            return
        if col_idx < self._frozen_column_count and self._frozen_view.isVisible():
            return
        if model.rowCount() > 0:
            cur = self.currentIndex()
            vis_row = cur.row() if cur.isValid() else 0
            super().scrollTo(model.index(vis_row, col_idx))

    def focus_header_cell(
        self,
        col_idx: int,
        *,
        extend_selection: bool = False,
        keep_data_selection: bool = False,
    ) -> bool:
        """Focus a cell in the pinned header row (updating selection and FormulaBar)."""
        data_cols = self._data_col_count()
        if data_cols <= 0 or not (0 <= col_idx < data_cols):
            return False
        if self.isColumnHidden(col_idx):
            return False

        self._commit_active_header_editors()
        if extend_selection and self._header_sel_anchor >= 0:
            left = min(self._header_sel_anchor, col_idx)
            right = max(self._header_sel_anchor, col_idx)
            self._header_sel_range = (left, right)
        elif not keep_data_selection:
            self._header_sel_anchor = col_idx
            self._header_sel_range = (col_idx, col_idx)
        else:
            bounds = self._selection_bounds()
            if bounds is not None:
                left = min(bounds[2], data_cols - 1)
                right = min(bounds[3], data_cols - 1)
                self._header_sel_anchor = left
                self._header_sel_range = (left, right)
            else:
                self._header_sel_anchor = col_idx
                self._header_sel_range = (col_idx, col_idx)

        self._header_focus_col = col_idx
        if not keep_data_selection:
            sel_model = self.selectionModel()
            if sel_model is not None:
                sel_model.clearSelection()

        self._ensure_header_col_visible(col_idx)
        self.setFocus(Qt.FocusReason.OtherFocusReason)
        self._update_header_bars()
        self.header_cell_changed.emit(col_idx)
        return True

    def clear_header_focus(self, *, emit_signal: bool = True) -> None:
        """Exit pinned header-row focus/selection when focus returns to data cells."""
        had_state = (
            self._header_focus_col >= 0
            or self._header_sel_range is not None
            or self._header_row_bar.is_editing
            or self._frozen_header_row_bar.is_editing
        )
        if not had_state:
            return
        self._commit_active_header_editors()
        self._header_focus_col = -1
        self._header_sel_anchor = -1
        self._header_sel_range = None
        self._update_header_bars()
        if emit_signal:
            self.header_cell_changed.emit(-1)

    def select_entire_header_row(self) -> None:
        """Select all real columns in the pinned header row."""
        data_cols = self._data_col_count()
        if data_cols <= 0:
            return
        first_vis = next((c for c in range(data_cols) if not self.isColumnHidden(c)), -1)
        last_vis = next(
            (c for c in range(data_cols - 1, -1, -1) if not self.isColumnHidden(c)), -1
        )
        if first_vis < 0 or last_vis < 0:
            return
        self._commit_active_header_editors()
        sel_model = self.selectionModel()
        if sel_model is not None:
            sel_model.clearSelection()
        self._header_focus_col = first_vis
        self._header_sel_anchor = first_vis
        self._header_sel_range = (first_vis, last_vis)
        self.setFocus(Qt.FocusReason.OtherFocusReason)
        self._update_header_bars()
        self.header_cell_changed.emit(first_vis)

    def _bar_for_col(self, col_idx: int) -> PinnedHeaderRowBar:
        if (
            self._frozen_column_count > 0
            and self._frozen_view.isVisible()
            and col_idx < self._frozen_column_count
        ):
            return self._frozen_header_row_bar
        return self._header_row_bar

    def start_header_edit(
        self, col_idx: int | None = None, initial_text: str | None = None
    ) -> bool:
        """Open inline header editing for `col_idx` (or the focused header cell)."""
        if self._is_read_only():
            return False
        target_col = self._header_focus_col if col_idx is None else col_idx
        data_cols = self._data_col_count()
        if not (0 <= target_col < data_cols) or self.isColumnHidden(target_col):
            return False
        if self._header_focus_col != target_col:
            self.focus_header_cell(target_col)
        self._ensure_header_col_visible(target_col)
        bar = self._bar_for_col(target_col)
        return bar.start_edit(target_col, initial_text=initial_text)

    def commit_header_rename(self, col_idx: int, new_name: str) -> bool:
        """Atomically rename column `col_idx` and emit `header_renamed` when changed."""
        vmodel = self._get_virtual_model()
        if vmodel is None or self._is_read_only():
            return False
        changed = vmodel.rename_column(col_idx, new_name)
        if changed:
            self._has_header_mode = True
            self._update_header_bars()
            self.header_renamed.emit()
            if self._header_focus_col == col_idx:
                self.header_cell_changed.emit(col_idx)
        return changed

    def clear_selected_header_cells(self) -> bool:
        """Clear selected header cell names to `""` in a single atomic undo step."""
        vmodel = self._get_virtual_model()
        if vmodel is None or vmodel.snapshot is None or self._is_read_only():
            return False
        if self._header_sel_range is not None:
            left, right = self._header_sel_range
        elif self._header_focus_col >= 0:
            left = right = self._header_focus_col
        else:
            return False
        data_cols = vmodel.data_col_count
        renames = {
            c: ""
            for c in range(max(0, left), min(data_cols, right + 1))
            if not self.isColumnHidden(c)
        }
        if not renames:
            return False
        changed = vmodel.rename_columns(renames)
        if changed:
            self._has_header_mode = True
            self._update_header_bars()
            self.header_renamed.emit()
            if self._header_focus_col >= 0:
                self.header_cell_changed.emit(self._header_focus_col)
        return changed

    def _on_header_cell_clicked(self, col_idx: int, modifiers: object) -> None:
        data_cols = self._data_col_count()
        if not (0 <= col_idx < data_cols):
            return
        extend = isinstance(modifiers, Qt.KeyboardModifier) and bool(
            modifiers & Qt.KeyboardModifier.ShiftModifier
        )
        self.focus_header_cell(col_idx, extend_selection=extend)

    def _on_header_cell_double_clicked(self, col_idx: int) -> None:
        self.start_header_edit(col_idx)

    def _on_header_edit_committed(self, col_idx: int, new_text: str, nav_action: str) -> None:
        self.commit_header_rename(col_idx, new_text)
        data_cols = self._data_col_count()
        if nav_action == "down":
            self._exit_header_to_data(0, col_idx)
        elif nav_action == "right":
            nxt = self._next_visible_real_column(col_idx, 1)
            self.focus_header_cell(nxt)
        elif nav_action == "left":
            prv = self._next_visible_real_column(col_idx, -1)
            self.focus_header_cell(prv)
        elif 0 <= col_idx < data_cols and self._header_focus_col == col_idx:
            self._update_header_bars()
            self.header_cell_changed.emit(col_idx)

    def _on_header_edit_cancelled(self, col_idx: int) -> None:
        if self._header_focus_col == col_idx:
            self.setFocus(Qt.FocusReason.OtherFocusReason)
            self._update_header_bars()

    def _next_visible_real_column(self, start_col: int, step: int) -> int:
        data_cols = self._data_col_count()
        if data_cols <= 0:
            return start_col
        col = start_col + step
        while 0 <= col < data_cols:
            if not self.isColumnHidden(col):
                return col
            col += step
        return max(0, min(data_cols - 1, start_col))

    def _exit_header_to_data(self, target_row: int, target_col: int) -> None:
        model = self.model()
        if model is None or model.rowCount() <= 0 or model.columnCount() <= 0:
            return
        row = max(0, min(model.rowCount() - 1, target_row))
        col = max(0, min(model.columnCount() - 1, target_col))
        self.clear_header_focus(emit_signal=False)
        idx = model.index(row, col)
        self._nav_anchor = None
        self.setCurrentIndex(idx)
        self.scrollTo(idx)
        self.setFocus(Qt.FocusReason.OtherFocusReason)
        self.current_cell_changed.emit(row, col)

    def _on_horizontal_scroll_changed(self, _value: int) -> None:
        self._header_row_bar.update()
        self._header_row_bar.sync_editor_geometry()

    def _on_header_data_changed(self, orientation: Qt.Orientation, _first: int, _last: int) -> None:
        if orientation == Qt.Orientation.Horizontal:
            self._update_header_bars()
            if self._header_focus_col >= 0:
                self.header_cell_changed.emit(self._header_focus_col)

    @property
    def frozen_column_count(self) -> int:
        return self._frozen_column_count

    @property
    def hidden_columns(self) -> frozenset[int]:
        return frozenset(self._hidden_columns)

    def set_task_runner(self, task_runner: TaskRunnerCallback | None) -> None:
        self._task_runner = task_runner

    def _get_engine(self) -> CsvEngine | None:
        if self._engine is not None:
            return self._engine
        model = self.model()
        if isinstance(model, VirtualCsvTableModel):
            return model.engine
        return None

    def _get_virtual_model(self) -> VirtualCsvTableModel | None:
        model = self.model()
        return model if isinstance(model, VirtualCsvTableModel) else None

    def _data_row_count(self) -> int:
        vmodel = self._get_virtual_model()
        if vmodel is not None:
            return vmodel.data_row_count
        model = self.model()
        return model.rowCount() if model is not None else 0

    def _data_col_count(self) -> int:
        vmodel = self._get_virtual_model()
        if vmodel is not None:
            return vmodel.data_col_count
        model = self.model()
        return model.columnCount() if model is not None else 0

    def _is_phantom_row(self, row_idx: int) -> bool:
        vmodel = self._get_virtual_model()
        return vmodel is not None and vmodel.is_phantom_row(row_idx)

    def _is_phantom_col(self, col_idx: int) -> bool:
        vmodel = self._get_virtual_model()
        return vmodel is not None and vmodel.is_phantom_col(col_idx)

    def selectAll(self) -> None:  # noqa: N802
        """Select the entire real CSV table (`Ctrl+A`), excluding trailing phantom rows/cols."""
        self.clear_header_focus(emit_signal=False)
        vmodel = self._get_virtual_model()
        sel_model = self.selectionModel()
        if vmodel is None or sel_model is None:
            super().selectAll()
            return
        data_rows = vmodel.data_row_count
        data_cols = vmodel.data_col_count
        if data_rows <= 0 or data_cols <= 0:
            sel_model.clearSelection()
            return
        sel_model.select(
            QItemSelection(vmodel.index(0, 0), vmodel.index(data_rows - 1, data_cols - 1)),
            QItemSelectionModel.SelectionFlag.ClearAndSelect,
        )

    def _disconnect_model_signals(self) -> None:
        old_sel = self._connected_sel_model
        if old_sel is not None and shiboken6.isValid(old_sel):
            for sig, slot in (
                (old_sel.currentChanged, self._on_current_changed),
                (old_sel.selectionChanged, self._on_any_selection_changed),
            ):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        self._connected_sel_model = None

        old_model = self._connected_model
        if old_model is not None and shiboken6.isValid(old_model):
            for sig, slot in (
                (old_model.modelReset, self._on_model_structure_changed),
                (old_model.columnsInserted, self._on_model_structure_changed),
                (old_model.columnsRemoved, self._on_model_structure_changed),
                (old_model.headerDataChanged, self._on_header_data_changed),
            ):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        self._connected_model = None

    def setModel(self, model: Any) -> None:  # noqa: N802
        self._disconnect_model_signals()
        super().setModel(model)
        self._frozen_view.setModel(model)
        sel_model = self.selectionModel()
        if sel_model is not None:
            self._frozen_view.setSelectionModel(sel_model)
            sel_model.currentChanged.connect(self._on_current_changed)
            sel_model.selectionChanged.connect(self._on_any_selection_changed)
            self._connected_sel_model = sel_model
        if isinstance(model, VirtualCsvTableModel) and self._engine is None:
            self._engine = model.engine
        if model is not None:
            model.modelReset.connect(self._on_model_structure_changed)
            model.columnsInserted.connect(self._on_model_structure_changed)
            model.columnsRemoved.connect(self._on_model_structure_changed)
            model.headerDataChanged.connect(self._on_header_data_changed)
            self._connected_model = model
        self._on_model_structure_changed()

    def _update_fill_handle_region(self) -> None:
        """Repaint only the old & new 6x6 fill-handle rects instead of the entire viewport."""
        bounds = self._selection_bounds()
        in_frozen = (
            bounds is not None
            and self._frozen_column_count > 0
            and self._frozen_view.isVisible()
            and bounds[3] < self._frozen_column_count
        )
        new_main = QRect() if in_frozen else self.fill_handle_rect()
        if self._last_main_handle_rect.isValid():
            self.viewport().update(self._last_main_handle_rect.adjusted(-4, -4, 4, 4))
        if new_main.isValid():
            self.viewport().update(new_main.adjusted(-4, -4, 4, 4))
        self._last_main_handle_rect = new_main

        if self._frozen_view.isVisible():
            new_frozen = self.frozen_fill_handle_rect() if in_frozen else QRect()
            if self._last_frozen_handle_rect.isValid():
                self._frozen_view.viewport().update(
                    self._last_frozen_handle_rect.adjusted(-4, -4, 4, 4)
                )
            if new_frozen.isValid():
                self._frozen_view.viewport().update(new_frozen.adjusted(-4, -4, 4, 4))
            self._last_frozen_handle_rect = new_frozen
        else:
            self._last_frozen_handle_rect = QRect()

    def _on_any_selection_changed(self, *_args: Any) -> None:
        self._update_fill_handle_region()
        if (
            not self._suppress_clear_header_on_current
            and self._header_focus_col < 0
            and self._header_sel_range is not None
        ):
            self.clear_header_focus(emit_signal=False)

    def _on_current_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        self._update_fill_handle_region()
        if not self._suppress_clear_header_on_current and (
            self._header_focus_col >= 0 or self._header_sel_range is not None
        ):
            self.clear_header_focus(emit_signal=False)
        if current.isValid():
            self.current_cell_changed.emit(current.row(), current.column())

    def selectionChanged(  # noqa: N802
        self, selected: QItemSelection, deselected: QItemSelection
    ) -> None:
        if _selection_exceeds_threshold(selected, deselected):
            # O(1) repaint: bypasses Qt C++ visualRegionForSelection() and AT-SPI/UIA
            # QAccessible::SelectionWithin 1M-cell selectedIndexes() enumeration.
            self.viewport().update()
            self.horizontalHeader().viewport().update()
            self.verticalHeader().viewport().update()
            if self._frozen_view.isVisible():
                self._frozen_view.viewport().update()
                self._frozen_view.horizontalHeader().viewport().update()
            return
        super().selectionChanged(selected, deselected)

    # ------------------------------------------------------------------
    # Calc Auto-Fill Handle (6x6 px square at bottom-right of selection)
    # ------------------------------------------------------------------

    def _selection_bounds(self) -> tuple[int, int, int, int] | None:
        ranges = self._selected_ranges()
        if not ranges:
            return None
        top = min(r.top() for r in ranges)
        bottom = max(r.bottom() for r in ranges)
        left = min(r.left() for r in ranges)
        right = max(r.right() for r in ranges)
        return (top, bottom, left, right)

    def frozen_fill_handle_rect(self) -> QRect:
        """Return the 6x6 fill-handle rect in `_frozen_view` viewport coords if in frozen cols."""
        if self._frozen_column_count <= 0 or not self._frozen_view.isVisible():
            return QRect()
        model = self.model()
        bounds = self._selection_bounds()
        if model is None or bounds is None:
            return QRect()
        top, bottom, left, right = bounds
        if top >= self._data_row_count() or left >= self._data_col_count():
            return QRect()
        if right >= self._frozen_column_count:
            return QRect()
        br_index = model.index(bottom, right)
        if not br_index.isValid():
            return QRect()
        cell_rect = self._frozen_view.visualRect(br_index)
        if not cell_rect.isValid():
            return QRect()
        sz = self._FILL_HANDLE_SIZE
        return QRect(
            cell_rect.right() - sz // 2,
            cell_rect.bottom() - sz // 2,
            sz,
            sz,
        )

    def fill_handle_rect(self) -> QRect:
        """Return the viewport rect of the 6x6 px Calc fill handle, or an empty QRect."""
        model = self.model()
        bounds = self._selection_bounds()
        if model is None or bounds is None:
            return QRect()
        top, bottom, left, right = bounds
        if top >= self._data_row_count() or left >= self._data_col_count():
            return QRect()
        if (
            self._frozen_column_count > 0
            and self._frozen_view.isVisible()
            and right < self._frozen_column_count
        ):
            return self.frozen_fill_handle_rect()
        br_index = model.index(bottom, right)
        if not br_index.isValid():
            return QRect()
        cell_rect = self.visualRect(br_index)
        if not cell_rect.isValid():
            return QRect()
        sz = self._FILL_HANDLE_SIZE
        return QRect(
            cell_rect.right() - sz // 2,
            cell_rect.bottom() - sz // 2,
            sz,
            sz,
        )

    def _paint_fill_overlay(self, target_view: QTableView, handle: QRect) -> None:
        has_drag = (
            self._fill_dragging
            and self._fill_source_bounds is not None
            and self._fill_target_row >= 0
        )
        if not handle.isValid() and not has_drag:
            return
        painter = QPainter(target_view.viewport())
        painter.save()
        if has_drag and self._fill_source_bounds is not None:
            model = self.model()
            if model is not None:
                s_top, s_bot, s_left, s_right = self._fill_source_bounds
                p_top = min(s_top, self._fill_target_row)
                p_bot = max(s_bot, self._fill_target_row)
                tl = target_view.visualRect(model.index(p_top, s_left))
                br = target_view.visualRect(model.index(p_bot, s_right))
                if tl.isValid() and br.isValid():
                    pen = QPen(QColor("#1976D2"), 2, Qt.PenStyle.DashLine)
                    painter.setPen(pen)
                    painter.drawRect(tl.united(br).adjusted(0, 0, -1, -1))
        if handle.isValid():
            painter.fillRect(handle, QColor("#1976D2"))
            painter.setPen(QColor("#FFFFFF"))
            painter.drawRect(handle)
        painter.restore()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        super().paintEvent(event)
        bounds = self._selection_bounds()
        in_frozen = (
            bounds is not None
            and self._frozen_column_count > 0
            and self._frozen_view.isVisible()
            and bounds[3] < self._frozen_column_count
        )
        main_handle = QRect() if in_frozen else self.fill_handle_rect()
        self._paint_fill_overlay(self, main_handle)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._nav_anchor = None
        self.clear_header_focus()
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            handle = self.fill_handle_rect().adjusted(-3, -3, 3, 3)
            if handle.isValid() and handle.contains(pos):
                bounds = self._selection_bounds()
                if bounds is not None:
                    self._fill_dragging = True
                    self._fill_source_bounds = bounds
                    self._fill_target_row = bounds[1]
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        pos = event.position().toPoint()
        if self._fill_dragging and self._fill_source_bounds is not None:
            idx = self.indexAt(pos)
            if idx.isValid():
                self._fill_target_row = idx.row()
                self.viewport().update()
            event.accept()
            return

        handle = self.fill_handle_rect().adjusted(-3, -3, 3, 3)
        if handle.isValid() and handle.contains(pos):
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.viewport().unsetCursor()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._fill_dragging and event.button() == Qt.MouseButton.LeftButton:
            is_ctrl = _is_copy_fill_modifier(event.modifiers())
            bounds = self._fill_source_bounds
            target_row = self._fill_target_row
            self._fill_dragging = False
            self._fill_source_bounds = None
            self._fill_target_row = -1
            self.viewport().update()
            if bounds is not None and target_row >= 0:
                s_top, s_bot, s_left, s_right = bounds
                if target_row > s_bot:
                    self._run_auto_fill(
                        source_rows=slice(s_top, s_bot + 1),
                        target_rows=slice(s_top, target_row + 1),
                        left_col=s_left,
                        right_col=s_right,
                        copy_only=is_ctrl,
                    )
                elif target_row < s_top:
                    self._run_auto_fill(
                        source_rows=slice(s_top, s_bot + 1),
                        target_rows=slice(target_row, s_bot + 1),
                        left_col=s_left,
                        right_col=s_right,
                        copy_only=is_ctrl,
                    )
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            handle = self.fill_handle_rect().adjusted(-3, -3, 3, 3)
            if handle.isValid() and handle.contains(pos):
                self.auto_fill_down_from_selection(
                    copy_only=_is_copy_fill_modifier(event.modifiers())
                )
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    @staticmethod
    def _scan_adjacent_fill_end(
        engine: CsvEngine,
        snap: TableSnapshot,
        s_bot: int,
        adj_col_indices: Sequence[int],
        *,
        cancel: CancelToken | None = None,
        progress: Callable[[int, str], None] | None = None,
    ) -> int:
        """Scan adjacent columns downward from `s_bot + 1` until the first empty cell."""
        total = snap.visible_rows
        for adj_idx in adj_col_indices:
            adj_cid = snap.columns[adj_idx].col_id
            cur = s_bot + 1
            found_end = s_bot
            while cur < total:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                take = min(4_096, total - cur)
                vals = engine.fetch_page(cur, take, col_ids=[adj_cid]).get(adj_cid, [])
                hit_empty = False
                for offset, v in enumerate(vals):
                    if v is None or (isinstance(v, str) and v == ""):
                        hit_empty = True
                        break
                    found_end = cur + offset
                if hit_empty or not vals:
                    break
                cur += len(vals)
                if progress is not None:
                    pct = min(45, int(((cur - s_bot) * 45) // max(total - s_bot, 1)))
                    progress(pct, t("table.autofill_title"))
            if found_end > s_bot:
                return found_end
        return s_bot

    def auto_fill_down_from_selection(self, copy_only: bool = False) -> bool:
        """Double-click fill handle: fill down to end of contiguous adjacent column data."""
        if self._is_read_only():
            return False
        engine = self._get_engine()
        model = self._get_virtual_model()
        bounds = self._selection_bounds()
        if engine is None or model is None or model.snapshot is None or bounds is None:
            return False

        snap = model.snapshot
        s_top, s_bot, s_left, s_right = bounds
        if s_bot >= snap.visible_rows - 1 or s_left >= len(snap.columns):
            return False

        # Candidate adjacent visible columns: left first, then right (Calc/Excel convention)
        adj_col_indices: list[int] = []
        left_cand = next(
            (c for c in range(s_left - 1, -1, -1) if not self.isColumnHidden(c)), None
        )
        if left_cand is not None:
            adj_col_indices.append(left_cand)
        right_cand = next(
            (c for c in range(s_right + 1, len(snap.columns)) if not self.isColumnHidden(c)),
            None,
        )
        if right_cand is not None:
            adj_col_indices.append(right_cand)
        if not adj_col_indices:
            return False

        col_ids = [
            snap.columns[c].col_id
            for c in range(max(0, s_left), min(len(snap.columns), s_right + 1))
            if not self.isColumnHidden(c)
        ]
        if not col_ids:
            return False

        if snap.visible_rows > 100_000 and self._task_runner is not None:
            # Avoid blocking main thread and never blindly fill to EOF on large tables
            def _bg_scan_and_fill(
                cancel: CancelToken, progress: Callable[[int, str], None]
            ) -> TableSnapshot:
                found_end = self._scan_adjacent_fill_end(
                    engine,
                    snap,
                    s_bot,
                    adj_col_indices,
                    cancel=cancel,
                    progress=progress,
                )
                if found_end <= s_bot:
                    return snap
                return engine.auto_fill(
                    source_rows=slice(s_top, s_bot + 1),
                    target_rows=slice(s_top, found_end + 1),
                    col_ids=col_ids,
                    cancel=cancel,
                    progress=progress,
                    copy_only=copy_only,
                )

            self._execute_engine_op(
                title=t("table.autofill_title"),
                message=t("table.autofill_title"),
                estimated_cells=max(1, (snap.visible_rows - s_top) * len(col_ids)),
                fn=_bg_scan_and_fill,
            )
            return True

        target_end = self._scan_adjacent_fill_end(engine, snap, s_bot, adj_col_indices)
        if target_end <= s_bot:
            return False

        self._run_auto_fill(
            source_rows=slice(s_top, s_bot + 1),
            target_rows=slice(s_top, target_end + 1),
            left_col=s_left,
            right_col=s_right,
            copy_only=copy_only,
        )
        return True

    def _run_auto_fill(
        self,
        source_rows: slice,
        target_rows: slice,
        left_col: int,
        right_col: int,
        copy_only: bool = False,
    ) -> None:
        if self._is_read_only():
            return
        engine = self._get_engine()
        model = self._get_virtual_model()
        if engine is None or model is None or model.snapshot is None:
            return
        snap = model.snapshot
        col_ids = [
            snap.columns[c].col_id
            for c in range(max(0, left_col), min(len(snap.columns), right_col + 1))
            if not self.isColumnHidden(c)
        ]
        if not col_ids:
            return
        est_cells = (target_rows.stop - target_rows.start) * len(col_ids)
        self._execute_engine_op(
            title=t("table.autofill_title"),
            message=t("table.autofill_msg", count=est_cells),
            estimated_cells=est_cells,
            fn=lambda cancel, progress: engine.auto_fill(
                source_rows,
                target_rows,
                col_ids,
                cancel=cancel,
                progress=progress,
                copy_only=copy_only,
            ),
        )

    # ------------------------------------------------------------------
    # Frozen Columns & Column Visibility
    # ------------------------------------------------------------------

    def freeze_columns(self, count: int) -> None:
        """Freeze the first `count` real data columns on the left using the overlay view."""
        data_cols = self._data_col_count()
        clamped = max(0, min(count, data_cols))
        self._frozen_column_count = clamped
        self._sync_frozen_columns()

    def unfreeze_columns(self) -> None:
        """Remove column freeze and hide the overlay view."""
        self.freeze_columns(0)

    def hide_column(self, col_idx: int) -> None:
        """Hide column `col_idx` in both main and frozen views (tracked stably by `col_id`)."""
        model = self.model()
        if model is None or not (0 <= col_idx < self._data_col_count()):
            return
        vmodel = self._get_virtual_model()
        if vmodel is not None:
            cid = vmodel.col_id_at(col_idx)
            if cid is not None:
                self._hidden_col_ids.add(cid)
        self._hidden_columns.add(col_idx)
        self.setColumnHidden(col_idx, True)
        self._sync_frozen_columns()

    def show_all_columns(self) -> None:
        """Unhide all previously hidden columns."""
        model = self.model()
        self._hidden_col_ids.clear()
        if model is None:
            self._hidden_columns.clear()
            return
        for col_idx in list(self._hidden_columns):
            if 0 <= col_idx < model.columnCount():
                self.setColumnHidden(col_idx, False)
        self._hidden_columns.clear()
        self._sync_frozen_columns()

    def _on_model_structure_changed(self, *_args: Any) -> None:
        data_cols = self._data_col_count()
        vmodel = self._get_virtual_model()
        if vmodel is not None and vmodel.snapshot is not None:
            if self._hidden_col_ids:
                self._hidden_columns = {
                    idx
                    for idx, col in enumerate(vmodel.snapshot.columns)
                    if col.col_id in self._hidden_col_ids
                }
            else:
                self._hidden_columns.clear()
        else:
            self._hidden_columns = {c for c in self._hidden_columns if 0 <= c < data_cols}
        if self._frozen_column_count > data_cols:
            self._frozen_column_count = data_cols
        if self._header_focus_col >= data_cols:
            self._header_focus_col = data_cols - 1 if data_cols > 0 else -1
            self._header_sel_anchor = self._header_focus_col
            self._header_sel_range = (
                (self._header_focus_col, self._header_focus_col)
                if self._header_focus_col >= 0
                else None
            )
        elif self._header_sel_range is not None:
            if data_cols <= 0 or self._header_sel_range[0] >= data_cols:
                self._header_sel_range = None
                self._header_sel_anchor = -1
            elif self._header_sel_range[1] >= data_cols:
                self._header_sel_range = (self._header_sel_range[0], data_cols - 1)
        # Disable expensive per-row selection highlight scanning in vertical header on wide tables
        self._fast_vheader.setHighlightSections(data_cols <= 64)
        self._fast_vheader.updateGeometry()
        self.updateGeometries()
        self._fast_vheader.viewport().update()
        self._sync_frozen_columns()
        self._sync_model_viewport_window()
        self._update_header_bars()

    def updateGeometries(self) -> None:  # noqa: N802
        if self._in_update_geometries or not shiboken6.isValid(self):
            return
        bar = getattr(self, "_header_row_bar", None)
        corner = getattr(self, "_header_row_corner", None)
        if (
            bar is None
            or corner is None
            or not shiboken6.isValid(bar)
            or not shiboken6.isValid(corner)
        ):
            super().updateGeometries()
            return
        self._in_update_geometries = True
        try:
            super().updateGeometries()
            fw = self.frameWidth()
            vh = self.verticalHeader()
            hh = self.horizontalHeader()
            vh_w = vh.width() if (vh is not None and vh.isVisible()) else 0
            hh_h = hh.height() if (hh is not None and hh.isVisible()) else 0
            self.setViewportMargins(vh_w, hh_h + HEADER_ROW_HEIGHT_PX, 0, 0)
            vp_geo = self.viewport().geometry()
            if vh is not None and vh.isVisible():
                vh.setGeometry(fw, fw + hh_h + HEADER_ROW_HEIGHT_PX, vh_w, vp_geo.height())
                corner.setGeometry(fw, fw + hh_h, vh_w, HEADER_ROW_HEIGHT_PX)
                corner.show()
                corner.raise_()
            else:
                corner.hide()
            bar.setGeometry(fw + vh_w, fw + hh_h, vp_geo.width(), HEADER_ROW_HEIGHT_PX)
            bar.show()
            if shiboken6.isValid(self._frozen_view) and self._frozen_view.isVisible():
                bar.stackUnder(self._frozen_view)
            else:
                bar.raise_()
            bar.sync_editor_geometry()
            self.update_frozen_table_geometry()
        finally:
            self._in_update_geometries = False

    def _sync_model_viewport_window(self) -> None:
        """Report visible row & column ranges (+ frozen cols) to VirtualCsvTableModel."""
        vmodel = self._get_virtual_model()
        if vmodel is None or vmodel.snapshot is None:
            return
        data_rows = vmodel.data_row_count
        data_cols = vmodel.data_col_count
        if data_rows <= 0 or data_cols <= 0:
            return

        vp = self.viewport()
        vp_h = vp.height()
        vp_w = vp.width()

        first_row = self.rowAt(0) if vp_h > 0 else -1
        if first_row < 0:
            first_row = max(0, self.verticalScrollBar().value() // ROW_HEIGHT_PX)
        first_row = min(first_row, data_rows - 1)

        last_row = self.rowAt(max(0, vp_h - 1)) if vp_h > 0 else -1
        if last_row < 0:
            est_vis_rows = max(1, (vp_h if vp_h > 0 else 600) // ROW_HEIGHT_PX + 2)
            last_row = min(data_rows - 1, first_row + est_vis_rows)
        else:
            last_row = min(data_rows - 1, max(first_row, last_row))

        if vp_w > 0:
            first_col = self.columnAt(0)
            if first_col < 0:
                first_col = 0
            last_col = self.columnAt(max(0, vp_w - 1))
            if last_col < 0:
                est_vis_cols = max(1, vp_w // 140 + 1)
                last_col = min(data_cols - 1, first_col + est_vis_cols)
        else:
            first_col = 0
            est_w = self.width() if self.width() > 0 else 1200
            last_col = min(data_cols - 1, max(0, est_w // 140 + 1))

        first_col = max(0, min(first_col, data_cols - 1))
        last_col = max(first_col, min(last_col, data_cols - 1))
        vmodel.set_viewport_window(
            first_row,
            last_row,
            first_col,
            last_col,
            frozen_cols=self._frozen_column_count,
        )

    def _sync_frozen_columns(self) -> None:
        model = self.model()
        col_count = model.columnCount() if model is not None else 0
        fv = self._frozen_view

        prev_sync = self._syncing_resize
        self._syncing_resize = True
        try:
            for c in range(col_count):
                is_hidden = c in self._hidden_columns
                self.setColumnHidden(c, is_hidden)
                if not is_hidden and self.columnWidth(c) <= 0:
                    self.setColumnWidth(c, 140)
                if self._frozen_column_count > 0:
                    fv.setColumnHidden(c, is_hidden or c >= self._frozen_column_count)
                    if c < self._frozen_column_count and not is_hidden:
                        fv.setColumnWidth(c, self.columnWidth(c))
        finally:
            self._syncing_resize = prev_sync

        if self._frozen_column_count <= 0 or col_count <= 0:
            fv.hide()
            self._sync_model_viewport_window()
            return

        fv.verticalScrollBar().setValue(self.verticalScrollBar().value())
        fv.show()
        self.update_frozen_table_geometry()
        self._sync_model_viewport_window()

    def update_frozen_table_geometry(self) -> None:
        """Position and size the frozen-column overlay to align exactly with the main grid."""
        if self._frozen_column_count <= 0 or not self._frozen_view.isVisible():
            return
        model = self.model()
        col_count = model.columnCount() if model is not None else 0
        frozen_width = sum(
            self.columnWidth(c)
            for c in range(min(self._frozen_column_count, col_count))
            if c not in self._hidden_columns
        )
        if frozen_width <= 0:
            self._frozen_view.hide()
            return

        x = self.verticalHeader().width() + self.frameWidth()
        y = self.frameWidth()
        h = self.viewport().height() + self.horizontalHeader().height() + HEADER_ROW_HEIGHT_PX
        self._frozen_view.setGeometry(x, y, frozen_width, h)
        self._frozen_view.updateGeometries()
        self._frozen_header_row_bar.setGeometry(
            0,
            self._frozen_view.horizontalHeader().height(),
            frozen_width,
            HEADER_ROW_HEIGHT_PX,
        )
        self._frozen_header_row_bar.show()
        self._frozen_header_row_bar.raise_()
        self._frozen_header_row_bar.sync_editor_geometry()
        self._frozen_header_row_bar.update()

    def _sync_frozen_vscroll(self, value: int) -> None:
        if self._syncing_scroll:
            return
        self._syncing_scroll = True
        try:
            self._frozen_view.verticalScrollBar().setValue(value)
        finally:
            self._syncing_scroll = False

    def _sync_main_vscroll(self, value: int) -> None:
        if self._syncing_scroll:
            return
        self._syncing_scroll = True
        try:
            self.verticalScrollBar().setValue(value)
        finally:
            self._syncing_scroll = False

    def _on_main_section_resized(self, logical_index: int, _old_size: int, new_size: int) -> None:
        self._header_row_bar.update()
        self._header_row_bar.sync_editor_geometry()
        if self._syncing_resize or logical_index >= self._frozen_column_count:
            return
        self._syncing_resize = True
        try:
            self._frozen_view.setColumnWidth(logical_index, new_size)
            self.update_frozen_table_geometry()
        finally:
            self._syncing_resize = False

    def _on_frozen_section_resized(self, logical_index: int, _old_size: int, new_size: int) -> None:
        self._frozen_header_row_bar.update()
        self._frozen_header_row_bar.sync_editor_geometry()
        if self._syncing_resize or logical_index >= self._frozen_column_count:
            return
        self._syncing_resize = True
        try:
            self.setColumnWidth(logical_index, new_size)
            self.update_frozen_table_geometry()
            self._header_row_bar.update()
            self._header_row_bar.sync_editor_geometry()
        finally:
            self._syncing_resize = False

    def _on_vertical_header_resized(self, *_args: Any) -> None:
        self.update_frozen_table_geometry()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        self.update_frozen_table_geometry()
        self._sync_model_viewport_window()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.update_frozen_table_geometry()
        self._sync_model_viewport_window()

    def scrollContentsBy(self, dx: int, dy: int) -> None:  # noqa: N802
        super().scrollContentsBy(dx, dy)
        if dx != 0:
            self._header_row_bar.update()
            self._header_row_bar.sync_editor_geometry()
        if dx != 0 or dy != 0:
            self._sync_model_viewport_window()

    def scrollTo(  # noqa: N802
        self,
        index: QModelIndex,
        hint: QAbstractItemView.ScrollHint = QAbstractItemView.ScrollHint.EnsureVisible,
    ) -> None:
        model = self.model()
        if index.isValid() and model is not None and index.column() < self._frozen_column_count:
            # Keep frozen columns anchored horizontally while still scrolling vertically
            col_count = model.columnCount()
            non_frozen_col = next(
                (
                    c
                    for c in range(self._frozen_column_count, col_count)
                    if not self.isColumnHidden(c)
                ),
                -1,
            )
            if non_frozen_col >= 0:
                super().scrollTo(model.index(index.row(), non_frozen_col), hint)
            elif self._frozen_view.isVisible():
                self._frozen_view.scrollTo(index, hint)
                self.verticalScrollBar().setValue(self._frozen_view.verticalScrollBar().value())
            return
        super().scrollTo(index, hint)

    # ------------------------------------------------------------------
    # Keyboard Navigation, Shortcuts & Editor Commit
    # ------------------------------------------------------------------

    def _next_visible_column(self, start_col: int, step: int) -> int:
        model = self.model()
        if model is None:
            return start_col
        col_count = model.columnCount()
        col = start_col + step
        while 0 <= col < col_count:
            if not self.isColumnHidden(col):
                return col
            col += step
        return start_col

    def _move_current(self, row_delta: int, col_delta: int) -> None:
        model = self.model()
        if model is None or model.rowCount() == 0 or model.columnCount() == 0:
            return
        cur = self.currentIndex()
        row = cur.row() if cur.isValid() else 0
        col = cur.column() if cur.isValid() else 0

        new_row = max(0, min(model.rowCount() - 1, row + row_delta))
        new_col = (
            self._next_visible_column(col, 1 if col_delta > 0 else -1)
            if col_delta != 0
            else col
        )
        target = model.index(new_row, new_col)
        self._nav_anchor = None
        self.setCurrentIndex(target)
        self.scrollTo(target)

    def closeEditor(  # noqa: N802
        self,
        editor: QWidget,
        hint: QStyledItemDelegate.EndEditHint,
    ) -> None:
        super().closeEditor(editor, hint)
        if hint == QStyledItemDelegate.EndEditHint.SubmitModelCache:
            delta = self._pending_commit_row_delta
            self._pending_commit_row_delta = 1
            self._move_current(row_delta=delta, col_delta=0)
        elif hint == QStyledItemDelegate.EndEditHint.EditNextItem:
            self._move_current(row_delta=0, col_delta=1)
        elif hint == QStyledItemDelegate.EndEditHint.EditPreviousItem:
            self._move_current(row_delta=0, col_delta=-1)

    @staticmethod
    def _is_cell_filled(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, str):
            return value != ""
        return True

    def _probe_quick_ctrl_arrow_target(
        self, start_row: int, start_col: int, dr: int, dc: int
    ) -> tuple[tuple[int, int] | None, bool | None]:
        """Resolve horizontal or short (<= 4,096 row) `Ctrl+Arrow` jumps synchronously.

        Returns `(target_or_None, stay_filled_or_None)` so callers never need a redundant
        2-row fetch when escalating a vertical jump to a background scan.
        """
        engine = self._get_engine()
        model = self._get_virtual_model()
        if engine is None or model is None or model.snapshot is None:
            return (start_row, start_col), None

        snap = model.snapshot
        n_rows = snap.visible_rows
        n_cols = len(snap.columns)
        total_rows = model.rowCount()
        total_cols = model.columnCount()
        if n_rows <= 0 or n_cols <= 0:
            return (start_row, start_col), None

        # Handle Ctrl+Arrow starting inside trailing phantom rows or phantom columns safely
        if start_col >= n_cols:
            if dc < 0:
                visible_cols = [c for c in range(n_cols) if not self.isColumnHidden(c)]
                if not visible_cols:
                    return (start_row, start_col), None
                if start_row < n_rows:
                    vis_col_ids = [snap.columns[c].col_id for c in visible_cols]
                    row_data = engine.fetch_page(start_row, 1, col_ids=vis_col_ids)
                    for c_idx, cid in reversed(list(zip(visible_cols, vis_col_ids, strict=True))):
                        vals = row_data.get(cid)
                        if vals and self._is_cell_filled(vals[0]):
                            return (start_row, c_idx), None
                return (start_row, visible_cols[0]), None
            if dc > 0:
                return (start_row, max(start_col, total_cols - 1)), None
            if dr < 0:
                return (0, start_col), None
            if dr > 0:
                return (max(start_row, total_rows - 1), start_col), None
            return (start_row, start_col), None

        if start_row >= n_rows:
            if dr < 0:
                col_id = snap.columns[start_col].col_id
                chunk_len = min(4_096, n_rows)
                chunk_start = n_rows - chunk_len
                vals = engine.fetch_page(chunk_start, chunk_len, [col_id])[col_id]
                for idx in range(len(vals) - 1, -1, -1):
                    if self._is_cell_filled(vals[idx]):
                        return (chunk_start + idx, start_col), None
                return (0, start_col), None
            if dr > 0:
                return (max(start_row, total_rows - 1), start_col), None
            if dc < 0:
                first_col = next(
                    (c for c in range(total_cols) if not self.isColumnHidden(c)), 0
                )
                return (start_row, first_col), None
            if dc > 0:
                return (start_row, max(start_col, total_cols - 1)), None
            return (start_row, start_col), None

        # Horizontal jump (Ctrl+Left / Ctrl+Right) across visible columns
        if dc != 0:
            visible_cols = [c for c in range(n_cols) if not self.isColumnHidden(c)]
            if start_col not in visible_cols:
                return (start_row, start_col), None
            pos = visible_cols.index(start_col)
            step = 1 if dc > 0 else -1
            next_pos = pos + step
            if not (0 <= next_pos < len(visible_cols)):
                return (start_row, start_col), None

            vis_col_ids = [snap.columns[c].col_id for c in visible_cols]
            row_data = engine.fetch_page(start_row, 1, col_ids=vis_col_ids)
            filled = [
                self._is_cell_filled(row_data[cid][0] if row_data.get(cid) else None)
                for cid in vis_col_ids
            ]

            if filled[pos] and filled[next_pos]:
                cur = next_pos
                while 0 <= cur + step < len(visible_cols) and filled[cur + step]:
                    cur += step
                return (start_row, visible_cols[cur]), None

            cur = next_pos
            while 0 <= cur < len(visible_cols) and not filled[cur]:
                cur += step
            if 0 <= cur < len(visible_cols):
                return (start_row, visible_cols[cur]), None
            return (start_row, visible_cols[-1 if step > 0 else 0]), None

        step = 1 if dr > 0 else -1
        next_row = start_row + step
        if not (0 <= next_row < n_rows):
            return (start_row, start_col), None

        col_id = snap.columns[start_col].col_id
        if step > 0:
            first_take = min(4_096, n_rows - start_row)
            first_vals = engine.fetch_page(start_row, first_take, [col_id])[col_id]
            if len(first_vals) < 2:
                return (start_row, start_col), None
            stay_filled = self._is_cell_filled(first_vals[0]) and self._is_cell_filled(
                first_vals[1]
            )
            for offset in range(1, len(first_vals)):
                is_f = self._is_cell_filled(first_vals[offset])
                if stay_filled and not is_f:
                    return (start_row + offset - 1, start_col), stay_filled
                if not stay_filled and is_f:
                    return (start_row + offset, start_col), stay_filled
            if start_row + len(first_vals) >= n_rows:
                return (n_rows - 1, start_col), stay_filled
            return None, stay_filled

        first_chunk_len = min(4_096, start_row + 1)
        first_start = start_row - first_chunk_len + 1
        first_vals = engine.fetch_page(first_start, first_chunk_len, [col_id])[col_id]
        if len(first_vals) < 2:
            return (start_row, start_col), None
        stay_filled = self._is_cell_filled(first_vals[-1]) and self._is_cell_filled(
            first_vals[-2]
        )
        for idx in range(len(first_vals) - 2, -1, -1):
            is_f = self._is_cell_filled(first_vals[idx])
            if stay_filled and not is_f:
                return (first_start + idx + 1, start_col), stay_filled
            if not stay_filled and is_f:
                return (first_start + idx, start_col), stay_filled
        if first_start <= 0:
            return (0, start_col), stay_filled
        return None, stay_filled

    def _try_quick_ctrl_arrow_target(
        self, start_row: int, start_col: int, dr: int, dc: int
    ) -> tuple[int, int] | None:
        """Resolve horizontal or short (<= 4,096 row) `Ctrl+Arrow` jumps synchronously."""
        hit, _stay = self._probe_quick_ctrl_arrow_target(start_row, start_col, dr, dc)
        return hit

    def _is_read_only(self) -> bool:
        model = self._get_virtual_model()
        return bool(model is not None and model.read_only)

    @staticmethod
    def _scan_ctrl_arrow_vertical(
        engine: CsvEngine,
        col_id: str,
        start_row: int,
        start_col: int,
        n_rows: int,
        step: int,
        stay_filled: bool | None = None,
        cancel: CancelToken | None = None,
        progress: Callable[[int, str], None] = noop_progress,
        skip_initial: int = 4_096,
    ) -> tuple[int, int]:
        """Pure-engine vertical `Ctrl+Arrow` scan (100% safe to run on background threads)."""
        if step > 0:
            if start_row + 1 >= n_rows:
                return start_row, start_col
            if stay_filled is None:
                pos = start_row
                total_span = max(1, n_rows - start_row)
                first_chunk = True
                while pos < n_rows:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    take = min(65_536, n_rows - pos)
                    vals = engine.fetch_page(pos, take, [col_id])[col_id]
                    if first_chunk:
                        if len(vals) < 2:
                            return start_row, start_col
                        stay_filled = SpreadsheetTableView._is_cell_filled(
                            vals[0]
                        ) and SpreadsheetTableView._is_cell_filled(vals[1])
                        start_off = 1
                        first_chunk = False
                    else:
                        start_off = 0
                    for offset in range(start_off, len(vals)):
                        is_f = SpreadsheetTableView._is_cell_filled(vals[offset])
                        if stay_filled and not is_f:
                            return pos + offset - 1, start_col
                        if not stay_filled and is_f:
                            return pos + offset, start_col
                    pos += take
                    pct = min(99, int(((pos - start_row) * 100) // total_span))
                    progress(pct, t("table.jump_end_progress", pct=pct))
                return n_rows - 1, start_col

            pos = start_row + max(1, skip_initial)
            total_span = max(1, n_rows - start_row)
            while pos < n_rows:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                take = min(65_536, n_rows - pos)
                vals = engine.fetch_page(pos, take, [col_id])[col_id]
                for offset, v in enumerate(vals):
                    is_f = SpreadsheetTableView._is_cell_filled(v)
                    if stay_filled and not is_f:
                        return pos + offset - 1, start_col
                    if not stay_filled and is_f:
                        return pos + offset, start_col
                pos += take
                pct = min(99, int(((pos - start_row) * 100) // total_span))
                progress(pct, t("table.jump_end_progress", pct=pct))
            return n_rows - 1, start_col

        if start_row <= 0:
            return start_row, start_col
        if stay_filled is None:
            pos = start_row + 1
            total_span = max(1, start_row)
            first_chunk = True
            while pos > 0:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                take = min(65_536, pos)
                chunk_start = pos - take
                vals = engine.fetch_page(chunk_start, take, [col_id])[col_id]
                if first_chunk:
                    if len(vals) < 2:
                        return start_row, start_col
                    stay_filled = SpreadsheetTableView._is_cell_filled(
                        vals[-1]
                    ) and SpreadsheetTableView._is_cell_filled(vals[-2])
                    start_idx = len(vals) - 2
                    first_chunk = False
                else:
                    start_idx = len(vals) - 1
                for idx in range(start_idx, -1, -1):
                    is_f = SpreadsheetTableView._is_cell_filled(vals[idx])
                    if stay_filled and not is_f:
                        return chunk_start + idx + 1, start_col
                    if not stay_filled and is_f:
                        return chunk_start + idx, start_col
                pos = chunk_start
                pct = min(99, int(((start_row - pos) * 100) // total_span))
                progress(pct, t("table.jump_start_progress", pct=pct))
            return 0, start_col

        pos = start_row - max(1, skip_initial) + 1
        total_span = max(1, start_row)
        while pos > 0:
            if cancel is not None:
                cancel.raise_if_cancelled()
            take = min(65_536, pos)
            chunk_start = pos - take
            vals = engine.fetch_page(chunk_start, take, [col_id])[col_id]
            for idx in range(len(vals) - 1, -1, -1):
                is_f = SpreadsheetTableView._is_cell_filled(vals[idx])
                if stay_filled and not is_f:
                    return chunk_start + idx + 1, start_col
                if not stay_filled and is_f:
                    return chunk_start + idx, start_col
            pos = chunk_start
            pct = min(99, int(((start_row - pos) * 100) // total_span))
            progress(pct, t("table.jump_start_progress", pct=pct))
        return 0, start_col

    def _calc_ctrl_arrow_target(
        self,
        start_row: int,
        start_col: int,
        dr: int,
        dc: int,
        cancel: CancelToken | None = None,
        progress: Callable[[int, str], None] = noop_progress,
    ) -> tuple[int, int]:
        """Compute LibreOffice Calc `Ctrl+Arrow` jump target in O(1) RAM via chunked fetch."""
        quick, stay_filled = self._probe_quick_ctrl_arrow_target(start_row, start_col, dr, dc)
        if quick is not None:
            return quick

        engine = self._get_engine()
        model = self._get_virtual_model()
        if engine is None or model is None or model.snapshot is None:
            return start_row, start_col

        snap = model.snapshot
        n_rows = snap.visible_rows
        col_id = snap.columns[start_col].col_id
        step = 1 if dr > 0 else -1
        return self._scan_ctrl_arrow_vertical(
            engine,
            col_id,
            start_row,
            start_col,
            n_rows,
            step,
            stay_filled,
            cancel,
            progress,
        )

    def _navigate_to_cell(
        self,
        target_row: int,
        target_col: int,
        extend_selection: bool,
    ) -> None:
        """Move current cell to `(target_row, target_col)`, optionally extending selection."""
        model = self.model()
        sel_model = self.selectionModel()
        if model is None or sel_model is None:
            return

        cur = self.currentIndex()
        cur_row = cur.row() if cur.isValid() else 0
        cur_col = cur.column() if cur.isValid() else 0

        target = model.index(target_row, target_col)
        if not target.isValid():
            return

        if extend_selection:
            if self._nav_anchor is None:
                self._nav_anchor = (cur_row, cur_col)
            a_row, a_col = self._nav_anchor
            top = min(a_row, target_row)
            bottom = max(a_row, target_row)
            left = min(a_col, target_col)
            right = max(a_col, target_col)
            sel_model.select(
                QItemSelection(model.index(top, left), model.index(bottom, right)),
                QItemSelectionModel.SelectionFlag.ClearAndSelect,
            )
            sel_model.setCurrentIndex(target, QItemSelectionModel.SelectionFlag.NoUpdate)
        else:
            self._nav_anchor = None
            self.setCurrentIndex(target)

        self.scrollTo(target)

    def _handle_header_key_press(self, event: QKeyEvent) -> bool:
        """Handle keyboard navigation, editing, and clipboard while pinned header has focus."""
        if not self.is_header_focused():
            return False

        if event.matches(QKeySequence.StandardKey.Copy):
            self.copy_selection()
            event.accept()
            return True
        if event.matches(QKeySequence.StandardKey.Cut):
            self.cut_selection()
            event.accept()
            return True
        if event.matches(QKeySequence.StandardKey.Paste):
            self.paste_from_clipboard()
            event.accept()
            return True

        key = event.key()
        mods = event.modifiers()
        has_ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        has_shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        has_alt = bool(mods & Qt.KeyboardModifier.AltModifier)
        col = self._header_focus_col
        data_cols = self._data_col_count()

        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.clear_selected_header_cells()
            event.accept()
            return True

        if key == Qt.Key.Key_F2:
            self.start_header_edit(col)
            event.accept()
            return True

        if key == Qt.Key.Key_Escape:
            self._cancel_active_header_editors()
            event.accept()
            return True

        if has_alt and not has_ctrl and key == Qt.Key.Key_Down:
            if 0 <= col < data_cols:
                self.filter_requested.emit(col)
            event.accept()
            return True

        if key == Qt.Key.Key_Tab and not has_shift:
            self.focus_header_cell(self._next_visible_real_column(col, 1))
            event.accept()
            return True

        if key == Qt.Key.Key_Backtab or (key == Qt.Key.Key_Tab and has_shift):
            self.focus_header_cell(self._next_visible_real_column(col, -1))
            event.accept()
            return True

        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not has_shift:
                self._exit_header_to_data(0, col)
            event.accept()
            return True

        if key == Qt.Key.Key_Down:
            if has_shift:
                model = self.model()
                sel_model = self.selectionModel()
                if model is not None and sel_model is not None and model.rowCount() > 0:
                    left, right = self._header_sel_range or (col, col)
                    self._suppress_clear_header_on_current = True
                    try:
                        sel_model.select(
                            QItemSelection(model.index(0, left), model.index(0, right)),
                            QItemSelectionModel.SelectionFlag.ClearAndSelect,
                        )
                        self.setCurrentIndex(model.index(0, col))
                    finally:
                        self._suppress_clear_header_on_current = False
                    self._header_focus_col = -1
                    self._update_header_bars()
                    self.current_cell_changed.emit(0, col)
            else:
                self._exit_header_to_data(0, col)
            event.accept()
            return True

        if key == Qt.Key.Key_Up:
            event.accept()
            return True

        if key == Qt.Key.Key_Left:
            if has_ctrl:
                first_col = next((c for c in range(data_cols) if not self.isColumnHidden(c)), col)
                self.focus_header_cell(first_col, extend_selection=has_shift)
            else:
                self.focus_header_cell(
                    self._next_visible_real_column(col, -1), extend_selection=has_shift
                )
            event.accept()
            return True

        if key == Qt.Key.Key_Right:
            if has_ctrl:
                last_col = next(
                    (c for c in range(data_cols - 1, -1, -1) if not self.isColumnHidden(c)), col
                )
                self.focus_header_cell(last_col, extend_selection=has_shift)
            else:
                self.focus_header_cell(
                    self._next_visible_real_column(col, 1), extend_selection=has_shift
                )
            event.accept()
            return True

        if key == Qt.Key.Key_Home:
            first_col = next((c for c in range(data_cols) if not self.isColumnHidden(c)), col)
            self.focus_header_cell(first_col, extend_selection=has_shift)
            event.accept()
            return True

        if key == Qt.Key.Key_End:
            last_col = next(
                (c for c in range(data_cols - 1, -1, -1) if not self.isColumnHidden(c)), col
            )
            self.focus_header_cell(last_col, extend_selection=has_shift)
            event.accept()
            return True

        # Intercept data-grid row/fill shortcuts so header focus never mutates data cells
        if has_ctrl and not has_alt:
            if key in (Qt.Key.Key_Minus, Qt.Key.Key_Plus, Qt.Key.Key_Equal):
                event.accept()
                return True
            if not has_shift and key in (Qt.Key.Key_D, Qt.Key.Key_R):
                event.accept()
                return True

        # Direct typing starts inline header edit prefilled with typed character(s)
        txt = event.text()
        if (
            txt
            and not has_ctrl
            and not has_alt
            and not (mods & Qt.KeyboardModifier.MetaModifier)
            and txt.isprintable()
        ):
            self.start_header_edit(col, initial_text=txt)
            event.accept()
            return True

        return False

    def focusInEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        # Qt auto-selects the first cell when the view gains focus without a current
        # index (fresh document, no body edit yet). That must not drop the header focus.
        if self.is_header_focused():
            prev = self._suppress_clear_header_on_current
            self._suppress_clear_header_on_current = True
            try:
                super().focusInEvent(event)
            finally:
                self._suppress_clear_header_on_current = prev
            return
        super().focusInEvent(event)

    def event(self, event: QEvent) -> bool:
        # Tab/Backtab would otherwise be consumed by QWidget focus-chain traversal
        # before keyPressEvent(); keep header navigation inside the header row.
        if (
            event.type() == QEvent.Type.KeyPress
            and isinstance(event, QKeyEvent)
            and event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab)
            and self.is_header_focused()
        ):
            if self._handle_header_key_press(event):
                return True
        return super().event(event)

    def edit(  # type: ignore[override]
        self,
        index: QModelIndex | QPersistentModelIndex,
        trigger: QAbstractItemView.EditTrigger | None = None,
        event: QEvent | None = None,
    ) -> bool:
        typed: str | None = None
        trig_ev: QEvent | None = None
        if (
            trigger == QAbstractItemView.EditTrigger.AnyKeyPressed
            and isinstance(event, QKeyEvent)
        ):
            txt = event.text()
            if txt and txt.isprintable():
                typed = txt
                trig_ev = event
        self._delegate.set_pending_initial_typed_text(typed, trig_ev)
        try:
            if trigger is None:
                return bool(
                    super().edit(
                        index, QAbstractItemView.EditTrigger.AllEditTriggers, None
                    )
                )
            return bool(super().edit(index, trigger, event))
        finally:
            if not self._delegate.is_editor_fetch_pending():
                self._delegate.set_pending_initial_typed_text(None)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if self.is_header_focused():
            if self._handle_header_key_press(event):
                return

        if event.matches(QKeySequence.StandardKey.Copy):
            self.copy_selection()
            event.accept()
            return
        if event.matches(QKeySequence.StandardKey.Cut):
            self.cut_selection()
            event.accept()
            return
        if event.matches(QKeySequence.StandardKey.Paste):
            self.paste_from_clipboard()
            event.accept()
            return
        if event.matches(QKeySequence.StandardKey.SelectAll):
            self._nav_anchor = None
            self.clear_header_focus(emit_signal=False)
            self.selectAll()
            event.accept()
            return

        key = event.key()
        mods = event.modifiers()

        is_editing = self.state() == QAbstractItemView.State.EditingState

        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and not is_editing:
            self.clear_selection()
            event.accept()
            return

        if key == Qt.Key.Key_F2 and not is_editing:
            cur = self.currentIndex()
            if cur.isValid():
                self.edit(cur)
                event.accept()
                return

        if key == Qt.Key.Key_Tab:
            self._move_current(row_delta=0, col_delta=1)
            event.accept()
            return

        if key == Qt.Key.Key_Backtab:
            self._move_current(row_delta=0, col_delta=-1)
            event.accept()
            return

        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not is_editing:
            step = -1 if (mods & Qt.KeyboardModifier.ShiftModifier) else 1
            self._move_current(row_delta=step, col_delta=0)
            event.accept()
            return

        # LibreOffice Calc navigation & row/column selection shortcuts
        if not is_editing:
            model = self.model()
            if model is not None and model.rowCount() > 0 and model.columnCount() > 0:
                cur = self.currentIndex()
                cur_row = cur.row() if cur.isValid() else 0
                cur_col = cur.column() if cur.isValid() else 0
                has_ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
                has_shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
                has_alt = bool(mods & Qt.KeyboardModifier.AltModifier)

                # Shift+F10 or Menu key: Open context menu at current cell
                if (
                    key == Qt.Key.Key_Menu
                    or (has_shift and not has_ctrl and not has_alt and key == Qt.Key.Key_F10)
                ):
                    self.open_context_menu_for_current_cell()
                    event.accept()
                    return

                # Ctrl+- : Delete all selected rows
                if has_ctrl and not has_alt and key == Qt.Key.Key_Minus:
                    self._nav_anchor = None
                    self.delete_selected_rows()
                    event.accept()
                    return

                # Ctrl++ (and Ctrl+= on US layouts / Numpad +): Insert rows above selection
                if has_ctrl and not has_alt and key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
                    self._nav_anchor = None
                    self.insert_rows_above_selection()
                    event.accept()
                    return

                # Ctrl+D: Fill Down
                if has_ctrl and not has_shift and not has_alt and key == Qt.Key.Key_D:
                    self.fill_down_selection()
                    event.accept()
                    return

                # Ctrl+R: Fill Right
                if has_ctrl and not has_shift and not has_alt and key == Qt.Key.Key_R:
                    self.fill_right_selection()
                    event.accept()
                    return

                # Alt+Down: Open AutoFilter for current column (only for real data columns)
                if has_alt and not has_ctrl and key == Qt.Key.Key_Down:
                    if not self._is_phantom_col(cur_col):
                        self.filter_requested.emit(cur_col)
                    event.accept()
                    return

                # Ctrl+Arrow & Ctrl+Shift+Arrow (LibreOffice Calc block jump & extend selection)
                arrow_dirs = {
                    Qt.Key.Key_Up: (-1, 0),
                    Qt.Key.Key_Down: (1, 0),
                    Qt.Key.Key_Left: (0, -1),
                    Qt.Key.Key_Right: (0, 1),
                }
                if key in arrow_dirs:
                    if not has_ctrl and not has_alt and key == Qt.Key.Key_Up and cur_row == 0:
                        if 0 <= cur_col < self._data_col_count():
                            self.focus_header_cell(cur_col, keep_data_selection=has_shift)
                            event.accept()
                            return
                    if has_ctrl:
                        dr, dc = arrow_dirs[key]
                        engine_bg = self._get_engine()
                        vmodel_bg = self._get_virtual_model()
                        snap_bg = vmodel_bg.snapshot if vmodel_bg is not None else None
                        # Avoid synchronous 4k main-thread scans on sorted/filtered or eco tables
                        defer_vertical_directly = (
                            dr != 0
                            and self._task_runner is not None
                            and engine_bg is not None
                            and snap_bg is not None
                            and 0 <= cur_row < snap_bg.visible_rows
                            and 0 <= cur_col < len(snap_bg.columns)
                            and snap_bg.visible_rows > PAGE_SIZE
                            and (
                                bool(snap_bg.active_sorts)
                                or snap_bg.view_row_ids_path is not None
                                or engine_bg.get_memory_status().mode == "eco"
                            )
                        )
                        if (
                            defer_vertical_directly
                            and self._task_runner is not None
                            and engine_bg is not None
                            and snap_bg is not None
                        ):
                            col_id_bg = snap_bg.columns[cur_col].col_id
                            n_rows_bg = snap_bg.visible_rows
                            step_bg = 1 if dr > 0 else -1
                            self._task_runner(
                                t("table.jump_end_title"),
                                t("table.jump_end_init"),
                                lambda cancel, prog: self._scan_ctrl_arrow_vertical(
                                    engine_bg,
                                    col_id_bg,
                                    cur_row,
                                    cur_col,
                                    n_rows_bg,
                                    step_bg,
                                    stay_filled=None,
                                    cancel=cancel,
                                    progress=prog,
                                    skip_initial=0,
                                ),
                                lambda res: self._navigate_to_cell(
                                    res[0], res[1], extend_selection=has_shift
                                ),
                            )
                            event.accept()
                            return

                        quick_hit, stay_bg = self._probe_quick_ctrl_arrow_target(
                            cur_row, cur_col, dr, dc
                        )
                        if (
                            quick_hit is not None
                            or self._task_runner is None
                            or model.rowCount() <= 65_536
                        ):
                            tgt_r, tgt_c = (
                                quick_hit
                                if quick_hit is not None
                                else (
                                    self._scan_ctrl_arrow_vertical(
                                        engine_bg,
                                        snap_bg.columns[cur_col].col_id,
                                        cur_row,
                                        cur_col,
                                        snap_bg.visible_rows,
                                        1 if dr > 0 else -1,
                                        stay_bg,
                                    )
                                    if engine_bg is not None
                                    and snap_bg is not None
                                    and dr != 0
                                    and 0 <= cur_col < len(snap_bg.columns)
                                    else self._calc_ctrl_arrow_target(cur_row, cur_col, dr, dc)
                                )
                            )
                            self._navigate_to_cell(tgt_r, tgt_c, extend_selection=has_shift)
                        else:
                            # Capture all Qt/model state on main thread before spawning worker
                            if (
                                engine_bg is not None
                                and snap_bg is not None
                                and 0 <= cur_col < len(snap_bg.columns)
                                and dr != 0
                            ):
                                col_id_bg = snap_bg.columns[cur_col].col_id
                                n_rows_bg = snap_bg.visible_rows
                                step_bg = 1 if dr > 0 else -1
                                self._task_runner(
                                    t("table.jump_end_title"),
                                    t("table.jump_end_init"),
                                    lambda cancel, prog: self._scan_ctrl_arrow_vertical(
                                        engine_bg,
                                        col_id_bg,
                                        cur_row,
                                        cur_col,
                                        n_rows_bg,
                                        step_bg,
                                        stay_bg,
                                        cancel=cancel,
                                        progress=prog,
                                    ),
                                    lambda res: self._navigate_to_cell(
                                        res[0], res[1], extend_selection=has_shift
                                    ),
                                )
                        event.accept()
                        return
                    if not has_shift:
                        self._nav_anchor = None
                        if self._header_sel_range is not None:
                            self.clear_header_focus(emit_signal=False)

                if key == Qt.Key.Key_Home:
                    target_row = 0 if has_ctrl else cur_row
                    first_col = next(
                        (c for c in range(model.columnCount()) if not self.isColumnHidden(c)),
                        0,
                    )
                    self._navigate_to_cell(target_row, first_col, extend_selection=has_shift)
                    event.accept()
                    return

                if key == Qt.Key.Key_End:
                    data_rows = self._data_row_count()
                    data_cols = self._data_col_count()
                    if data_rows > 0 and data_cols > 0:
                        target_row = (data_rows - 1) if has_ctrl else cur_row
                        last_col = next(
                            (
                                c
                                for c in range(data_cols - 1, -1, -1)
                                if not self.isColumnHidden(c)
                            ),
                            data_cols - 1,
                        )
                        self._navigate_to_cell(target_row, last_col, extend_selection=has_shift)
                    event.accept()
                    return

                if key == Qt.Key.Key_Space:
                    has_col_sel = _is_column_select_space_modifier(mods)
                    if has_col_sel and has_shift:
                        self._nav_anchor = None
                        self.selectAll()
                        event.accept()
                        return
                    if has_col_sel:
                        self._nav_anchor = None
                        data_rows = self._data_row_count()
                        data_cols = self._data_col_count()
                        sel_model = self.selectionModel()
                        if (
                            sel_model is not None
                            and data_rows > 0
                            and 0 <= cur_col < data_cols
                        ):
                            sel_model.select(
                                QItemSelection(
                                    model.index(0, cur_col),
                                    model.index(data_rows - 1, cur_col),
                                ),
                                QItemSelectionModel.SelectionFlag.ClearAndSelect,
                            )
                        else:
                            self.selectColumn(cur_col)
                        event.accept()
                        return
                    if has_shift:
                        self._nav_anchor = None
                        data_rows = self._data_row_count()
                        data_cols = self._data_col_count()
                        sel_model = self.selectionModel()
                        if (
                            sel_model is not None
                            and data_cols > 0
                            and 0 <= cur_row < data_rows
                        ):
                            sel_model.select(
                                QItemSelection(
                                    model.index(cur_row, 0),
                                    model.index(cur_row, data_cols - 1),
                                ),
                                QItemSelectionModel.SelectionFlag.ClearAndSelect,
                            )
                        else:
                            self.selectRow(cur_row)
                        event.accept()
                        return

        super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Selection Helpers & Engine Dispatch
    # ------------------------------------------------------------------

    def _selected_ranges(self) -> list[QItemSelectionRange]:
        sel_model = self.selectionModel()
        if sel_model is None:
            return []
        ranges = [r for r in sel_model.selection() if r.isValid() and not r.isEmpty()]
        if ranges:
            return ranges
        if self.is_header_focused():
            return []
        cur = self.currentIndex()
        if cur.isValid():
            return [QItemSelectionRange(cur, cur)]
        return []

    def get_selection_slices_and_cols(self) -> tuple[list[slice], list[str]]:
        """Return merged visual row slices and selected visible `col_id`s for stats."""
        model = self._get_virtual_model()
        if model is None or model.snapshot is None:
            return [], []
        ranges = self._selected_ranges()
        if not ranges:
            return [], []
        snap = model.snapshot
        if snap.visible_rows <= 0 or not snap.columns:
            return [], []
        row_spans: list[tuple[int, int]] = []
        col_indices: set[int] = set()
        for r in ranges:
            t = max(0, r.top())
            b = min(snap.visible_rows - 1, r.bottom())
            if t <= b:
                row_spans.append((t, b))
            for c in range(r.left(), r.right() + 1):
                if 0 <= c < len(snap.columns) and not self.isColumnHidden(c):
                    col_indices.add(c)
        if not row_spans or not col_indices:
            return [], []
        col_ids = [snap.columns[c].col_id for c in sorted(col_indices)]
        return _merge_row_slices(row_spans), col_ids

    def get_selection_blocks(self) -> list[tuple[slice, list[str]]]:
        """Return `(row_slice, col_ids)` per selected block, clipped to real data cells.

        Phantom rows/columns (beyond `data_row_count` / `data_col_count`) and hidden
        columns are excluded; disjoint Ctrl-selections stay separate blocks.
        """
        model = self._get_virtual_model()
        if model is None or model.snapshot is None:
            return []
        snap = model.snapshot
        data_rows = min(self._data_row_count(), snap.visible_rows)
        data_cols = min(self._data_col_count(), len(snap.columns))
        blocks: list[tuple[slice, list[str]]] = []
        for r in self._selected_ranges():
            top = max(0, r.top())
            bottom = min(data_rows - 1, r.bottom())
            if top > bottom:
                continue
            cids = [
                snap.columns[c].col_id
                for c in range(max(0, r.left()), min(data_cols - 1, r.right()) + 1)
                if not self.isColumnHidden(c)
            ]
            if cids:
                blocks.append((slice(top, bottom + 1), cids))
        return blocks

    def _apply_snapshot_to_model(self, snapshot: TableSnapshot) -> None:
        model = self._get_virtual_model()
        if model is not None:
            model.apply_snapshot(snapshot)

    def _execute_engine_op(
        self,
        title: str,
        message: str,
        estimated_cells: int,
        fn: Callable[[CancelToken, Callable[[int, str], None]], TableSnapshot],
        *,
        on_applied: Callable[[], None] | None = None,
    ) -> None:
        def _finish(snap: TableSnapshot) -> None:
            self._apply_snapshot_to_model(snap)
            if on_applied is not None:
                on_applied()

        if self._task_runner is not None and estimated_cells >= ASYNC_CELL_THRESHOLD:
            self._task_runner(title, message, fn, _finish)
        else:
            snap = fn(CancelToken(), noop_progress)
            _finish(snap)

    # ------------------------------------------------------------------
    # Multi-Cell Clear & Fill (Delete / Backspace / Ctrl+Enter)
    # ------------------------------------------------------------------

    def clear_selection(self) -> None:
        """Clear all currently selected cells in one Undo step."""
        self.fill_selection_with_value("")

    def fill_selection_with_value(self, value: str) -> None:
        """Write `value` into all selected cells (single Undo step for rectangular ranges)."""
        if self._is_read_only():
            return
        engine = self._get_engine()
        model = self._get_virtual_model()
        if engine is None or model is None or model.snapshot is None:
            return

        ranges = self._selected_ranges()
        if not ranges:
            return

        snap = model.snapshot
        is_clearing = value == ""
        has_phantom = any(
            r.bottom() >= snap.visible_rows or r.right() >= len(snap.columns) for r in ranges
        )

        # Fast path: single rectangular selection -> engine.fill_selection (>100k streaming!)
        if len(ranges) == 1:
            r = ranges[0]
            if is_clearing or not has_phantom:
                top = max(0, r.top())
                bottom = min(snap.visible_rows - 1, r.bottom())
                if bottom < top:
                    return
                col_ids = [
                    snap.columns[c].col_id
                    for c in range(max(0, r.left()), min(len(snap.columns), r.right() + 1))
                    if not self.isColumnHidden(c)
                ]
                if not col_ids:
                    return
                row_slice = slice(top, bottom + 1)
                est_cells = (bottom - top + 1) * len(col_ids)
                if self._task_runner is None or est_cells < ASYNC_CELL_THRESHOLD:
                    new_snap = engine.fill_selection(
                        row_slice, col_ids, value, cancel=CancelToken(), progress=noop_progress
                    )
                    model.apply_snapshot_with_fill_patch(new_snap, row_slice, col_ids, value)
                else:
                    self._execute_engine_op(
                        title=t("table.fill_selection_title"),
                        message=t("table.fill_selection_msg", count=est_cells),
                        estimated_cells=est_cells,
                        fn=lambda cancel, progress: engine.fill_selection(
                            row_slice, col_ids, value, cancel=cancel, progress=progress
                        ),
                    )
                return

            # Non-empty rectangular fill extending into phantom rows/columns
            if not model.phantom_enabled:
                return
            col_indices = [
                c
                for c in range(max(0, r.left()), min(model.columnCount(), r.right() + 1))
                if not self.isColumnHidden(c)
            ]
            if not col_indices:
                return
            row_slice = slice(max(0, r.top()), min(model.rowCount(), r.bottom() + 1))
            est_cells = (row_slice.stop - row_slice.start) * len(col_indices)
            self._execute_engine_op(
                title=t("table.fill_selection_title"),
                message=t("table.fill_selection_msg", count=est_cells),
                estimated_cells=est_cells,
                fn=lambda cancel, progress: engine.materialize_and_fill_selection(
                    row_slice, col_indices, value, cancel=cancel, progress=progress
                ),
            )
            return

        # Disjoint multi-range selection: stream by compact blocks (never materialize 20M tuples)
        if is_clearing or not has_phantom:
            blocks: list[tuple[slice, list[str]]] = []
            est_cells = 0
            for r in ranges:
                top = max(0, r.top())
                bottom = min(snap.visible_rows - 1, r.bottom())
                if bottom < top:
                    continue
                cids = [
                    snap.columns[c].col_id
                    for c in range(max(0, r.left()), min(len(snap.columns), r.right() + 1))
                    if not self.isColumnHidden(c)
                ]
                if not cids:
                    continue
                blocks.append((slice(top, bottom + 1), cids))
                est_cells += (bottom - top + 1) * len(cids)
            if not blocks:
                return
            self._execute_engine_op(
                title=t("table.fill_selection_title"),
                message=t("table.fill_selection_msg", count=est_cells),
                estimated_cells=est_cells,
                fn=lambda cancel, progress: engine.fill_selection_blocks(
                    blocks, value, cancel=cancel, progress=progress
                ),
            )
            return

        if not model.phantom_enabled:
            return
        mat_blocks: list[tuple[slice, list[int]]] = []
        est_cells = 0
        for r in ranges:
            top = max(0, r.top())
            bottom = min(model.rowCount() - 1, r.bottom())
            if bottom < top:
                continue
            c_indices = [
                c
                for c in range(max(0, r.left()), min(model.columnCount(), r.right() + 1))
                if not self.isColumnHidden(c)
            ]
            if not c_indices:
                continue
            mat_blocks.append((slice(top, bottom + 1), c_indices))
            est_cells += (bottom - top + 1) * len(c_indices)
        if not mat_blocks:
            return
        self._execute_engine_op(
            title=t("table.fill_selection_title"),
            message=t("table.fill_selection_msg", count=est_cells),
            estimated_cells=est_cells,
            fn=lambda cancel, progress: engine.materialize_and_fill_selection_blocks(
                mat_blocks, value, cancel=cancel, progress=progress
            ),
        )

    # ------------------------------------------------------------------
    # RFC-4180 TSV Clipboard (Ctrl+C / Ctrl+X / Ctrl+V)
    # ------------------------------------------------------------------

    def copy_selection(self) -> bool:
        """Copy selected cells as RFC-4180 TSV to the system clipboard."""
        return self._copy_selection_impl(on_copied=None)

    def _copy_selection_impl(
        self,
        *,
        on_copied: Callable[[TableSnapshot], None] | None = None,
    ) -> bool:
        """Copy selected cells (and/or pinned header cells) as RFC-4180 TSV to clipboard."""
        engine = self._get_engine()
        model = self._get_virtual_model()
        if engine is None or model is None or model.snapshot is None:
            return False

        snap = model.snapshot
        ranges = self._selected_ranges()
        header_range = self._header_sel_range
        include_header_row = header_range is not None

        norm_ranges: list[tuple[int, int, int, int]] = []
        for r in ranges:
            rt = max(0, r.top())
            rb = min(snap.visible_rows - 1, r.bottom())
            rl = max(0, r.left())
            rr = min(len(snap.columns) - 1, r.right())
            if rb >= rt and rr >= rl:
                norm_ranges.append((rt, rb, rl, rr))

        has_data_rows = bool(norm_ranges)
        if not has_data_rows and not include_header_row:
            return False

        row_slices = _merge_row_slices([(rt, rb) for rt, rb, _, _ in norm_ranges])
        sel_col_set: set[int] = set()
        for _rt, _rb, rl, rr in norm_ranges:
            for c in range(rl, rr + 1):
                if not self.isColumnHidden(c):
                    sel_col_set.add(c)
        if include_header_row and header_range is not None:
            for c in range(max(0, header_range[0]), min(len(snap.columns), header_range[1] + 1)):
                if not self.isColumnHidden(c):
                    sel_col_set.add(c)

        col_indices = sorted(sel_col_set)
        if not col_indices:
            return False

        if not has_data_rows:
            buf = io.StringIO(newline="")
            writer = csv.writer(
                buf,
                delimiter="\t",
                quotechar='"',
                quoting=csv.QUOTE_MINIMAL,
                lineterminator="\n",
            )
            writer.writerow([snap.columns[c].name for c in col_indices])
            clipboard = QApplication.clipboard()
            if clipboard is not None:
                clipboard.setText(buf.getvalue())
            if on_copied is not None:
                on_copied(snap)
            return True

        row_count = sum(sl.stop - sl.start for sl in row_slices)
        est_cells = (row_count + (1 if include_header_row else 0)) * len(col_indices)
        max_copy_cells = 2_000_000
        if est_cells > max_copy_cells:
            QMessageBox.warning(
                self,
                t("table.copy_too_large_title"),
                t("table.copy_too_large_msg", cells=est_cells, limit=max_copy_cells),
            )
            return False

        if row_count > COPY_ROW_WARNING_THRESHOLD or est_cells > 250_000:
            reply = QMessageBox.question(
                self,
                t("table.copy_many_title"),
                t("table.copy_many_msg", count=row_count),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return False

        col_ids = [snap.columns[c].col_id for c in col_indices]
        header_vals: list[str] | None = None
        if include_header_row and header_range is not None:
            hl, hr = header_range
            header_vals = [
                snap.columns[c].name if (hl <= c <= hr) else "" for c in col_indices
            ]

        is_single_full_rect = (
            len(norm_ranges) == 1
            and all(norm_ranges[0][2] <= c <= norm_ranges[0][3] for c in col_indices)
        )

        def _build_tsv(
            cancel: CancelToken | None = None,
            progress: Callable[[int, str], None] = noop_progress,
        ) -> str:
            buf = io.StringIO(newline="")
            writer = csv.writer(
                buf,
                delimiter="\t",
                quotechar='"',
                quoting=csv.QUOTE_MINIMAL,
                lineterminator="\n",
            )
            if header_vals is not None:
                writer.writerow(header_vals)
            chunk_size = 8_192
            written = 0
            for sl in row_slices:
                cur_row = sl.start
                sl_bottom = sl.stop - 1
                while cur_row <= sl_bottom:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    take = min(chunk_size, sl_bottom - cur_row + 1)
                    page = engine.fetch_page(cur_row, take, col_ids=col_ids)
                    ordered = [page[cid] for cid in col_ids]
                    actual = len(ordered[0]) if ordered else 0
                    if is_single_full_rect:
                        for i in range(actual):
                            writer.writerow(
                                [
                                    ""
                                    if col_vals[i] is None
                                    else (
                                        col_vals[i]
                                        if isinstance(col_vals[i], str)
                                        else str(col_vals[i])
                                    )
                                    for col_vals in ordered
                                ]
                            )
                    else:
                        for i in range(actual):
                            abs_r = cur_row + i
                            active_cols = [
                                (rl, rr)
                                for rt, rb, rl, rr in norm_ranges
                                if rt <= abs_r <= rb
                            ]
                            row_out: list[str] = []
                            for col_pos, col_vals in enumerate(ordered):
                                c_idx = col_indices[col_pos]
                                if any(rl <= c_idx <= rr for rl, rr in active_cols):
                                    v = col_vals[i]
                                    row_out.append(
                                        "" if v is None else (v if isinstance(v, str) else str(v))
                                    )
                                else:
                                    row_out.append("")
                            writer.writerow(row_out)
                    cur_row += take
                    written += actual
                    pct = min(99, int((written * 100) // max(row_count, 1)))
                    progress(pct, t("table.copy_async_msg", count=row_count))
            return buf.getvalue()

        def _set_clip(text: str) -> None:
            clipboard = QApplication.clipboard()
            if clipboard is not None:
                clipboard.setText(text)

        def _finish_copy(text: str) -> None:
            _set_clip(text)
            if on_copied is not None:
                on_copied(snap)

        has_oversized = model.has_truncated_in_ranges(norm_ranges) or (
            not model.is_range_fully_cached(norm_ranges) and est_cells > 1_000
        )
        if (est_cells > 50_000 or has_oversized) and self._task_runner is not None:
            self._task_runner(
                t("table.copy_async_title"),
                t("table.copy_async_msg", count=row_count),
                lambda cancel, progress: _build_tsv(cancel=cancel, progress=progress),
                lambda text: _finish_copy(str(text)),
            )
            return True

        _finish_copy(_build_tsv())
        return True

    def cut_selection(self) -> bool:
        """Copy selection as RFC-4180 TSV and clear the selected cells after copy completes."""
        if self._is_read_only():
            return False

        had_header_sel = self._header_sel_range is not None
        had_data_sel = bool(self._selected_ranges())

        def _clear_if_unchanged(copied_snap: TableSnapshot) -> None:
            if self._is_read_only():
                return
            cur_model = self._get_virtual_model()
            if cur_model is None or cur_model.snapshot is not copied_snap:
                return
            if had_header_sel:
                self.clear_selected_header_cells()
            if had_data_sel:
                self.clear_selection()

        return self._copy_selection_impl(on_copied=_clear_if_unchanged)

    def paste_from_clipboard(self) -> bool:
        """Paste RFC-4180 TSV text from clipboard starting at the current cell or header cell."""
        if self._is_read_only():
            return False
        clipboard = QApplication.clipboard()
        if clipboard is None:
            return False
        tsv_text = clipboard.text()
        return self.paste_tsv(tsv_text)

    def paste_tsv(self, tsv_text: str) -> bool:
        """Paste RFC-4180 TSV text at the current index (or pinned header cell)."""
        if self._is_read_only():
            return False
        engine = self._get_engine()
        model = self._get_virtual_model()
        if engine is None or model is None or model.snapshot is None or not tsv_text:
            return False

        snap = model.snapshot
        if self.is_header_focused():
            csv.field_size_limit(min(sys.maxsize, 2_147_483_647))
            clean_tsv = tsv_text.replace("\x00", "\ufffd") if "\x00" in tsv_text else tsv_text
            parsed_rows = [
                row if row else [""]
                for row in csv.reader(io.StringIO(clean_tsv, newline=""), delimiter="\t")
            ]
            if not parsed_rows:
                return False
            start_col = self._header_focus_col
            visible_cols = [
                c for c in range(start_col, len(snap.columns)) if not self.isColumnHidden(c)
            ]
            if len(parsed_rows) > 1:
                data_buf = io.StringIO(newline="")
                writer = csv.writer(
                    data_buf,
                    delimiter="\t",
                    quotechar='"',
                    quoting=csv.QUOTE_MINIMAL,
                    lineterminator="\n",
                )
                writer.writerows(parsed_rows[1:])
                data_tsv = data_buf.getvalue()
                if data_tsv:
                    hdr_cols = list(visible_cols)
                    if len(hdr_cols) < len(parsed_rows[0]):
                        next_c = max(
                            len(snap.columns),
                            (hdr_cols[-1] + 1) if hdr_cols else start_col,
                        )
                        while len(hdr_cols) < len(parsed_rows[0]):
                            hdr_cols.append(next_c)
                            next_c += 1
                    renames = {
                        hdr_cols[offset]: val for offset, val in enumerate(parsed_rows[0])
                    }
                    had_header_change = any(
                        c >= len(snap.columns) or snap.columns[c].name != v
                        for c, v in renames.items()
                    )
                    vis_targets = visible_cols
                    est_cells = data_tsv.count("\t") + data_tsv.count("\n") + 1

                    def _after_header_paste() -> None:
                        if had_header_change:
                            self._has_header_mode = True
                            self._update_header_bars()
                            self.header_renamed.emit()
                            if self._header_focus_col >= 0:
                                self.header_cell_changed.emit(self._header_focus_col)

                    self._execute_engine_op(
                        title=t("table.paste_tsv_title"),
                        message=t("table.paste_tsv_msg"),
                        estimated_cells=est_cells,
                        fn=lambda cancel, progress: engine.paste_tsv_block(
                            0,
                            start_col,
                            data_tsv,
                            cancel=cancel,
                            progress=progress,
                            target_col_indices=vis_targets if self._hidden_columns else None,
                            header_renames=renames if had_header_change else None,
                        ),
                        on_applied=_after_header_paste,
                    )
                    return True

            row0 = parsed_rows[0]
            if len(row0) <= len(visible_cols):
                renames = {visible_cols[offset]: val for offset, val in enumerate(row0)}
                if renames and model.rename_columns(renames):
                    self._has_header_mode = True
                    self._update_header_bars()
                    self.header_renamed.emit()
                    self.header_cell_changed.emit(self._header_focus_col)
                return True

            existing_renames: dict[str, str] = {}
            for offset, val in enumerate(row0[: len(visible_cols)]):
                c_idx = visible_cols[offset]
                if snap.columns[c_idx].name != val:
                    existing_renames[snap.columns[c_idx].col_id] = val
            extra_names = list(row0[len(visible_cols) :])

            def _apply_single_row_header_overflow(
                cancel: CancelToken, _progress: Callable[[int, str], None]
            ) -> TableSnapshot:
                cur_snap = snap
                steps_done = 0
                try:
                    if existing_renames:
                        cancel.raise_if_cancelled()
                        cur_snap = engine.rename_columns(existing_renames)
                        steps_done += 1
                    for new_name in extra_names:
                        cancel.raise_if_cancelled()
                        cur_snap = engine.insert_column(len(cur_snap.columns), new_name)
                        steps_done += 1
                except BaseException:
                    for _ in range(steps_done):
                        engine.undo()
                    raise
                return cur_snap

            def _after_single_row_header_paste() -> None:
                self._has_header_mode = True
                self._update_header_bars()
                self.header_renamed.emit()
                if self._header_focus_col >= 0:
                    self.header_cell_changed.emit(self._header_focus_col)

            self._execute_engine_op(
                title=t("table.paste_tsv_title"),
                message=t("table.paste_tsv_msg"),
                estimated_cells=len(row0),
                fn=_apply_single_row_header_overflow,
                on_applied=_after_single_row_header_paste,
            )
            return True

        cur = self.currentIndex()
        start_row = cur.row() if cur.isValid() else 0
        start_col = cur.column() if cur.isValid() else 0
        visible_targets = [
            c for c in range(start_col, len(snap.columns)) if not self.isColumnHidden(c)
        ]

        est_cells = tsv_text.count("\t") + tsv_text.count("\n") + 1
        self._execute_engine_op(
            title=t("table.paste_tsv_title"),
            message=t("table.paste_tsv_msg"),
            estimated_cells=est_cells,
            fn=lambda cancel, progress: engine.paste_tsv_block(
                start_row,
                start_col,
                tsv_text,
                cancel=cancel,
                progress=progress,
                target_col_indices=visible_targets if self._hidden_columns else None,
            ),
        )
        return True

    # ------------------------------------------------------------------
    # Column, Cell & Row Context Menus + Structural Actions
    # ------------------------------------------------------------------

    @staticmethod
    def _col_dir_labels() -> dict[str, str]:
        return {
            "right": t("table.dir_right"),
            "left": t("table.dir_left"),
            "end": t("table.dir_end"),
            "start": t("table.dir_start"),
        }

    @staticmethod
    def _cell_shift_labels() -> dict[str, tuple[str, str]]:
        return {
            "up": (t("table.shift_up_short"), t("table.shift_up_full")),
            "down": (t("table.shift_down_short"), t("table.shift_down_full")),
            "left": (t("table.shift_left_short"), t("table.shift_left_full")),
            "right": (t("table.shift_right_short"), t("table.shift_right_full")),
        }

    def _add_duplicate_and_move_submenus(
        self,
        menu: _SmartActionMenu,
        col_idx: int,
        action_callbacks: dict[QAction, Callable[[], None]],
    ) -> None:
        """Attach two-level Duplicate & Move submenus whose parent runs the last-used option."""
        dir_labels = self._col_dir_labels()
        dup_last_label = dir_labels.get(self._last_duplicate_dir, dir_labels["right"])
        dup_sub = menu.addMenu(t("table.menu_duplicate_col", dir=dup_last_label))
        menu.register_submenu_default(
            dup_sub.menuAction(),
            lambda c=col_idx: self.duplicate_column_at(c, self._last_duplicate_dir),
        )
        for direction in ("right", "left", "end", "start"):
            act = dup_sub.addAction(dir_labels[direction])
            action_callbacks[act] = lambda c=col_idx, d=direction: self.duplicate_column_at(c, d)

        move_last_label = dir_labels.get(self._last_move_dir, dir_labels["right"])
        move_sub = menu.addMenu(t("table.menu_move_col", dir=move_last_label))
        menu.register_submenu_default(
            move_sub.menuAction(),
            lambda c=col_idx: self.move_column_at(c, self._last_move_dir),
        )
        for direction in ("right", "left", "end", "start"):
            act = move_sub.addAction(dir_labels[direction])
            action_callbacks[act] = lambda c=col_idx, d=direction: self.move_column_at(c, d)

    def _add_delete_cell_submenu(
        self,
        menu: _SmartActionMenu,
        action_callbacks: dict[QAction, Callable[[], None]],
        fallback_row: int | None = None,
        fallback_col: int | None = None,
    ) -> None:
        """Attach two-level 'Zelle löschen' submenu with 4 shift directions."""
        shift_labels = self._cell_shift_labels()
        short_label = shift_labels.get(self._last_delete_cell_dir, shift_labels["up"])[0]
        del_cell_sub = menu.addMenu(t("table.menu_delete_cell", dir=short_label))
        menu.register_submenu_default(
            del_cell_sub.menuAction(),
            lambda fr=fallback_row, fc=fallback_col: self.delete_cells_shift_selection(
                self._last_delete_cell_dir, fallback_row=fr, fallback_col=fc
            ),
        )
        for direction in ("up", "down", "left", "right"):
            _, full_label = shift_labels[direction]
            act = del_cell_sub.addAction(full_label)
            action_callbacks[act] = (
                lambda d=direction, fr=fallback_row, fc=fallback_col: (
                    self.delete_cells_shift_selection(d, fallback_row=fr, fallback_col=fc)
                )
            )

    def _build_column_header_menu(
        self, col_idx: int
    ) -> tuple[_SmartActionMenu, dict[QAction, Callable[[], None]]]:
        """Build the column header `_SmartActionMenu` and its action callbacks."""
        menu = _SmartActionMenu(self)
        callbacks: dict[QAction, Callable[[], None]] = {}
        is_phantom = self._is_phantom_col(col_idx)

        act_filter = menu.addAction(t("table.menu_filter_col"))
        act_filter.setEnabled(not is_phantom)
        callbacks[act_filter] = lambda: self.filter_requested.emit(col_idx)
        act_sort_asc = menu.addAction(t("table.menu_sort_asc"))
        act_sort_asc.setEnabled(not is_phantom)
        callbacks[act_sort_asc] = lambda: self.sort_direction_requested.emit(col_idx, False)
        act_sort_desc = menu.addAction(t("table.menu_sort_desc"))
        act_sort_desc.setEnabled(not is_phantom)
        callbacks[act_sort_desc] = lambda: self.sort_direction_requested.emit(col_idx, True)
        is_ro = self._is_read_only()
        act_mojibake = menu.addAction(t("table.menu_mojibake"))
        act_mojibake.setEnabled(not is_phantom and not is_ro)
        callbacks[act_mojibake] = lambda: self.mojibake_requested.emit(col_idx)
        act_col_type = menu.addAction(t("table.menu_col_type"))
        act_col_type.setEnabled(not is_phantom and not is_ro)
        callbacks[act_col_type] = lambda: self.column_type_requested.emit(col_idx)
        act_date_fmt = menu.addAction(t("table.menu_date_fmt"))
        act_date_fmt.setEnabled(not is_phantom and not is_ro)
        callbacks[act_date_fmt] = lambda: self.date_format_requested.emit(col_idx)
        menu.addSeparator()

        if not is_phantom and not is_ro:
            self._add_duplicate_and_move_submenus(menu, col_idx, callbacks)
            menu.addSeparator()

        act_rename = menu.addAction(t("table.menu_rename_col"))
        act_rename.setEnabled(not is_phantom and not is_ro)
        callbacks[act_rename] = lambda: self.rename_column_interactive(col_idx)
        act_insert_left = menu.addAction(t("table.menu_insert_col_left"))
        act_insert_left.setEnabled(not is_phantom and not is_ro)
        callbacks[act_insert_left] = lambda: self.insert_column_interactive(col_idx)
        act_insert_right = menu.addAction(t("table.menu_insert_col_right"))
        act_insert_right.setEnabled(not is_phantom and not is_ro)
        callbacks[act_insert_right] = lambda: self.insert_column_interactive(col_idx + 1)
        menu.addSeparator()

        act_clear = menu.addAction(t("table.menu_clear_contents"))
        act_clear.setEnabled(not is_phantom and not is_ro)
        callbacks[act_clear] = self.clear_selection
        if not is_phantom and not is_ro:
            self._add_delete_cell_submenu(menu, callbacks, fallback_col=col_idx)
        act_del_row = menu.addAction(t("table.menu_delete_row"))
        act_del_row.setEnabled(not is_phantom and not is_ro)
        callbacks[act_del_row] = self.delete_selected_rows
        act_delete = menu.addAction(t("table.menu_delete_col"))
        act_delete.setEnabled(not is_phantom and not is_ro)
        callbacks[act_delete] = lambda: self.delete_column_at(col_idx)
        menu.addSeparator()

        act_hide = menu.addAction(t("table.menu_hide_col"))
        act_hide.setEnabled(not is_phantom)
        callbacks[act_hide] = lambda: self.hide_column(col_idx)
        act_show_all = menu.addAction(t("table.menu_show_all_cols"))
        act_show_all.setEnabled(bool(self._hidden_columns))
        callbacks[act_show_all] = self.show_all_columns
        menu.addSeparator()

        act_freeze = menu.addAction(t("table.menu_freeze_cols"))
        act_freeze.setEnabled(not is_phantom)
        callbacks[act_freeze] = lambda: self.freeze_columns(col_idx + 1)
        act_unfreeze = menu.addAction(t("table.menu_unfreeze_cols"))
        act_unfreeze.setEnabled(self._frozen_column_count > 0)
        callbacks[act_unfreeze] = self.unfreeze_columns

        return menu, callbacks

    def _build_cell_context_menu(
        self, row_idx: int, col_idx: int
    ) -> tuple[_SmartActionMenu, dict[QAction, Callable[[], None]]]:
        """Build the table-cell `_SmartActionMenu` and its action callbacks."""
        menu = _SmartActionMenu(self)
        callbacks: dict[QAction, Callable[[], None]] = {}
        is_phantom_col = self._is_phantom_col(col_idx)
        is_phantom_row = self._is_phantom_row(row_idx)
        is_phantom_cell = is_phantom_col or is_phantom_row

        is_ro = self._is_read_only()
        act_copy = menu.addAction(t("table.menu_copy_shortcut"))
        act_copy.setEnabled(not is_phantom_cell)
        callbacks[act_copy] = self.copy_selection
        act_cut = menu.addAction(t("table.menu_cut_shortcut"))
        act_cut.setEnabled(not is_phantom_cell and not is_ro)
        callbacks[act_cut] = self.cut_selection
        act_paste = menu.addAction(t("table.menu_paste_shortcut"))
        act_paste.setEnabled(not is_ro)
        callbacks[act_paste] = self.paste_from_clipboard
        menu.addSeparator()

        if not is_phantom_col and not is_ro:
            self._add_duplicate_and_move_submenus(menu, col_idx, callbacks)
            menu.addSeparator()

        act_clear = menu.addAction(t("table.menu_clear_contents_shortcut"))
        act_clear.setEnabled(not is_phantom_cell and not is_ro)
        callbacks[act_clear] = self.clear_selection
        if not is_phantom_cell and not is_ro:
            self._add_delete_cell_submenu(
                menu, callbacks, fallback_row=row_idx, fallback_col=col_idx
            )
        act_del_row = menu.addAction(t("table.menu_delete_row"))
        act_del_row.setEnabled(not is_phantom_row and not is_ro)
        callbacks[act_del_row] = lambda: self.delete_selected_rows(fallback_row=row_idx)
        act_del_col = menu.addAction(t("table.menu_delete_col"))
        act_del_col.setEnabled(not is_phantom_col and not is_ro)
        callbacks[act_del_col] = lambda: self.delete_column_at(col_idx)

        menu.addSeparator()
        repair_sub = menu.addMenu(t("table.menu_repair_structure"))
        act_collapse = repair_sub.addAction(t("table.menu_collapse_overlong"))
        act_collapse.setEnabled(not is_phantom_cell and not is_ro)
        callbacks[act_collapse] = lambda: self.collapse_overlong_requested.emit(row_idx, col_idx)
        act_merge_nl = repair_sub.addAction(t("table.menu_merge_newline_row"))
        act_merge_nl.setEnabled(not is_phantom_cell and not is_ro)
        callbacks[act_merge_nl] = lambda: self.merge_newline_row_requested.emit(row_idx, col_idx)

        return menu, callbacks

    @staticmethod
    def _exec_smart_menu(
        menu: _SmartActionMenu,
        callbacks: dict[QAction, Callable[[], None]],
        global_pos: QPoint,
    ) -> None:
        chosen = menu.exec(global_pos)
        default_cb = menu.consume_triggered_default()
        if default_cb is not None:
            default_cb()
        elif chosen is not None and chosen in callbacks:
            callbacks[chosen]()

    def _on_column_header_context_menu(self, pos: QPoint) -> None:
        col_idx = self.horizontalHeader().logicalIndexAt(pos)
        global_pos = self.horizontalHeader().mapToGlobal(pos)
        self._show_column_header_menu(col_idx, global_pos)

    def _on_frozen_header_context_menu(self, pos: QPoint) -> None:
        col_idx = self._frozen_view.horizontalHeader().logicalIndexAt(pos)
        global_pos = self._frozen_view.horizontalHeader().mapToGlobal(pos)
        self._show_column_header_menu(col_idx, global_pos)

    def _on_cell_context_menu(self, pos: QPoint) -> None:
        idx = self.indexAt(pos)
        global_pos = self.viewport().mapToGlobal(pos)
        self._show_cell_context_menu(idx, global_pos)

    def _on_frozen_cell_context_menu(self, pos: QPoint) -> None:
        idx = self._frozen_view.indexAt(pos)
        global_pos = self._frozen_view.viewport().mapToGlobal(pos)
        self._show_cell_context_menu(idx, global_pos)

    def open_context_menu_for_current_cell(self) -> None:
        """Open the cell context menu at the current cell (triggered by Shift+F10 / Menu key)."""
        model = self._get_virtual_model()
        if model is None or model.snapshot is None:
            return
        cur = self.currentIndex()
        if not cur.isValid():
            if model.rowCount() > 0 and model.columnCount() > 0:
                cur = model.index(0, 0)
            else:
                return
        rect = self.visualRect(cur)
        local_pos = rect.center() if rect.isValid() else QPoint(20, 20)
        global_pos = self.viewport().mapToGlobal(local_pos)
        self._show_cell_context_menu(cur, global_pos)

    def _show_column_header_menu(self, col_idx: int, global_pos: QPoint) -> None:
        model = self._get_virtual_model()
        if model is None or model.snapshot is None or col_idx < 0:
            return
        menu, callbacks = self._build_column_header_menu(col_idx)
        self._exec_smart_menu(menu, callbacks, global_pos)

    def _show_cell_context_menu(self, index: QModelIndex, global_pos: QPoint) -> None:
        model = self._get_virtual_model()
        if model is None or model.snapshot is None or not index.isValid():
            return
        # If the right-clicked cell is outside the current selection, focus/select it
        sel_model = self.selectionModel()
        if sel_model is not None and not sel_model.isSelected(index):
            self.setCurrentIndex(index)
        menu, callbacks = self._build_cell_context_menu(index.row(), index.column())
        self._exec_smart_menu(menu, callbacks, global_pos)

    def duplicate_column_at(
        self, col_idx: int, direction: str | None = None
    ) -> None:
        """Duplicate column `col_idx` in O(1) (`right`, `left`, `end`, `start`)."""
        if self._is_read_only():
            return
        model = self._get_virtual_model()
        engine = self._get_engine()
        if model is None or engine is None or model.snapshot is None:
            return
        snap = model.snapshot
        if not (0 <= col_idx < len(snap.columns)):
            return
        resolved_dir = (
            direction if direction in self._col_dir_labels() else self._last_duplicate_dir
        )
        self._last_duplicate_dir = resolved_dir

        col_id = snap.columns[col_idx].col_id
        if resolved_dir == "right":
            target_idx = col_idx + 1
        elif resolved_dir == "left":
            target_idx = col_idx
        elif resolved_dir == "start":
            target_idx = 0
        else:  # "end"
            target_idx = len(snap.columns)

        new_snap = engine.duplicate_column(col_id, target_idx=target_idx)
        self._apply_snapshot_to_model(new_snap)

    def move_column_at(
        self, col_idx: int, direction: str | None = None
    ) -> None:
        """Move column `col_idx` in O(1) (`right`, `left`, `end`, `start`)."""
        if self._is_read_only():
            return
        model = self._get_virtual_model()
        engine = self._get_engine()
        if model is None or engine is None or model.snapshot is None:
            return
        snap = model.snapshot
        n_cols = len(snap.columns)
        if not (0 <= col_idx < n_cols):
            return
        resolved_dir = direction if direction in self._col_dir_labels() else self._last_move_dir
        self._last_move_dir = resolved_dir

        col_ids = [c.col_id for c in snap.columns]
        cid = col_ids.pop(col_idx)
        if resolved_dir == "right":
            new_idx = min(n_cols - 1, col_idx + 1)
        elif resolved_dir == "left":
            new_idx = max(0, col_idx - 1)
        elif resolved_dir == "start":
            new_idx = 0
        else:  # "end"
            new_idx = n_cols - 1
        col_ids.insert(new_idx, cid)

        new_snap = engine.reorder_columns(col_ids)
        self._apply_snapshot_to_model(new_snap)

    def delete_cells_shift_selection(
        self,
        direction: str | None = None,
        fallback_row: int | None = None,
        fallback_col: int | None = None,
    ) -> None:
        """Delete selected cells and shift neighboring cells (`up`, `down`, `left`, `right`)."""
        if self._is_read_only():
            return
        engine = self._get_engine()
        model = self._get_virtual_model()
        if engine is None or model is None or model.snapshot is None:
            return
        snap = model.snapshot
        if snap.visible_rows <= 0 or not snap.columns:
            return

        shift_labels = self._cell_shift_labels()
        resolved_dir = (
            direction if direction in shift_labels else self._last_delete_cell_dir
        )
        self._last_delete_cell_dir = resolved_dir

        ranges = self._selected_ranges()
        if ranges:
            top = min(r.top() for r in ranges)
            bottom = max(r.bottom() for r in ranges)
            left = min(r.left() for r in ranges)
            right = max(r.right() for r in ranges)
            if len(ranges) > 1:
                # Never collapse disjoint selections into a bounding box deleting unselected cells
                covered_cells: set[tuple[int, int]] = set()
                bbox_area = (bottom - top + 1) * (right - left + 1)
                is_contiguous = False
                if bbox_area <= 50_000:
                    for rng in ranges:
                        for rr in range(rng.top(), rng.bottom() + 1):
                            for cc in range(rng.left(), rng.right() + 1):
                                covered_cells.add((rr, cc))
                    is_contiguous = len(covered_cells) == bbox_area
                if not is_contiguous:
                    QMessageBox.information(
                        self,
                        t("table.disjoint_delete_cells_title"),
                        t("table.disjoint_delete_cells_msg"),
                    )
                    return
        elif fallback_row is not None and fallback_col is not None:
            top = bottom = fallback_row
            left = right = fallback_col
        else:
            return

        if top >= snap.visible_rows or left >= len(snap.columns):
            return

        top = max(0, min(top, snap.visible_rows - 1))
        bottom = max(top, min(bottom, snap.visible_rows - 1))
        col_ids = [
            snap.columns[c].col_id
            for c in range(max(0, left), min(len(snap.columns), right + 1))
            if not self.isColumnHidden(c)
        ]
        if not col_ids:
            return

        row_slice = slice(top, bottom + 1)
        if resolved_dir == "up":
            est_cells = (snap.visible_rows - top) * len(col_ids)
        elif resolved_dir == "down":
            est_cells = (bottom + 1) * len(col_ids)
        elif resolved_dir == "left":
            est_cells = (bottom - top + 1) * max(1, len(snap.columns) - left)
        else:
            est_cells = (bottom - top + 1) * (right + 1)

        dir_label = shift_labels[resolved_dir][1]
        self._execute_engine_op(
            title=t("table.delete_cells_title"),
            message=f"{dir_label}...",
            estimated_cells=est_cells,
            fn=lambda cancel, progress: engine.delete_cells_shift(
                row_slice,
                col_ids,
                resolved_dir,  # type: ignore[arg-type]
                cancel=cancel,
                progress=progress,
            ),
        )

    def rename_column_interactive(self, col_idx: int) -> None:
        if self._is_read_only():
            return
        model = self._get_virtual_model()
        engine = self._get_engine()
        if model is None or engine is None or model.snapshot is None:
            return
        if not (0 <= col_idx < len(model.snapshot.columns)):
            return
        col_ref = model.snapshot.columns[col_idx]
        new_name, ok = QInputDialog.getText(
            self,
            t("table.rename_col_title"),
            t("table.rename_col_label"),
            text=col_ref.name,
        )
        if ok and new_name.strip():
            self.commit_header_rename(col_idx, new_name.strip())

    def insert_column_interactive(self, at_idx: int) -> None:
        if self._is_read_only():
            return
        model = self._get_virtual_model()
        engine = self._get_engine()
        if model is None or engine is None or model.snapshot is None:
            return
        default_name = f"{t('common.column_prefix')}_{len(model.snapshot.columns) + 1}"
        name, ok = QInputDialog.getText(
            self,
            t("table.insert_col_title"),
            t("table.insert_col_label"),
            text=default_name,
        )
        if ok and name.strip():
            snap = engine.insert_column(at_idx, name.strip())
            self._apply_snapshot_to_model(snap)

    def delete_column_at(self, col_idx: int) -> None:
        if self._is_read_only():
            return
        model = self._get_virtual_model()
        engine = self._get_engine()
        if model is None or engine is None or model.snapshot is None:
            return
        snap0 = model.snapshot
        if not (0 <= col_idx < len(snap0.columns)):
            return
        col_id = snap0.columns[col_idx].col_id
        dropped_filtered_or_sorted = any(f.col_id == col_id for f in snap0.active_filters) or any(
            s.col_id == col_id for s in snap0.active_sorts
        )
        has_other_rules = any(f.col_id != col_id for f in snap0.active_filters) or any(
            s.col_id != col_id for s in snap0.active_sorts
        )
        if dropped_filtered_or_sorted and has_other_rules:
            self._execute_engine_op(
                title=t("table.menu_delete_col"),
                message=t("tasks.filter_sort_init"),
                estimated_cells=snap0.total_rows,
                fn=lambda _cancel, _progress: engine.delete_columns([col_id]),
            )
            return
        snap = engine.delete_columns([col_id])
        self._apply_snapshot_to_model(snap)

    def _build_row_header_menu(
        self, row_idx: int
    ) -> tuple[QMenu, dict[QAction, Callable[[], None]]]:
        """Build the vertical row-header context menu (disabling actions on phantom rows)."""
        is_phantom = self._is_phantom_row(row_idx)
        menu = QMenu(self)
        callbacks: dict[QAction, Callable[[], None]] = {}

        is_ro = self._is_read_only()
        act_insert_above = menu.addAction(t("table.menu_insert_rows_above"))
        act_insert_above.setEnabled(not is_phantom and not is_ro)
        callbacks[act_insert_above] = lambda: self.insert_rows_interactive(row_idx)

        act_insert_below = menu.addAction(t("table.menu_insert_rows_below"))
        act_insert_below.setEnabled(not is_phantom and not is_ro)
        callbacks[act_insert_below] = lambda: self.insert_rows_interactive(row_idx + 1)

        menu.addSeparator()
        act_promote_above = menu.addAction(t("table.menu_promote_header_delete_above"))
        act_promote_above.setEnabled(not is_phantom and not is_ro)
        callbacks[act_promote_above] = lambda: (
            self.promote_row_to_header_at(row_idx, delete_above=True),
            None,
        )[1]

        act_promote_only = menu.addAction(t("table.menu_promote_header_only"))
        act_promote_only.setEnabled(not is_phantom and not is_ro)
        callbacks[act_promote_only] = lambda: (
            self.promote_row_to_header_at(row_idx, delete_above=False),
            None,
        )[1]

        menu.addSeparator()
        act_delete = menu.addAction(t("table.menu_delete_selected_rows"))
        act_delete.setEnabled(not is_phantom and not is_ro)
        callbacks[act_delete] = lambda: self.delete_selected_rows(fallback_row=row_idx)
        return menu, callbacks

    def _build_header_row_corner_menu(
        self,
    ) -> tuple[QMenu, dict[QAction, Callable[[], None]]]:
        """Build the context menu for the pinned header row badge (`H`)."""
        menu = QMenu(self)
        callbacks: dict[QAction, Callable[[], None]] = {}
        vmodel = self._get_virtual_model()
        snap = vmodel.snapshot if vmodel is not None else None
        has_cols = snap is not None and bool(snap.columns)
        is_ro = self._is_read_only()

        act_demote = menu.addAction(t("table.menu_demote_header_to_row"))
        act_demote.setEnabled(has_cols and not is_ro)
        callbacks[act_demote] = lambda: (self.demote_header_to_row(), None)[1]

        act_del_hdr = menu.addAction(t("table.menu_delete_header_row"))
        act_del_hdr.setEnabled(has_cols and not is_ro)
        callbacks[act_del_hdr] = lambda: (self.delete_header_row(), None)[1]

        menu.addSeparator()
        act_af = menu.addAction(t("menu.actions.autofilter"))
        act_af.setCheckable(True)
        act_af.setChecked(self._autofilter_enabled)
        callbacks[act_af] = lambda: self.set_autofilter_enabled(not self._autofilter_enabled)
        return menu, callbacks

    def _show_header_row_corner_menu(self, global_pos: QPoint) -> None:
        vmodel = self._get_virtual_model()
        if vmodel is None or vmodel.snapshot is None:
            return
        menu, callbacks = self._build_header_row_corner_menu()
        chosen = menu.exec(global_pos)
        if chosen is not None and chosen in callbacks:
            callbacks[chosen]()

    def promote_row_to_header_at(self, row_idx: int, *, delete_above: bool = False) -> bool:
        """Promote visual row `row_idx` to column headers (optionally removing rows above)."""
        if self._is_read_only():
            return False
        engine = self._get_engine()
        model = self._get_virtual_model()
        if engine is None or model is None or model.snapshot is None:
            return False
        snap = model.snapshot
        if not snap.columns or not (0 <= row_idx < snap.visible_rows):
            return False

        def _after_apply() -> None:
            self._has_header_mode = True
            self._update_header_bars()
            self.header_renamed.emit()

        self._execute_engine_op(
            title=t("table.promote_header_title"),
            message=t("table.promote_header_msg", row=row_idx + 1),
            estimated_cells=snap.total_rows,
            fn=lambda cancel, progress: engine.promote_row_to_header(
                row_idx,
                delete_above=delete_above,
                cancel=cancel,
                progress=progress,
            ),
            on_applied=_after_apply,
        )
        return True

    def demote_header_to_row(self) -> bool:
        """Insert current header names as data row 0 and reset column names to generic names."""
        if self._is_read_only():
            return False
        engine = self._get_engine()
        model = self._get_virtual_model()
        if engine is None or model is None or model.snapshot is None or not model.snapshot.columns:
            return False

        def _after_apply() -> None:
            self._has_header_mode = False
            self._update_header_bars()
            self.header_renamed.emit()

        self._execute_engine_op(
            title=t("table.demote_header_title"),
            message=t("table.demote_header_msg"),
            estimated_cells=model.snapshot.total_rows,
            fn=lambda _cancel, _progress: engine.demote_header_to_row(),
            on_applied=_after_apply,
        )
        return True

    def delete_header_row(self) -> bool:
        """Delete the header row by promoting data row 0 (or resetting names if table is empty)."""
        if self._is_read_only():
            return False
        model = self._get_virtual_model()
        if model is None or model.snapshot is None or not model.snapshot.columns:
            return False
        snap = model.snapshot
        if snap.visible_rows > 0:
            return self.promote_row_to_header_at(0, delete_above=False)
        prefix = t("common.column_prefix")
        renames = {i: f"{prefix}_{i + 1}" for i in range(len(snap.columns))}
        if model.rename_columns(renames):
            self._update_header_bars()
            self.header_renamed.emit()
            return True
        return False

    def _on_row_header_context_menu(self, pos: QPoint) -> None:
        model = self._get_virtual_model()
        if model is None or model.snapshot is None:
            return
        row_idx = self.verticalHeader().logicalIndexAt(pos)
        if row_idx < 0:
            return

        menu, callbacks = self._build_row_header_menu(row_idx)
        chosen = menu.exec(self.verticalHeader().mapToGlobal(pos))
        if chosen is not None and chosen in callbacks:
            callbacks[chosen]()

    def insert_rows_interactive(self, at_row: int) -> None:
        if self._is_read_only():
            return
        engine = self._get_engine()
        model = self._get_virtual_model()
        if engine is None:
            return
        count, ok = QInputDialog.getInt(
            self,
            t("table.insert_rows_title"),
            t("table.insert_rows_label"),
            1,
            1,
            1_000_000,
        )
        if ok and count > 0:
            total_rows = (
                model.snapshot.total_rows
                if model is not None and model.snapshot is not None
                else 0
            )
            self._execute_engine_op(
                title=t("table.insert_rows_title"),
                message=t("table.insert_rows_msg", count=count),
                estimated_cells=max(count, total_rows),
                fn=lambda cancel, progress: engine.insert_rows(at_row, count),
            )

    def insert_rows_above_selection(self) -> None:
        """Insert N empty rows above the topmost selected row (N = selected row count, Ctrl++)."""
        if self._is_read_only():
            return
        engine = self._get_engine()
        model = self._get_virtual_model()
        if engine is None or model is None or model.snapshot is None:
            return
        ranges = self._selected_ranges()
        if not ranges:
            return
        row_spans = [
            (max(0, r.top()), min(model.snapshot.visible_rows - 1, r.bottom()))
            for r in ranges
            if r.top() < model.snapshot.visible_rows
        ]
        row_slices = _merge_row_slices(row_spans)
        if not row_slices:
            return
        at_row = row_slices[0].start
        count = max(1, sum(sl.stop - sl.start for sl in row_slices))
        self._execute_engine_op(
            title=t("table.insert_rows_title"),
            message=t("table.insert_rows_msg", count=count),
            estimated_cells=max(count, model.snapshot.total_rows),
            fn=lambda cancel, progress: engine.insert_rows(at_row, count),
        )

    def fill_down_selection(self) -> None:
        """LibreOffice Calc Ctrl+D: fill top row of selection down (or copy row above if 1 row)."""
        if self._is_read_only():
            return
        engine = self._get_engine()
        model = self._get_virtual_model()
        if engine is None or model is None or model.snapshot is None:
            return
        ranges = self._selected_ranges()
        if not ranges:
            return
        snap = model.snapshot
        if snap.visible_rows <= 0 or not snap.columns:
            return

        # Build per-block fill specs clamped to real rows so disjoint multi-range selections
        # never collapse into a bounding box overwriting unselected cells.
        grouped_ops: dict[tuple[int, int, int, int], list[int]] = {}
        for r in ranges:
            top = max(0, r.top())
            if top >= snap.visible_rows:
                continue
            bottom = min(r.bottom(), snap.visible_rows - 1)
            if bottom < top:
                continue
            c_indices = [
                c
                for c in range(max(0, r.left()), min(len(snap.columns), r.right() + 1))
                if not self.isColumnHidden(c)
            ]
            if not c_indices:
                continue
            if bottom > top:
                src_start, src_stop = top, top + 1
                tgt_start, tgt_stop = top + 1, bottom + 1
            elif top > 0:
                src_start, src_stop = top - 1, top
                tgt_start, tgt_stop = top, top + 1
            else:
                continue
            key = (src_start, src_stop, tgt_start, tgt_stop)
            grouped_ops.setdefault(key, []).extend(c_indices)

        fill_ops: list[tuple[slice, slice, list[str]]] = []
        est_cells = 0
        for (s0, s1, t0, t1), raw_cols in grouped_ops.items():
            uniq_cols = sorted(set(raw_cols))
            cids = [snap.columns[c].col_id for c in uniq_cols]
            if not cids:
                continue
            fill_ops.append((slice(s0, s1), slice(t0, t1), cids))
            est_cells += (t1 - t0) * len(cids)

        if not fill_ops:
            return

        def _apply_fill_ops(
            cancel: CancelToken, progress: Callable[[int, str], None]
        ) -> TableSnapshot:
            cur_snap = snap
            steps_done = 0
            try:
                for src_s, tgt_s, cids in fill_ops:
                    cancel.raise_if_cancelled()
                    cur_snap = engine.auto_fill(
                        source_rows=src_s,
                        target_rows=tgt_s,
                        col_ids=cids,
                        cancel=cancel,
                        progress=progress,
                        copy_only=True,  # Calc Ctrl+D copies
                    )
                    steps_done += 1
            except BaseException:
                for _ in range(steps_done):
                    engine.undo()
                raise
            return cur_snap

        self._execute_engine_op(
            title=t("table.fill_down_title"),
            message=t("table.fill_down_msg", count=est_cells),
            estimated_cells=est_cells,
            fn=_apply_fill_ops,
        )

    def fill_right_selection(self) -> None:
        """LibreOffice Calc Ctrl+R: fill leftmost column right (or copy column left if 1 col)."""
        if self._is_read_only():
            return
        engine = self._get_engine()
        model = self._get_virtual_model()
        if engine is None or model is None or model.snapshot is None:
            return
        ranges = self._selected_ranges()
        if not ranges:
            return
        snap = model.snapshot
        top = min(r.top() for r in ranges)
        bottom = max(r.bottom() for r in ranges)
        if top >= snap.visible_rows:
            return
        bottom = min(bottom, snap.visible_rows - 1)
        vis_cols = sorted(
            {
                c
                for r in ranges
                for c in range(r.left(), r.right() + 1)
                if 0 <= c < len(snap.columns) and not self.isColumnHidden(c)
            }
        )
        if not vis_cols:
            return

        if len(vis_cols) >= 2:
            src_col_idx = vis_cols[0]
            dst_col_indices = vis_cols[1:]
        else:
            # Single column selected: copy from the nearest visible column to the left
            target_c = vis_cols[0]
            prev_c = next(
                (c for c in range(target_c - 1, -1, -1) if not self.isColumnHidden(c)),
                -1,
            )
            if prev_c < 0:
                return
            src_col_idx = prev_c
            dst_col_indices = [target_c]

        src_col_id = snap.columns[src_col_idx].col_id
        dst_col_ids = [snap.columns[c].col_id for c in dst_col_indices]
        col_deltas = [c - src_col_idx for c in dst_col_indices]
        row_count = bottom - top + 1
        est_cells = row_count * len(dst_col_ids)

        self._execute_engine_op(
            title=t("table.fill_right_title"),
            message=t("table.fill_right_msg", count=est_cells),
            estimated_cells=est_cells,
            fn=lambda cancel, progress: engine._fill_right_columns(  # noqa: SLF001
                src_col_id=src_col_id,
                dst_col_ids=dst_col_ids,
                row_slice=slice(top, bottom + 1),
                col_deltas=col_deltas,
                cancel=cancel,
                progress=progress,
            ),
        )

    def goto_cell_or_row_detailed(self, spec: str) -> tuple[bool, str | None]:
        """Jump to a 1-based row number, cell ref, or column; return `(ok, status_hint)`.

        In filter-only mode (active filter without active sort), row numbers resolve against
        unfiltered 1-based row numbers in O(log N). When the target row is hidden by the filter,
        navigates to the nearest visible row and returns a localized statusbar message.
        """
        model = self.model()
        if model is None or model.rowCount() <= 0 or model.columnCount() <= 0:
            return False, None
        text = spec.strip().replace("$", "")
        if not text:
            return False, None

        cur = self.currentIndex()
        cur_row = cur.row() if cur.isValid() else 0
        cur_col = cur.column() if cur.isValid() else 0

        m = re.fullmatch(r"([A-Za-z]*)(\d*)", text)
        if not m:
            return False, None
        col_part, row_part = m.group(1), m.group(2)
        if not col_part and not row_part:
            return False, None

        target_col = cur_col
        if col_part:
            col_num = 0
            for ch in col_part.upper():
                col_num = col_num * 26 + (ord(ch) - ord("A") + 1)
            target_col = max(0, min(col_num - 1, model.columnCount() - 1))

        target_row = cur_row
        status_hint: str | None = None
        if row_part:
            requested_row_1based = int(row_part)
            vmodel = self._get_virtual_model()
            if vmodel is not None and vmodel.is_filtered_unsorted:
                if vmodel.data_row_count <= 0:
                    target_row = 0
                    status_hint = t("goto.row_filtered_empty", target=requested_row_1based)
                else:
                    vis_row, exact, actual_1based = (
                        vmodel.engine.find_visual_row_for_unfiltered_row(requested_row_1based)
                    )
                    if vis_row < 0:
                        target_row = 0
                        status_hint = t("goto.row_filtered_empty", target=requested_row_1based)
                    else:
                        target_row = vis_row
                        if not exact:
                            status_hint = t(
                                "goto.row_filtered_nearest",
                                target=requested_row_1based,
                                actual=actual_1based,
                            )
            else:
                target_row = max(0, min(requested_row_1based - 1, model.rowCount() - 1))

        self._navigate_to_cell(target_row, target_col, extend_selection=False)
        return True, status_hint

    def goto_cell_or_row(self, spec: str) -> bool:
        """Jump to a 1-based row number ('500000'), cell ref ('C500', '$AA$10'), or column ('C')."""
        ok, _status_hint = self.goto_cell_or_row_detailed(spec)
        return ok

    def delete_selected_rows(self, fallback_row: int | None = None) -> None:
        if self._is_read_only():
            return
        engine = self._get_engine()
        model = self._get_virtual_model()
        if engine is None or model is None or model.snapshot is None:
            return

        snap = model.snapshot
        ranges = self._selected_ranges()
        row_spans = [
            (max(0, r.top()), min(snap.visible_rows - 1, r.bottom()))
            for r in ranges
            if r.top() < snap.visible_rows
        ]
        if fallback_row is not None and 0 <= fallback_row < snap.visible_rows:
            in_selection = any(s <= fallback_row <= e for s, e in row_spans)
            if not in_selection:
                row_spans = [(fallback_row, fallback_row)]

        row_slices = _merge_row_slices(row_spans)
        if not row_slices:
            return

        total_del = sum(sl.stop - sl.start for sl in row_slices)
        self._execute_engine_op(
            title=t("table.delete_rows_title"),
            message=t("table.delete_rows_msg", count=total_del),
            estimated_cells=max(total_del, snap.total_rows),
            fn=lambda cancel, progress: engine.delete_visual_rows(
                row_slices, cancel=cancel, progress=progress
            ),
        )
