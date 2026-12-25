"""LibreOffice Calc-style Formula Bar: [Cell Address] [fx | py] [Input]."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from csv_editor.engine.types import excel_col_name
from csv_editor.i18n import t
from csv_editor.ui._text_safety import safe_tooltip


class FormulaBar(QWidget):
    """Formula bar above the spreadsheet grid for editing values, Calc formulas, or Python."""

    # (mode: 'fx' | 'py', text: str)
    commit_requested = Signal(str, str)
    # (mode: 'fx' | 'py', text: str, col_delta: int) — emitted on Tab (+1) / Shift+Tab (-1)
    commit_and_advance_requested = Signal(str, str, int)
    cancel_requested = Signal()
    open_python_dialog_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._original_text: str = ""
        self._last_error_hint: str | None = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 3, 4, 3)
        layout.setSpacing(6)

        self.address_label = QLabel("—", self)
        self.address_label.setMinimumWidth(84)
        self.address_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.address_label.setStyleSheet(
            "QLabel { border: 1px solid palette(mid); border-radius: 3px; "
            "background-color: palette(base); font-weight: bold; padding: 2px; }"
        )

        self.mode_combo = QComboBox(self)
        self.mode_combo.addItem(t("formula_bar.mode_fx"), "fx")
        self.mode_combo.addItem(t("formula_bar.mode_py"), "py")
        self.mode_combo.setFixedWidth(96)
        self.mode_combo.currentIndexChanged.connect(self._update_placeholder)

        self.input_edit = QLineEdit(self)
        self.input_edit.returnPressed.connect(self._on_commit)
        self.input_edit.installEventFilter(self)

        self.apply_btn = QPushButton("✓", self)
        self.apply_btn.setFixedWidth(28)
        self.apply_btn.setToolTip(t("formula_bar.apply_tooltip"))
        self.apply_btn.clicked.connect(self._on_commit)

        self.calc_dialog_btn = QPushButton(t("formula_bar.calc_column_btn"), self)
        self.calc_dialog_btn.setToolTip(t("formula_bar.calc_column_tooltip"))
        self.calc_dialog_btn.clicked.connect(self.open_python_dialog_requested)

        layout.addWidget(self.address_label)
        layout.addWidget(self.mode_combo)
        layout.addWidget(self.input_edit, 1)
        layout.addWidget(self.apply_btn)
        layout.addWidget(self.calc_dialog_btn)

        self._update_placeholder()

    @property
    def current_mode(self) -> str:
        return str(self.mode_combo.currentData())

    def set_cell_context(
        self,
        row: int,
        col: int,
        display_or_formula: str,
        *,
        display_row_1based: int | None = None,
        address_text: str | None = None,
        address_tooltip: str = "",
    ) -> None:
        """Update the cell address badge and input field when the active cell changes."""
        if row < 0 or col < 0:
            self.address_label.setText("—")
            self.address_label.setToolTip("")
            self._original_text = ""
            self.input_edit.setText("")
            self.set_error_hint(None)
            return
        if address_text is not None:
            self.address_label.setText(address_text)
        else:
            row_num = display_row_1based if display_row_1based is not None else (row + 1)
            self.address_label.setText(f"{excel_col_name(col)}{row_num}")
        self.address_label.setToolTip(safe_tooltip(address_tooltip) if address_tooltip else "")
        self._original_text = display_or_formula
        self.input_edit.setText(display_or_formula)

    def set_error_hint(self, message: str | None) -> None:
        """Highlight the formula input and show a clear tooltip when a formula has an error."""
        norm = message if message else None
        if norm == self._last_error_hint:
            return
        self._last_error_hint = norm
        if norm:
            self.input_edit.setStyleSheet("QLineEdit { border: 1px solid #C62828; }")
            self.input_edit.setToolTip(safe_tooltip(norm))
        else:
            self.input_edit.setStyleSheet("")
            self.input_edit.setToolTip("")

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if obj is self.input_edit and event.type() == QEvent.Type.KeyPress:
            if isinstance(event, QKeyEvent):
                key = event.key()
                if key == Qt.Key.Key_Escape:
                    self.input_edit.setText(self._original_text)
                    self.cancel_requested.emit()
                    return True
                if key == Qt.Key.Key_Tab:
                    self.commit_and_advance_requested.emit(
                        self.current_mode, self.input_edit.text(), 1
                    )
                    return True
                if key == Qt.Key.Key_Backtab:
                    self.commit_and_advance_requested.emit(
                        self.current_mode, self.input_edit.text(), -1
                    )
                    return True
        return super().eventFilter(obj, event)

    def _update_placeholder(self) -> None:
        if self.current_mode == "py":
            self.input_edit.setPlaceholderText(t("formula_bar.placeholder_py"))
        else:
            self.input_edit.setPlaceholderText(t("formula_bar.placeholder_fx"))

    def _on_commit(self) -> None:
        self.commit_requested.emit(self.current_mode, self.input_edit.text())
