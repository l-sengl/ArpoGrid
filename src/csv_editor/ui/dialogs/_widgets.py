"""Shared lightweight UI widgets for dialogs (no pyarrow imports).

Provides `LazyPopupComboBox` to avoid Qt 6 Windows 20-ms `PreciseTimer` cascades
triggered by `QComboBox.setSizeAdjustPolicy()` / `setMinimumContentsLength()` and
eager `combo.view()` instantiation across wide tables (40-200+ columns).
"""

from __future__ import annotations

from PySide6.QtCore import QSize
from PySide6.QtWidgets import QComboBox, QWidget


class LazyPopupComboBox(QComboBox):
    """QComboBox with lazy popup width sizing and zero 20-ms PreciseTimer overhead."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        popup_min_width: int = 220,
        min_hint_width: int | None = None,
    ) -> None:
        super().__init__(parent)
        self._popup_min_width = max(0, int(popup_min_width))
        self._min_hint_width = min_hint_width

    @property
    def popup_min_width(self) -> int:
        return self._popup_min_width

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        hint = super().minimumSizeHint()
        if self._min_hint_width is not None:
            return QSize(self._min_hint_width, hint.height())
        return hint

    def sizeHint(self) -> QSize:  # noqa: N802
        hint = super().sizeHint()
        if self._min_hint_width is not None:
            return QSize(self._min_hint_width, hint.height())
        return hint

    def showPopup(self) -> None:  # noqa: N802
        if self._popup_min_width > 0:
            view = self.view()
            if view is not None:
                view.setMinimumWidth(max(self.width(), self._popup_min_width))
        super().showPopup()
