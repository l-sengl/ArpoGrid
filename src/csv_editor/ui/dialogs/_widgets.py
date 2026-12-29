"""Shared lightweight UI widgets for dialogs (no pyarrow imports).

Provides `LazyPopupComboBox` to avoid Qt 6 Windows 20-ms `PreciseTimer` cascades
triggered by `QComboBox.setSizeAdjustPolicy()` / `setMinimumContentsLength()` and
eager `combo.view()` instantiation across wide tables (40-200+ columns).
"""

from __future__ import annotations

import codecs

from PySide6.QtCore import QSize
from PySide6.QtWidgets import QComboBox, QWidget

from csv_editor.engine.types import ConcreteLineTerminator
from csv_editor.i18n import t


def is_valid_text_encoding(encoding: str) -> bool:
    """Return True iff `encoding` resolves to a valid Python text codec (rejecting hex/base64)."""
    name = encoding.strip()
    if not name:
        return False
    try:
        info = codecs.lookup(name)
    except LookupError:
        return False
    if not bool(getattr(info, "_is_text_encoding", True)):
        return False
    try:
        "".encode(name)
    except (LookupError, TypeError, ValueError):
        return False
    return True

EXPORT_ENCODINGS: tuple[str, ...] = (
    "utf-8",
    "utf-8-sig",
    "cp1252",
    "iso-8859-1",
    "utf-16",
)


def get_delimiter_presets() -> tuple[tuple[str, str], ...]:
    """Standard delimiter presets for Import Wizard, Export Dialog, and Settings Dialog."""
    return (
        (t("common.delimiters.semicolon"), ";"),
        (t("common.delimiters.comma"), ","),
        (t("common.delimiters.tab"), "\t"),
        (t("common.delimiters.pipe"), "|"),
        (t("common.delimiters.other"), "__custom__"),
    )


def get_text_to_cols_delimiter_presets() -> tuple[tuple[str, str | None], ...]:
    """Delimiter presets for the Text-to-Columns assistant."""
    return (
        (t("common.delimiters.comma"), ","),
        (t("common.delimiters.semicolon"), ";"),
        (t("common.delimiters.tab"), "\t"),
        (t("common.delimiters.hyphen"), "-"),
        (t("common.delimiters.space"), " "),
        (t("common.delimiters.pipe"), "|"),
        (t("common.delimiters.custom"), None),
    )


def get_import_date_target_formats() -> tuple[tuple[str, str], ...]:
    """Target date format options shared by Import Wizard and Settings Dialog."""
    return (
        (t("common.import_date_formats.iso"), "YYYY-MM-DD"),
        (t("common.import_date_formats.de"), "TT.MM.JJJJ"),
        (t("common.import_date_formats.us"), "MM/TT/JJJJ"),
        (t("common.import_date_formats.iso_ts"), "JJJJ-MM-TT HH:MM:SS"),
        (t("common.import_date_formats.de_ts"), "TT.MM.JJJJ HH:MM:SS"),
    )


def get_export_quote_options() -> tuple[tuple[str, str], ...]:
    """Export quoting options shared by Export Dialog and Settings Dialog."""
    return (
        (t("common.quotes.double"), '"'),
        (t("common.quotes.single"), "'"),
        (t("common.quotes.none"), ""),
    )


def get_export_eol_options() -> tuple[tuple[str, ConcreteLineTerminator], ...]:
    """Export line-ending options shared by Export Dialog and Settings Dialog."""
    return (
        (t("common.eol.crlf_desc"), "\r\n"),
        (t("common.eol.lf_desc"), "\n"),
        (t("common.eol.cr_desc"), "\r"),
    )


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
