"""Friendly 'Formula detected' prompt when typing `=...` manually into a grid cell."""

from __future__ import annotations

from typing import Literal

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from csv_editor.i18n import t

FormulaDetectedChoice = Literal["open_wizard", "save_as_text", "cancel"]


class FormulaDetectedDialog(QDialog):
    """Compact dialog asking whether to open the Formula Assistant or save `=...` as plain text."""

    def __init__(
        self,
        formula_preview: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._choice: FormulaDetectedChoice = "save_as_text"

        self.setWindowTitle(t("dialogs.formula_detected.title"))
        self.setMinimumWidth(440)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        root = QVBoxLayout(self)
        root.setSpacing(10)

        short_formula = (
            f"{formula_preview[:60]}…" if len(formula_preview) > 60 else formula_preview
        )
        self.message_label = QLabel(
            t("dialogs.formula_detected.msg", formula=short_formula),
            self,
        )
        self.message_label.setTextFormat(Qt.TextFormat.PlainText)
        self.message_label.setWordWrap(True)
        root.addWidget(self.message_label)

        self.dont_show_again_check = QCheckBox(
            t("dialogs.formula_detected.dont_show_again"), self
        )
        root.addWidget(self.dont_show_again_check)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)

        self.save_as_text_btn = QPushButton(
            t("dialogs.formula_detected.save_as_text_btn"), self
        )
        self.save_as_text_btn.clicked.connect(self._on_save_as_text)

        self.open_wizard_btn = QPushButton(
            t("dialogs.formula_detected.open_wizard_btn"), self
        )
        self.open_wizard_btn.setDefault(True)
        self.open_wizard_btn.clicked.connect(self._on_open_wizard)

        btn_row.addWidget(self.save_as_text_btn)
        btn_row.addWidget(self.open_wizard_btn)
        root.addLayout(btn_row)

    @property
    def choice(self) -> FormulaDetectedChoice:
        return self._choice

    @property
    def dont_show_again(self) -> bool:
        return self.dont_show_again_check.isChecked()

    def _on_open_wizard(self) -> None:
        self._choice = "open_wizard"
        self.accept()

    def _on_save_as_text(self) -> None:
        self._choice = "save_as_text"
        self.accept()

    def reject(self) -> None:
        self._choice = "save_as_text"
        super().reject()
