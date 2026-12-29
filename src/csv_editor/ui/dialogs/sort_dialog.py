"""Multi-column sorting dialog allowing arbitrary sort levels."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine.types import ColumnRef, SortSpec, excel_col_name
from csv_editor.i18n import t


class _SortLevelRow(QWidget):
    """Single sort key row: Column selector, Asc/Desc direction, Nulls-last, Remove button."""

    def __init__(
        self,
        columns: Sequence[ColumnRef],
        on_remove: Callable[[_SortLevelRow], None],
        initial: SortSpec | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)

        self.col_combo = QComboBox(self)
        for idx, col in enumerate(columns):
            self.col_combo.addItem(f"{excel_col_name(idx)}: {col.name}", col.col_id)

        self.dir_combo = QComboBox(self)
        self.dir_combo.addItem(t("dialogs.sort.asc"), False)
        self.dir_combo.addItem(t("dialogs.sort.desc"), True)

        self.nulls_last_check = QCheckBox(t("dialogs.sort.nulls_last"), self)
        self.nulls_last_check.setChecked(True)

        self.remove_btn = QPushButton("✕", self)
        self.remove_btn.setFixedWidth(28)
        self.remove_btn.setToolTip(t("dialogs.sort.remove_level_tooltip"))
        self.remove_btn.clicked.connect(lambda: on_remove(self))

        layout.addWidget(self.col_combo, 2)
        layout.addWidget(self.dir_combo, 2)
        layout.addWidget(self.nulls_last_check)
        layout.addWidget(self.remove_btn)

        if initial is not None:
            for idx in range(self.col_combo.count()):
                if self.col_combo.itemData(idx) == initial.col_id:
                    self.col_combo.setCurrentIndex(idx)
                    break
            self.dir_combo.setCurrentIndex(1 if initial.descending else 0)
            self.nulls_last_check.setChecked(initial.nulls_last)

    def to_sort_spec(self) -> SortSpec:
        return SortSpec(
            col_id=str(self.col_combo.currentData()),
            descending=bool(self.dir_combo.currentData()),
            nulls_last=self.nulls_last_check.isChecked(),
        )


class SortDialog(QDialog):
    """Dialog for configuring multi-column sorting (arbitrary number of sort levels)."""

    def __init__(
        self,
        columns: Sequence[ColumnRef],
        existing_sorts: Sequence[SortSpec] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._columns = list(columns)
        self._rows: list[_SortLevelRow] = []

        self.setWindowTitle(t("dialogs.sort.title"))
        self.setMinimumWidth(520)
        self.setMinimumHeight(300)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        root = QVBoxLayout(self)
        root.setSpacing(8)

        header_lbl = QLabel(t("dialogs.sort.order_label"), self)
        root.addWidget(header_lbl)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        self._container = QWidget(scroll)
        self._levels_layout = QVBoxLayout(self._container)
        self._levels_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll.setWidget(self._container)
        root.addWidget(scroll, 1)

        add_row = QHBoxLayout()
        self._add_btn = QPushButton(t("dialogs.sort.add_level"), self)
        self._add_btn.clicked.connect(lambda: self.add_level())
        self._clear_btn = QPushButton(t("dialogs.sort.clear_sort"), self)
        self._clear_btn.clicked.connect(self._on_clear_all)
        add_row.addWidget(self._add_btn)
        add_row.addWidget(self._clear_btn)
        add_row.addStretch(1)
        root.addLayout(add_row)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton(t("common.cancel"), self)
        cancel_btn.clicked.connect(self.reject)
        apply_btn = QPushButton(t("dialogs.sort.sort_btn"), self)
        apply_btn.setDefault(True)
        apply_btn.clicked.connect(self.accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(apply_btn)
        root.addLayout(btn_row)

        valid_col_ids = {c.col_id for c in self._columns}
        valid_existing = [spec for spec in existing_sorts if spec.col_id in valid_col_ids]
        if valid_existing:
            for spec in valid_existing:
                self.add_level(spec)
        elif self._columns:
            self.add_level()

    @property
    def level_count(self) -> int:
        return len(self._rows)

    def add_level(self, initial: SortSpec | None = None) -> None:
        if not self._columns:
            return
        row = _SortLevelRow(
            columns=self._columns,
            on_remove=self._remove_level,
            initial=initial,
            parent=self._container,
        )
        self._rows.append(row)
        self._levels_layout.addWidget(row)

    def _remove_level(self, row: _SortLevelRow) -> None:
        if row in self._rows:
            self._rows.remove(row)
            self._levels_layout.removeWidget(row)
            row.deleteLater()

    def _on_clear_all(self) -> None:
        for row in list(self._rows):
            self._remove_level(row)
        self.accept()

    def get_sorts(self) -> list[SortSpec]:
        """Return deduplicated `SortSpec` list in priority order."""
        specs: list[SortSpec] = []
        seen: set[str] = set()
        for row in self._rows:
            spec = row.to_sort_spec()
            if spec.col_id not in seen:
                seen.add(spec.col_id)
                specs.append(spec)
        return specs
