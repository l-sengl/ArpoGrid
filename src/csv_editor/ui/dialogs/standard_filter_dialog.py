"""LibreOffice Calc-inspired multi-stage Standard Filter dialog with AND / OR groups.

Architecture:
- A filter pipeline is an ordered list of stages (`Stage 1` -> `Stage 2` -> ...).
- Stages execute strictly sequentially (logical AND in defined order).
- Within each stage, any number of conditions combine via `AND` or `OR`.
- Uses `LazyPopupComboBox` to avoid Qt 6 Windows 20-ms `PreciseTimer` cascades.
- Strictly NO `pyarrow` imports.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import (
    ColumnRef,
    FilterCombinator,
    FilterCondition,
    FilterOperator,
    excel_col_name,
)
from csv_editor.i18n import t
from csv_editor.ui._text_safety import safe_plain_dialog_text
from csv_editor.ui.dialogs._widgets import LazyPopupComboBox

_NO_VALUE_OPS: frozenset[str] = frozenset(("is_empty", "not_empty", "non_unique", "is_unique"))
_CASE_SENSITIVE_OPS: frozenset[str] = frozenset(
    (
        "contains",
        "not_contains",
        "equals",
        "not_equals",
        "starts_with",
        "ends_with",
        "regex",
        "not_regex",
        "in_set",
        "not_in_set",
        "non_unique",
        "is_unique",
    )
)


def _get_standard_filter_operators() -> list[tuple[str, FilterOperator]]:
    return [
        (t("dialogs.autofilter.op_contains"), "contains"),
        (t("dialogs.autofilter.op_not_contains"), "not_contains"),
        (t("dialogs.autofilter.op_equals"), "equals"),
        (t("dialogs.autofilter.op_not_equals"), "not_equals"),
        (t("dialogs.autofilter.op_starts_with"), "starts_with"),
        (t("dialogs.autofilter.op_ends_with"), "ends_with"),
        (t("dialogs.autofilter.op_regex"), "regex"),
        (t("dialogs.autofilter.op_not_regex"), "not_regex"),
        (t("dialogs.autofilter.op_gt"), "gt"),
        (t("dialogs.autofilter.op_gte"), "gte"),
        (t("dialogs.autofilter.op_lt"), "lt"),
        (t("dialogs.autofilter.op_lte"), "lte"),
        (t("dialogs.autofilter.op_between"), "between"),
        (t("dialogs.autofilter.op_is_empty"), "is_empty"),
        (t("dialogs.autofilter.op_not_empty"), "not_empty"),
        (t("dialogs.autofilter.op_in_set"), "in_set"),
        (t("dialogs.autofilter.op_not_in_set"), "not_in_set"),
        (t("dialogs.autofilter.op_non_unique"), "non_unique"),
        (t("dialogs.autofilter.op_is_unique"), "is_unique"),
    ]


def _format_set_values_display(values: object) -> str:
    if not isinstance(values, (list, tuple, set, frozenset)):
        return "" if values is None else str(values)
    empty_lbl = t("dialogs.autofilter.empty_label")
    rendered: list[str] = []
    for v in values:
        if v is None or v == "":
            rendered.append(empty_lbl)
        else:
            s = str(v)
            if ";" in s or '"' in s or s.strip() != s:
                s = '"' + s.replace('"', '""') + '"'
            rendered.append(s)
    return "; ".join(rendered)


def _parse_set_values_text(text: str) -> tuple[str, ...]:
    empty_lbl = t("dialogs.autofilter.empty_label")
    if not text.strip():
        return ()
    parts: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        # Skip leading horizontal whitespace before each `;`-delimited token
        while i < n and text[i] in (" ", "\t"):
            i += 1
        if i >= n:
            break
        if text[i] == '"':
            i += 1
            buf: list[str] = []
            while i < n:
                ch = text[i]
                if ch == '"':
                    if i + 1 < n and text[i + 1] == '"':
                        buf.append('"')
                        i += 2
                        continue
                    i += 1
                    break
                buf.append(ch)
                i += 1
            # Advance past trailing whitespace up to the next `;`
            while i < n and text[i] != ";":
                if text[i] not in (" ", "\t"):
                    buf.append(text[i])
                i += 1
            item = "".join(buf)
            if item == empty_lbl:
                parts.append("")
            elif item != "":
                parts.append(item)
        else:
            sep = text.find(";", i)
            if sep < 0:
                item = text[i:].strip()
                i = n
            else:
                item = text[i:sep].strip()
                i = sep
            if item == empty_lbl:
                parts.append("")
            elif item != "":
                parts.append(item)
        if i < n and text[i] == ";":
            i += 1
    return tuple(parts)


class _ConditionRow(QWidget):
    """Single editable filter condition row inside a `_StageCard`."""

    def __init__(
        self,
        columns: Sequence[ColumnRef],
        operators: Sequence[tuple[str, FilterOperator]],
        *,
        on_changed: Callable[[], None],
        on_move: Callable[[_ConditionRow, int], None],
        on_remove: Callable[[_ConditionRow], None],
        initial: FilterCondition | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._columns = list(columns)
        self._col_name_by_id = {c.col_id: c.name for c in self._columns}
        self._on_changed = on_changed
        self._regex_error: str | None = None
        self._regex_warning: str | None = None
        self._raw_set_values: tuple[str, ...] | None = None
        self._raw_set_display: str | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 2, 0, 2)
        outer.setSpacing(3)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        self.col_combo = LazyPopupComboBox(self, popup_min_width=220)
        for idx, col in enumerate(self._columns):
            self.col_combo.addItem(f"{excel_col_name(idx)}: {col.name}", col.col_id)
        row.addWidget(self.col_combo, 2)

        self.op_combo = LazyPopupComboBox(self, popup_min_width=220)
        for lbl, op_val in operators:
            self.op_combo.addItem(lbl, op_val)
        row.addWidget(self.op_combo, 2)

        self.val1_edit = QLineEdit(self)
        self.val1_edit.setPlaceholderText(t("dialogs.autofilter.value_placeholder"))
        row.addWidget(self.val1_edit, 2)

        self.val2_edit = QLineEdit(self)
        self.val2_edit.setPlaceholderText(t("dialogs.autofilter.value2_placeholder"))
        row.addWidget(self.val2_edit, 1)

        self.case_check = QCheckBox(t("dialogs.standard_filter.case_short"), self)
        self.case_check.setToolTip(t("dialogs.autofilter.case_sensitive"))
        self.case_check.setChecked(False)
        row.addWidget(self.case_check)

        self.move_up_btn = QPushButton("↑", self)
        self.move_up_btn.setFixedWidth(26)
        self.move_up_btn.setToolTip(t("dialogs.standard_filter.move_cond_up_tooltip"))
        self.move_up_btn.clicked.connect(lambda: on_move(self, -1))
        row.addWidget(self.move_up_btn)

        self.move_down_btn = QPushButton("↓", self)
        self.move_down_btn.setFixedWidth(26)
        self.move_down_btn.setToolTip(t("dialogs.standard_filter.move_cond_down_tooltip"))
        self.move_down_btn.clicked.connect(lambda: on_move(self, 1))
        row.addWidget(self.move_down_btn)

        self.remove_btn = QPushButton("✕", self)
        self.remove_btn.setFixedWidth(26)
        self.remove_btn.setToolTip(t("dialogs.standard_filter.remove_cond_tooltip"))
        self.remove_btn.clicked.connect(lambda: on_remove(self))
        row.addWidget(self.remove_btn)

        outer.addLayout(row)

        self.regex_error_label = QLabel("", self)
        self.regex_error_label.setTextFormat(Qt.TextFormat.PlainText)
        self.regex_error_label.setWordWrap(True)
        self.regex_error_label.setStyleSheet(
            "QLabel { color: #FFFFFF; background-color: #B71C1C; "
            "padding: 3px 6px; border-radius: 3px; font-size: 11px; }"
        )
        self.regex_error_label.setVisible(False)
        outer.addWidget(self.regex_error_label)

        self.regex_warning_label = QLabel("", self)
        self.regex_warning_label.setTextFormat(Qt.TextFormat.PlainText)
        self.regex_warning_label.setWordWrap(True)
        self.regex_warning_label.setStyleSheet(
            "QLabel { color: #FFFFFF; background-color: #B45309; "
            "padding: 3px 6px; border-radius: 3px; font-size: 11px; }"
        )
        self.regex_warning_label.setVisible(False)
        outer.addWidget(self.regex_warning_label)

        if initial is not None:
            self._apply_initial(initial)

        self.col_combo.currentIndexChanged.connect(self._handle_change)
        self.op_combo.currentIndexChanged.connect(self._handle_op_change)
        self.val1_edit.textChanged.connect(self._handle_val_change)
        self.val2_edit.textChanged.connect(self._handle_change)
        self.case_check.toggled.connect(self._handle_val_change)

        self._sync_inputs()
        self._validate_regex()

    def _apply_initial(self, cond: FilterCondition) -> None:
        c_idx = self.col_combo.findData(cond.col_id)
        if c_idx >= 0:
            self.col_combo.setCurrentIndex(c_idx)
        o_idx = self.op_combo.findData(cond.op)
        if o_idx >= 0:
            self.op_combo.setCurrentIndex(o_idx)
        if cond.op in ("in_set", "not_in_set"):
            raw = (
                tuple("" if v is None else str(v) for v in cond.value)
                if isinstance(cond.value, (list, tuple, set, frozenset))
                else ("" if cond.value is None else str(cond.value),)
            )
            disp = _format_set_values_display(raw)
            self._raw_set_values = raw
            self._raw_set_display = disp
            self.val1_edit.setText(disp)
        else:
            if cond.value is not None:
                self.val1_edit.setText(str(cond.value))
            if cond.value2 is not None:
                self.val2_edit.setText(str(cond.value2))
        self.case_check.setChecked(bool(cond.case_sensitive))

    @property
    def regex_error(self) -> str | None:
        return self._regex_error

    @property
    def regex_warning(self) -> str | None:
        return self._regex_warning

    def _handle_op_change(self) -> None:
        self._sync_inputs()
        self._validate_regex()
        self._on_changed()

    def _handle_val_change(self) -> None:
        if self._raw_set_display is not None and self.val1_edit.text() != self._raw_set_display:
            self._raw_set_values = None
            self._raw_set_display = None
        self._validate_regex()
        self._on_changed()

    def _handle_change(self) -> None:
        self._on_changed()

    def _sync_inputs(self) -> None:
        op: FilterOperator = self.op_combo.currentData()
        needs_val1 = op not in _NO_VALUE_OPS
        needs_val2 = op == "between"
        self.val1_edit.setEnabled(needs_val1)
        self.val1_edit.setVisible(needs_val1)
        if op in ("regex", "not_regex"):
            self.val1_edit.setPlaceholderText(t("dialogs.autofilter.regex_placeholder"))
        elif op in ("in_set", "not_in_set"):
            self.val1_edit.setPlaceholderText(t("dialogs.standard_filter.set_placeholder"))
        else:
            self.val1_edit.setPlaceholderText(t("dialogs.autofilter.value_placeholder"))
        self.val2_edit.setEnabled(needs_val2)
        self.val2_edit.setVisible(needs_val2)
        self.case_check.setEnabled(op in _CASE_SENSITIVE_OPS)

    def _validate_regex(self) -> None:
        op: FilterOperator = self.op_combo.currentData()
        pattern = self.val1_edit.text()
        if op in ("regex", "not_regex") and pattern != "":
            cs = self.case_check.isChecked()
            err = CsvEngine.validate_regex_pattern(pattern, case_sensitive=cs)
            if err is not None:
                self._regex_error = err
                self._regex_warning = None
                self.val1_edit.setStyleSheet("QLineEdit { border: 1.5px solid #D32F2F; }")
                self.regex_error_label.setText(err)
                self.regex_error_label.setVisible(True)
                self.regex_warning_label.setText("")
                self.regex_warning_label.setVisible(False)
                return
            warn = CsvEngine.get_regex_fallback_warning(pattern, case_sensitive=cs)
            if warn is not None:
                self._regex_error = None
                self._regex_warning = warn
                self.val1_edit.setStyleSheet("QLineEdit { border: 1.5px solid #F57C00; }")
                self.regex_error_label.setText("")
                self.regex_error_label.setVisible(False)
                self.regex_warning_label.setText(warn)
                self.regex_warning_label.setVisible(True)
                return

        self._regex_error = None
        self._regex_warning = None
        self.val1_edit.setStyleSheet("")
        self.regex_error_label.setText("")
        self.regex_error_label.setVisible(False)
        self.regex_warning_label.setText("")
        self.regex_warning_label.setVisible(False)

    def has_incomplete_between(self) -> bool:
        op: FilterOperator = self.op_combo.currentData()
        if op != "between":
            return False
        v1 = self.val1_edit.text().strip()
        v2 = self.val2_edit.text().strip()
        return bool(v1) != bool(v2)

    def to_condition(
        self, stage: int, combinator: FilterCombinator
    ) -> FilterCondition | None:
        col_id = self.col_combo.currentData()
        if not isinstance(col_id, str) or not col_id:
            return None
        op: FilterOperator = self.op_combo.currentData()
        cs = self.case_check.isChecked()

        if op in ("is_empty", "not_empty"):
            return FilterCondition(
                col_id=col_id,
                op=op,
                case_sensitive=False,
                stage=stage,
                combinator=combinator,
            )
        if op in ("non_unique", "is_unique"):
            return FilterCondition(
                col_id=col_id,
                op=op,
                case_sensitive=cs,
                stage=stage,
                combinator=combinator,
            )
        if op == "between":
            v1 = self.val1_edit.text().strip()
            v2 = self.val2_edit.text().strip()
            if not v1 or not v2:
                return None
            return FilterCondition(
                col_id=col_id,
                op=op,
                value=v1,
                value2=v2,
                case_sensitive=cs,
                stage=stage,
                combinator=combinator,
            )
        if op in ("in_set", "not_in_set"):
            if (
                self._raw_set_values is not None
                and self._raw_set_display is not None
                and self.val1_edit.text() == self._raw_set_display
            ):
                vals = self._raw_set_values
            else:
                vals = _parse_set_values_text(self.val1_edit.text())
            if not vals:
                return None
            return FilterCondition(
                col_id=col_id,
                op=op,
                value=vals,
                case_sensitive=cs,
                stage=stage,
                combinator=combinator,
            )

        v1_raw = self.val1_edit.text()
        if v1_raw == "":
            return None
        return FilterCondition(
            col_id=col_id,
            op=op,
            value=v1_raw,
            case_sensitive=cs,
            stage=stage,
            combinator=combinator,
        )

    def format_preview(self) -> str | None:
        cond = self.to_condition(stage=0, combinator="and")
        if cond is None:
            return None
        col_name = self._col_name_by_id.get(cond.col_id, cond.col_id)
        op = cond.op
        cs_suffix = " [Aa]" if (cond.case_sensitive and op in _CASE_SENSITIVE_OPS) else ""
        if op == "equals":
            return f'{col_name} = "{cond.value}"{cs_suffix}'
        if op == "not_equals":
            return f'{col_name} != "{cond.value}"{cs_suffix}'
        if op == "gt":
            return f"{col_name} > {cond.value}"
        if op == "gte":
            return f"{col_name} >= {cond.value}"
        if op == "lt":
            return f"{col_name} < {cond.value}"
        if op == "lte":
            return f"{col_name} <= {cond.value}"
        if op == "between":
            return t(
                "dialogs.standard_filter.between_preview",
                col=col_name,
                v1=cond.value,
                v2=cond.value2,
            )
        if op == "is_empty":
            return f"{col_name} {t('dialogs.autofilter.op_is_empty')}"
        if op == "not_empty":
            return f"{col_name} {t('dialogs.autofilter.op_not_empty')}"
        if op == "non_unique":
            return f"{col_name} {t('dialogs.autofilter.op_non_unique')}{cs_suffix}"
        if op == "is_unique":
            return f"{col_name} {t('dialogs.autofilter.op_is_unique')}{cs_suffix}"
        if op == "regex":
            return f"{col_name} =~ /{cond.value}/{cs_suffix}"
        if op == "not_regex":
            return f"{col_name} !~ /{cond.value}/{cs_suffix}"
        if op in ("in_set", "not_in_set"):
            op_lbl = self.op_combo.currentText()
            return f"{col_name} {op_lbl} [{_format_set_values_display(cond.value)}]{cs_suffix}"
        op_lbl = self.op_combo.currentText()
        return f'{col_name} {op_lbl} "{cond.value}"{cs_suffix}'


class _StageCard(QGroupBox):
    """Visual card representing one ordered evaluation stage (AND or OR group)."""

    def __init__(
        self,
        columns: Sequence[ColumnRef],
        operators: Sequence[tuple[str, FilterOperator]],
        *,
        combinator: FilterCombinator = "and",
        on_changed: Callable[[], None],
        on_move_stage: Callable[[_StageCard, int], None],
        on_remove_stage: Callable[[_StageCard], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("", parent)
        self._columns = list(columns)
        self._operators = list(operators)
        self._on_changed = on_changed
        self._rows: list[_ConditionRow] = []

        root = QVBoxLayout(self)
        root.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)

        comb_lbl = QLabel(t("dialogs.standard_filter.stage_combinator_label"), self)
        header.addWidget(comb_lbl)

        self.combinator_combo = LazyPopupComboBox(self, popup_min_width=100)
        self.combinator_combo.addItem(t("dialogs.standard_filter.combinator_and"), "and")
        self.combinator_combo.addItem(t("dialogs.standard_filter.combinator_or"), "or")
        c_idx = self.combinator_combo.findData(combinator)
        if c_idx >= 0:
            self.combinator_combo.setCurrentIndex(c_idx)
        self.combinator_combo.currentIndexChanged.connect(self._on_changed)
        header.addWidget(self.combinator_combo)

        header.addStretch(1)

        self.move_up_btn = QPushButton("↑", self)
        self.move_up_btn.setFixedWidth(28)
        self.move_up_btn.setToolTip(t("dialogs.standard_filter.move_stage_up_tooltip"))
        self.move_up_btn.clicked.connect(lambda: on_move_stage(self, -1))
        header.addWidget(self.move_up_btn)

        self.move_down_btn = QPushButton("↓", self)
        self.move_down_btn.setFixedWidth(28)
        self.move_down_btn.setToolTip(t("dialogs.standard_filter.move_stage_down_tooltip"))
        self.move_down_btn.clicked.connect(lambda: on_move_stage(self, 1))
        header.addWidget(self.move_down_btn)

        self.remove_stage_btn = QPushButton("✕", self)
        self.remove_stage_btn.setFixedWidth(28)
        self.remove_stage_btn.setToolTip(t("dialogs.standard_filter.remove_stage_tooltip"))
        self.remove_stage_btn.clicked.connect(lambda: on_remove_stage(self))
        header.addWidget(self.remove_stage_btn)

        root.addLayout(header)

        self._rows_container = QWidget(self)
        self._rows_layout = QVBoxLayout(self._rows_container)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(4)
        root.addWidget(self._rows_container)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        self.add_condition_btn = QPushButton(t("dialogs.standard_filter.add_condition"), self)
        self.add_condition_btn.clicked.connect(lambda: self.add_condition_row())
        footer.addWidget(self.add_condition_btn)
        footer.addStretch(1)
        root.addLayout(footer)

    @property
    def condition_rows(self) -> list[_ConditionRow]:
        return list(self._rows)

    @property
    def combinator(self) -> FilterCombinator:
        val = self.combinator_combo.currentData()
        return "or" if val == "or" else "and"

    def set_combinator(self, combinator: FilterCombinator) -> None:
        idx = self.combinator_combo.findData(combinator)
        if idx >= 0:
            self.combinator_combo.setCurrentIndex(idx)

    def set_stage_number(
        self, number: int, *, can_up: bool, can_down: bool, can_remove: bool
    ) -> None:
        self.setTitle(t("dialogs.standard_filter.stage_title", num=number))
        self.move_up_btn.setEnabled(can_up)
        self.move_down_btn.setEnabled(can_down)
        self.remove_stage_btn.setEnabled(can_remove)

    def add_condition_row(self, initial: FilterCondition | None = None) -> _ConditionRow:
        row = _ConditionRow(
            self._columns,
            self._operators,
            on_changed=self._on_changed,
            on_move=self._move_condition_row,
            on_remove=self._remove_condition_row,
            initial=initial,
            parent=self._rows_container,
        )
        self._rows.append(row)
        self._rows_layout.addWidget(row)
        self._sync_row_buttons()
        self._on_changed()
        return row

    def _move_condition_row(self, row: _ConditionRow, delta: int) -> None:
        if row not in self._rows:
            return
        idx = self._rows.index(row)
        target = idx + delta
        if not (0 <= target < len(self._rows)):
            return
        self._rows.pop(idx)
        self._rows.insert(target, row)
        self._rows_layout.removeWidget(row)
        self._rows_layout.insertWidget(target, row)
        self._sync_row_buttons()
        self._on_changed()

    def _remove_condition_row(self, row: _ConditionRow) -> None:
        if row not in self._rows:
            return
        self._rows.remove(row)
        self._rows_layout.removeWidget(row)
        row.setParent(None)
        row.deleteLater()
        if not self._rows:
            self.add_condition_row()
            return
        self._sync_row_buttons()
        self._on_changed()

    def _sync_row_buttons(self) -> None:
        n = len(self._rows)
        for idx, r in enumerate(self._rows):
            r.move_up_btn.setEnabled(idx > 0)
            r.move_down_btn.setEnabled(idx < n - 1)
            r.remove_btn.setEnabled(n > 1)

    def build_conditions(self, stage_idx: int) -> list[FilterCondition]:
        comb = self.combinator
        out: list[FilterCondition] = []
        for row in self._rows:
            cond = row.to_condition(stage=stage_idx, combinator=comb)
            if cond is not None:
                out.append(cond)
        return out

    def format_preview(self) -> str | None:
        parts = [p for p in (r.format_preview() for r in self._rows) if p]
        if not parts:
            return None
        joiner = (
            f" {t('dialogs.standard_filter.combinator_or')} "
            if self.combinator == "or"
            else f" {t('dialogs.standard_filter.combinator_and')} "
        )
        return f"({joiner.join(parts)})"


class StandardFilterDialog(QDialog):
    """Multi-stage Standard Filter dialog with AND/OR groups and live pipeline preview."""

    def __init__(
        self,
        columns: Sequence[ColumnRef],
        existing_filters: Sequence[FilterCondition] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._columns = list(columns)
        self._operators = _get_standard_filter_operators()
        self._stages: list[_StageCard] = []
        self._cleared = False
        self._initializing = True

        self.setWindowTitle(t("dialogs.standard_filter.title"))
        self.setMinimumWidth(740)
        self.setMinimumHeight(480)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # Live pipeline preview at the top
        preview_group = QGroupBox(t("dialogs.standard_filter.preview_group"), self)
        preview_layout = QVBoxLayout(preview_group)
        preview_layout.setContentsMargins(8, 6, 8, 6)
        self.preview_label = QLabel(t("dialogs.standard_filter.preview_empty"), preview_group)
        self.preview_label.setTextFormat(Qt.TextFormat.PlainText)
        self.preview_label.setWordWrap(True)
        self.preview_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        preview_layout.addWidget(self.preview_label)
        layout.addWidget(preview_group)

        # Scrollable stage cards area
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._stages_host = QWidget(scroll)
        self._stages_layout = QVBoxLayout(self._stages_host)
        self._stages_layout.setContentsMargins(0, 0, 0, 0)
        self._stages_layout.setSpacing(10)
        self._stages_layout.addStretch(1)
        scroll.setWidget(self._stages_host)
        layout.addWidget(scroll, 1)

        # Add new stage button
        add_stage_row = QHBoxLayout()
        self.add_stage_btn = QPushButton(t("dialogs.standard_filter.add_stage"), self)
        self.add_stage_btn.clicked.connect(lambda: self.add_stage())
        add_stage_row.addWidget(self.add_stage_btn)
        add_stage_row.addStretch(1)
        layout.addLayout(add_stage_row)

        # Footer action buttons
        btn_row = QHBoxLayout()
        self.reset_all_btn = QPushButton(t("dialogs.standard_filter.reset_all"), self)
        self.reset_all_btn.clicked.connect(self._on_reset_all)
        self.cancel_btn = QPushButton(t("common.cancel"), self)
        self.cancel_btn.clicked.connect(self.reject)
        self.apply_btn = QPushButton(t("common.apply"), self)
        self.apply_btn.setDefault(True)
        self.apply_btn.clicked.connect(self._on_apply)

        btn_row.addWidget(self.reset_all_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.apply_btn)
        layout.addLayout(btn_row)

        self._populate_existing(existing_filters)
        self._initializing = False
        self._refresh_ui()

    def _populate_existing(self, existing_filters: Sequence[FilterCondition]) -> None:
        valid_col_ids = {c.col_id for c in self._columns}
        valid_filters = [c for c in existing_filters if c.col_id in valid_col_ids]
        if not valid_filters:
            self.add_stage(combinator="and")
            return
        grouped: dict[int, list[FilterCondition]] = {}
        for cond in valid_filters:
            grouped.setdefault(cond.stage, []).append(cond)
        for st_key in sorted(grouped):
            conds = grouped[st_key]
            comb: Literal["and", "or"] = (
                "or"
                if (
                    (len(conds) > 1 and any(c.combinator == "or" for c in conds[1:]))
                    or (len(conds) == 1 and conds[0].combinator == "or")
                )
                else "and"
            )
            self.add_stage(combinator=comb, conditions=conds)

    def stage_count(self) -> int:
        return len(self._stages)

    def stage_at(self, idx: int) -> _StageCard:
        return self._stages[idx]

    @property
    def preview_text(self) -> str:
        return self.preview_label.text()

    @property
    def has_regex_error(self) -> bool:
        return any(
            row.regex_error is not None
            for stage in self._stages
            for row in stage.condition_rows
        )

    def add_stage(
        self,
        combinator: FilterCombinator = "and",
        conditions: Sequence[FilterCondition] = (),
    ) -> _StageCard:
        card = _StageCard(
            self._columns,
            self._operators,
            combinator=combinator,
            on_changed=self._refresh_ui,
            on_move_stage=self._on_move_stage,
            on_remove_stage=self._on_remove_stage,
            parent=self._stages_host,
        )
        self._stages.append(card)
        # Insert right before trailing stretch item
        insert_pos = max(0, self._stages_layout.count() - 1)
        self._stages_layout.insertWidget(insert_pos, card)
        if conditions:
            for cond in conditions:
                card.add_condition_row(initial=cond)
        else:
            card.add_condition_row()
        if not self._initializing:
            self._refresh_ui()
        return card

    def move_stage(self, stage_idx: int, delta: int) -> None:
        if not (0 <= stage_idx < len(self._stages)):
            return
        self._on_move_stage(self._stages[stage_idx], delta)

    def remove_stage(self, stage_idx: int) -> None:
        if not (0 <= stage_idx < len(self._stages)):
            return
        self._on_remove_stage(self._stages[stage_idx])

    def _on_move_stage(self, card: _StageCard, delta: int) -> None:
        if card not in self._stages:
            return
        idx = self._stages.index(card)
        target = idx + delta
        if not (0 <= target < len(self._stages)):
            return
        self._stages.pop(idx)
        self._stages.insert(target, card)
        self._stages_layout.removeWidget(card)
        self._stages_layout.insertWidget(target, card)
        self._refresh_ui()

    def _on_remove_stage(self, card: _StageCard) -> None:
        if card not in self._stages or len(self._stages) <= 1:
            return
        self._stages.remove(card)
        self._stages_layout.removeWidget(card)
        card.setParent(None)
        card.deleteLater()
        self._refresh_ui()

    def _refresh_ui(self) -> None:
        if self._initializing:
            return
        n = len(self._stages)
        preview_stages: list[str] = []
        active_stage_num = 0
        for idx, card in enumerate(self._stages):
            card.set_stage_number(
                idx + 1,
                can_up=(idx > 0),
                can_down=(idx < n - 1),
                can_remove=(n > 1),
            )
            p = card.format_preview()
            if p:
                active_stage_num += 1
                preview_stages.append(f"{active_stage_num}. {p}")

        if preview_stages:
            self.preview_label.setText("  ➜  ".join(preview_stages))
        else:
            self.preview_label.setText(t("dialogs.standard_filter.preview_empty"))

        self.apply_btn.setEnabled(not self.has_regex_error)

    def _on_reset_all(self) -> None:
        self._cleared = True
        self.accept()

    def _on_apply(self) -> None:
        for stage in self._stages:
            for row in stage.condition_rows:
                if row.has_incomplete_between():
                    QMessageBox.warning(
                        self,
                        t("dialogs.autofilter.incomplete_range_title"),
                        t("dialogs.autofilter.incomplete_range_msg"),
                    )
                    return
                if row.regex_error is not None:
                    QMessageBox.warning(
                        self,
                        t("dialogs.autofilter.invalid_regex_title"),
                        safe_plain_dialog_text(row.regex_error),
                    )
                    return
        self._cleared = False
        self.accept()

    def build_conditions(self) -> list[FilterCondition]:
        """Return ordered `FilterCondition`s normalized to sequential stages `0, 1, 2, ...`."""
        if self._cleared:
            return []
        out: list[FilterCondition] = []
        stage_num = 0
        for card in self._stages:
            conds = card.build_conditions(stage_idx=stage_num)
            if conds:
                out.extend(conds)
                stage_num += 1
        return out
