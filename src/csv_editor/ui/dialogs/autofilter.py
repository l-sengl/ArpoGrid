"""LibreOffice Calc-inspired column Autofilter popup dialog.

Supports:
- Searchable value checklist (up to 1,000 distinct values + overflow notice)
- `(Leer)` / `(Nicht leer)` quick filters
- Condition filters (`contains`, `not_contains`, `equals`, `not_equals`,
  `starts_with`, `ends_with`, `regex`, `not_regex`, `gt`, `gte`, `lt`, `lte`, `between`)
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import FilterCondition, FilterOperator
from csv_editor.i18n import t
from csv_editor.ui._text_safety import safe_plain_dialog_text


def _get_condition_operators() -> list[tuple[str, FilterOperator | None]]:
    return [
        (t("dialogs.autofilter.op_none"), None),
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
        (t("dialogs.autofilter.op_non_unique"), "non_unique"),
        (t("dialogs.autofilter.op_is_unique"), "is_unique"),
    ]


class AutoFilterDialog(QDialog):
    """Column autofilter dialog combining condition filters and distinct value checkboxes."""

    def __init__(
        self,
        col_id: str,
        col_name: str,
        distinct_values: Sequence[str],
        has_more: bool,
        existing_conditions: Sequence[FilterCondition] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._col_id = col_id
        self._col_name = col_name
        self._distinct_values = list(distinct_values)
        self._has_more = has_more
        self._cleared = False
        self._inclusion_mode = False
        self._set_case_sensitive = True
        self._extra_existing_conditions: list[FilterCondition] = []
        self._regex_error: str | None = None
        self._regex_warning: str | None = None

        self.setWindowTitle(t("dialogs.autofilter.title", col=col_name))
        self.setMinimumWidth(380)
        self.setMinimumHeight(480)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # --- Condition filter group ---
        cond_group = QGroupBox(t("dialogs.autofilter.group_condition"), self)
        cond_layout = QVBoxLayout(cond_group)

        self._op_combo = QComboBox(cond_group)
        for label, op in _get_condition_operators():
            self._op_combo.addItem(label, op)
        self._op_combo.currentIndexChanged.connect(self._update_condition_inputs)
        cond_layout.addWidget(self._op_combo)

        val_row = QHBoxLayout()
        self._val1_edit = QLineEdit(cond_group)
        self._val1_edit.setPlaceholderText(t("dialogs.autofilter.value_placeholder"))
        self._val1_edit.textChanged.connect(self._validate_regex_input)
        self._val2_edit = QLineEdit(cond_group)
        self._val2_edit.setPlaceholderText(t("dialogs.autofilter.value2_placeholder"))
        val_row.addWidget(self._val1_edit)
        val_row.addWidget(self._val2_edit)
        cond_layout.addLayout(val_row)

        self._regex_error_label = QLabel("", cond_group)
        self._regex_error_label.setTextFormat(Qt.TextFormat.PlainText)
        self._regex_error_label.setWordWrap(True)
        self._regex_error_label.setStyleSheet(
            "QLabel { color: #FFFFFF; background-color: #B71C1C; "
            "padding: 4px 6px; border-radius: 3px; font-size: 11px; }"
        )
        self._regex_error_label.setVisible(False)
        cond_layout.addWidget(self._regex_error_label)

        self._regex_warning_label = QLabel("", cond_group)
        self._regex_warning_label.setTextFormat(Qt.TextFormat.PlainText)
        self._regex_warning_label.setWordWrap(True)
        self._regex_warning_label.setStyleSheet(
            "QLabel { color: #FFFFFF; background-color: #B45309; "
            "padding: 4px 6px; border-radius: 3px; font-size: 11px; }"
        )
        self._regex_warning_label.setVisible(False)
        cond_layout.addWidget(self._regex_warning_label)

        self._case_check = QCheckBox(t("dialogs.autofilter.case_sensitive"), cond_group)
        self._case_check.toggled.connect(self._validate_regex_input)
        cond_layout.addWidget(self._case_check)
        layout.addWidget(cond_group)

        # --- Value list group ---
        values_group = QGroupBox(t("dialogs.autofilter.group_values"), self)
        values_layout = QVBoxLayout(values_group)

        self._search_edit = QLineEdit(values_group)
        self._search_edit.setPlaceholderText(t("dialogs.autofilter.search_placeholder"))
        self._search_edit.textChanged.connect(self._filter_value_list)
        values_layout.addWidget(self._search_edit)

        quick_row = QHBoxLayout()
        self._select_all_btn = QPushButton(t("common.select_all"), values_group)
        self._select_all_btn.clicked.connect(lambda: self._set_visible_checked(True))
        self._select_none_btn = QPushButton(t("common.select_none"), values_group)
        self._select_none_btn.clicked.connect(lambda: self._set_visible_checked(False))
        quick_row.addWidget(self._select_all_btn)
        quick_row.addWidget(self._select_none_btn)
        values_layout.addLayout(quick_row)

        self._value_list = QListWidget(values_group)
        values_layout.addWidget(self._value_list, 1)

        if has_more:
            notice = QLabel(
                t("dialogs.autofilter.overflow_notice", count=len(self._distinct_values)),
                values_group,
            )
            notice.setWordWrap(True)
            notice.setStyleSheet("font-size: 11px;")
            values_layout.addWidget(notice)

        layout.addWidget(values_group, 1)

        # --- Action buttons ---
        btn_row = QHBoxLayout()
        self._clear_btn = QPushButton(t("dialogs.autofilter.clear_filter"), self)
        self._clear_btn.clicked.connect(self._on_clear)
        self._cancel_btn = QPushButton(t("common.cancel"), self)
        self._cancel_btn.clicked.connect(self.reject)
        self._apply_btn = QPushButton(t("common.apply"), self)
        self._apply_btn.setDefault(True)
        self._apply_btn.clicked.connect(self._on_apply)

        btn_row.addWidget(self._clear_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self._cancel_btn)
        btn_row.addWidget(self._apply_btn)
        layout.addLayout(btn_row)

        self._populate_values(existing_conditions)
        self._populate_existing_condition(existing_conditions)
        self._update_condition_inputs()

    def _populate_values(self, existing_conditions: Sequence[FilterCondition]) -> None:
        in_set_values: set[str] | None = None
        not_in_set_values: set[str] | None = None
        for cond in existing_conditions:
            if cond.col_id == self._col_id and cond.op == "in_set":
                raw = cond.value if isinstance(cond.value, (list, tuple, set, frozenset)) else []
                in_set_values = {"" if v is None else str(v) for v in raw}
                self._inclusion_mode = True
                self._set_case_sensitive = bool(cond.case_sensitive)
                break
            if cond.col_id == self._col_id and cond.op == "not_in_set":
                raw = cond.value if isinstance(cond.value, (list, tuple, set, frozenset)) else []
                not_in_set_values = {"" if v is None else str(v) for v in raw}
                self._inclusion_mode = False
                self._set_case_sensitive = bool(cond.case_sensitive)
                break

        empty_label = t("dialogs.autofilter.empty_label")
        self._value_list.clear()
        for val in self._distinct_values:
            display = empty_label if val == "" else val
            item = QListWidgetItem(display, self._value_list)
            item.setData(Qt.ItemDataRole.UserRole, val)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            if in_set_values is not None:
                checked = val in in_set_values
            elif not_in_set_values is not None:
                checked = val not in not_in_set_values
            else:
                checked = True
            item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)

    def _populate_existing_condition(self, existing_conditions: Sequence[FilterCondition]) -> None:
        matched_first = False
        self._extra_existing_conditions = []
        for cond in existing_conditions:
            if cond.col_id != self._col_id or cond.op in ("in_set", "not_in_set"):
                continue
            if not matched_first:
                for idx in range(self._op_combo.count()):
                    if self._op_combo.itemData(idx) == cond.op:
                        self._op_combo.setCurrentIndex(idx)
                        break
                if cond.value is not None:
                    self._val1_edit.setText(str(cond.value))
                if cond.value2 is not None:
                    self._val2_edit.setText(str(cond.value2))
                self._case_check.setChecked(cond.case_sensitive)
                matched_first = True
            else:
                # Preserve additional conditions on the same column (e.g. from StandardFilterDialog)
                self._extra_existing_conditions.append(cond)

    @property
    def regex_error(self) -> str | None:
        """Current live-validation error message for regex conditions, or None if valid."""
        return self._regex_error

    @property
    def regex_warning(self) -> str | None:
        """Non-blocking performance warning when a regex falls back to Python `re`."""
        return self._regex_warning

    @property
    def is_regex_valid(self) -> bool:
        """Return True when the current regex input is valid (or no regex operator is active)."""
        return self._regex_error is None

    def _validate_regex_input(self) -> None:
        op: FilterOperator | None = self._op_combo.currentData()
        pattern = self._val1_edit.text()
        if op in ("regex", "not_regex") and pattern != "":
            cs = self._case_check.isChecked()
            err = CsvEngine.validate_regex_pattern(pattern, case_sensitive=cs)
            if err is not None:
                self._regex_error = err
                self._regex_warning = None
                self._val1_edit.setStyleSheet("QLineEdit { border: 1.5px solid #D32F2F; }")
                self._regex_error_label.setText(err)
                self._regex_error_label.setVisible(True)
                self._regex_warning_label.setText("")
                self._regex_warning_label.setVisible(False)
                self._apply_btn.setEnabled(False)
                return

            warn = CsvEngine.get_regex_fallback_warning(pattern, case_sensitive=cs)
            if warn is not None:
                self._regex_error = None
                self._regex_warning = warn
                self._val1_edit.setStyleSheet("QLineEdit { border: 1.5px solid #F57C00; }")
                self._regex_error_label.setText("")
                self._regex_error_label.setVisible(False)
                self._regex_warning_label.setText(warn)
                self._regex_warning_label.setVisible(True)
                self._apply_btn.setEnabled(True)
                return

        self._regex_error = None
        self._regex_warning = None
        self._val1_edit.setStyleSheet("")
        self._regex_error_label.setText("")
        self._regex_error_label.setVisible(False)
        self._regex_warning_label.setText("")
        self._regex_warning_label.setVisible(False)
        self._apply_btn.setEnabled(True)

    def _update_condition_inputs(self) -> None:
        op = self._op_combo.currentData()
        needs_val1 = op is not None and op not in (
            "is_empty",
            "not_empty",
            "non_unique",
            "is_unique",
        )
        needs_val2 = op == "between"
        self._val1_edit.setEnabled(needs_val1)
        self._val1_edit.setVisible(needs_val1)
        self._val1_edit.setPlaceholderText(
            t("dialogs.autofilter.regex_placeholder")
            if op in ("regex", "not_regex")
            else t("dialogs.autofilter.value_placeholder")
        )
        self._val2_edit.setEnabled(needs_val2)
        self._val2_edit.setVisible(needs_val2)
        self._case_check.setEnabled(
            op
            in (
                "contains",
                "not_contains",
                "equals",
                "not_equals",
                "starts_with",
                "ends_with",
                "regex",
                "not_regex",
                "non_unique",
                "is_unique",
            )
        )
        self._validate_regex_input()

    def _filter_value_list(self, text: str) -> None:
        needle = text.strip().lower()
        for i in range(self._value_list.count()):
            item = self._value_list.item(i)
            matches = not needle or needle in item.text().lower()
            item.setHidden(not matches)

    def _set_visible_checked(self, checked: bool) -> None:
        if not self._search_edit.text().strip():
            self._inclusion_mode = not checked
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for i in range(self._value_list.count()):
            item = self._value_list.item(i)
            if not item.isHidden():
                item.setCheckState(state)

    def _on_clear(self) -> None:
        self._cleared = True
        self.accept()

    def _on_apply(self) -> None:
        op: FilterOperator | None = self._op_combo.currentData()
        if op == "between":
            v1 = self._val1_edit.text().strip()
            v2 = self._val2_edit.text().strip()
            if not v1 or not v2:
                QMessageBox.warning(
                    self,
                    t("dialogs.autofilter.incomplete_range_title"),
                    t("dialogs.autofilter.incomplete_range_msg"),
                )
                return
        if op in ("regex", "not_regex"):
            self._validate_regex_input()
            if self._regex_error is not None:
                QMessageBox.warning(
                    self,
                    t("dialogs.autofilter.invalid_regex_title"),
                    safe_plain_dialog_text(self._regex_error),
                )
                return
        self.accept()

    def build_conditions(self) -> list[FilterCondition]:
        """Return the active `FilterCondition`s for this column (empty if cleared)."""
        if self._cleared:
            return []

        conditions: list[FilterCondition] = []
        op: FilterOperator | None = self._op_combo.currentData()
        if op is not None:
            if op in ("is_empty", "not_empty"):
                conditions.append(FilterCondition(col_id=self._col_id, op=op))
            elif op in ("non_unique", "is_unique"):
                conditions.append(
                    FilterCondition(
                        col_id=self._col_id,
                        op=op,
                        case_sensitive=self._case_check.isChecked(),
                    )
                )
            elif op == "between":
                v1 = self._val1_edit.text().strip()
                v2 = self._val2_edit.text().strip()
                if v1 and v2:
                    conditions.append(
                        FilterCondition(
                            col_id=self._col_id,
                            op=op,
                            value=v1,
                            value2=v2,
                            case_sensitive=False,
                        )
                    )
            else:
                v1 = self._val1_edit.text()
                if v1 != "":
                    cs = self._case_check.isChecked() if self._case_check.isEnabled() else False
                    conditions.append(
                        FilterCondition(
                            col_id=self._col_id,
                            op=op,
                            value=v1,
                            case_sensitive=cs,
                        )
                    )

        if self._extra_existing_conditions:
            conditions.extend(self._extra_existing_conditions)

        # Add value-set condition only when user unchecked at least one value.
        # When `has_more=True` and the user unchecked items from the default all-checked list
        # (exclusion mode), ALWAYS emit `not_in_set` so unseen distinct values past the
        # 1,000-item sample are never silently dropped even when >50% of sampled values are
        # unchecked.
        total_items = self._value_list.count()
        if total_items > 0:
            checked_vals: list[str] = []
            unchecked_vals: list[str] = []
            for i in range(total_items):
                item = self._value_list.item(i)
                val_s = str(item.data(Qt.ItemDataRole.UserRole))
                if item.checkState() == Qt.CheckState.Checked:
                    checked_vals.append(val_s)
                else:
                    unchecked_vals.append(val_s)
            if len(checked_vals) < total_items:
                if self._has_more and not self._inclusion_mode and unchecked_vals:
                    conditions.append(
                        FilterCondition(
                            col_id=self._col_id,
                            op="not_in_set",
                            value=tuple(unchecked_vals),
                            case_sensitive=self._set_case_sensitive,
                        )
                    )
                else:
                    conditions.append(
                        FilterCondition(
                            col_id=self._col_id,
                            op="in_set",
                            value=tuple(checked_vals),
                            case_sensitive=self._set_case_sensitive,
                        )
                    )

        return conditions
