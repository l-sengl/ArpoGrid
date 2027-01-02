"""Vector icon builders, actions, menus, and toolbars for `MainWindow`.

Internal UI module keeping `main_window.py` focused on window lifecycle and orchestration.
No `pyarrow` imports are permitted in this module.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Literal

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QIcon,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QToolBar, QToolButton

from csv_editor.i18n import available_languages, get_language, t

if TYPE_CHECKING:
    from csv_editor.ui.main_window import MainWindow


def _render_arrow_pixmap(
    direction: Literal["undo", "redo"],
    color: QColor,
    logical_size: int = 16,
    dpr: float = 1.0,
) -> QPixmap:
    """Render a crisp anti-aliased curved undo/redo arrow pixmap."""
    px_size = max(16, int(round(logical_size * dpr)))
    pm = QPixmap(px_size, px_size)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(color)
    pen.setWidthF(1.8)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    scale = logical_size / 16.0
    if direction == "redo":
        painter.translate(logical_size, 0.0)
        painter.scale(-scale, scale)
    else:
        painter.scale(scale, scale)

    # Curved shaft from bottom-right up and across to top-left
    arc = QPainterPath()
    arc.moveTo(12.2, 12.2)
    arc.cubicTo(13.8, 9.2, 12.4, 5.4, 8.2, 5.4)
    arc.lineTo(3.4, 5.4)
    painter.drawPath(arc)

    # Arrowhead pointing left
    head = QPainterPath()
    head.moveTo(6.4, 2.6)
    head.lineTo(3.0, 5.4)
    head.lineTo(6.4, 8.2)
    painter.drawPath(head)

    painter.end()
    return pm


def create_history_arrow_icon(
    direction: Literal["undo", "redo"],
    palette: QPalette,
) -> QIcon:
    """Create a theme-aware vector arrow icon with normal and disabled states."""
    icon = QIcon()
    normal_color = palette.color(QPalette.ColorGroup.Active, QPalette.ColorRole.ButtonText)
    disabled_color = palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText)
    for dpr in (1.0, 2.0):
        icon.addPixmap(
            _render_arrow_pixmap(direction, normal_color, 16, dpr),
            QIcon.Mode.Normal,
            QIcon.State.Off,
        )
        icon.addPixmap(
            _render_arrow_pixmap(direction, disabled_color, 16, dpr),
            QIcon.Mode.Disabled,
            QIcon.State.Off,
        )
    return icon


def _render_file_icon_pixmap(
    kind: Literal["open", "save", "save_as"],
    color: QColor,
    logical_size: int = 16,
    dpr: float = 1.0,
    accent: QColor | None = None,
    backdrop: QColor | None = None,
) -> QPixmap:
    """Render a crisp vector folder / floppy-disk (+ pencil badge) icon pixmap."""
    px_size = max(16, int(round(logical_size * dpr)))
    pm = QPixmap(px_size, px_size)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)

    accent = accent if accent is not None else color
    backdrop = backdrop if backdrop is not None else QColor(Qt.GlobalColor.white)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(color)
    pen.setWidthF(1.4)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    scale = logical_size / 16.0
    painter.scale(scale, scale)

    if kind == "open":
        back = QPainterPath()
        back.moveTo(1.5, 13.5)
        back.lineTo(1.5, 3.5)
        back.lineTo(6.0, 3.5)
        back.lineTo(7.5, 5.2)
        back.lineTo(12.5, 5.2)
        back.lineTo(12.5, 7.0)
        painter.drawPath(back)
        front = QPainterPath()
        front.moveTo(1.5, 13.5)
        front.lineTo(3.8, 7.0)
        front.lineTo(14.8, 7.0)
        front.lineTo(12.5, 13.5)
        front.closeSubpath()
        painter.drawPath(front)
    else:
        body = QPainterPath()
        body.moveTo(2.0, 2.0)
        body.lineTo(11.5, 2.0)
        body.lineTo(14.0, 4.5)
        body.lineTo(14.0, 14.0)
        body.lineTo(2.0, 14.0)
        body.closeSubpath()
        painter.drawPath(body)
        painter.drawRect(QRectF(4.5, 2.0, 5.0, 3.6))
        painter.drawRect(QRectF(4.5, 8.4, 7.0, 5.6))
        if kind == "save_as":
            # Large coloured "A" badge (Save **A**s) in the lower-right corner.
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(backdrop)
            painter.drawRoundedRect(QRectF(6.0, 6.0, 10.0, 10.0), 2.5, 2.5)
            # Vector "A" (font independent): two legs + crossbar.
            a_pen = QPen(accent)
            a_pen.setWidthF(2.0)
            a_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            a_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(a_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            letter = QPainterPath()
            letter.moveTo(7.6, 14.6)
            letter.lineTo(11.0, 7.4)
            letter.lineTo(14.4, 14.6)
            painter.drawPath(letter)
            painter.drawLine(QPointF(8.9, 12.2), QPointF(13.1, 12.2))

    painter.end()
    return pm


def create_file_action_icon(
    kind: Literal["open", "save", "save_as"],
    palette: QPalette,
) -> QIcon:
    """Create a theme-aware vector file icon with normal and disabled states."""
    icon = QIcon()
    normal_color = palette.color(QPalette.ColorGroup.Active, QPalette.ColorRole.ButtonText)
    disabled_color = palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText)
    window = palette.color(QPalette.ColorGroup.Active, QPalette.ColorRole.Window)
    accent_on = QColor("#e8590c")
    accent_off = disabled_color
    for dpr in (1.0, 2.0):
        icon.addPixmap(
            _render_file_icon_pixmap(kind, normal_color, 16, dpr, accent_on, window),
            QIcon.Mode.Normal,
            QIcon.State.Off,
        )
        icon.addPixmap(
            _render_file_icon_pixmap(kind, disabled_color, 16, dpr, accent_off, window),
            QIcon.Mode.Disabled,
            QIcon.State.Off,
        )
    return icon


def _render_standard_filter_icon_pixmap(
    color: QColor,
    accent: QColor,
    logical_size: int = 16,
    dpr: float = 1.0,
) -> QPixmap:
    """Render a crisp LibreOffice Calc-style filter funnel + rule bars vector icon."""
    px_size = max(16, int(round(logical_size * dpr)))
    pm = QPixmap(px_size, px_size)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    scale = logical_size / 16.0
    painter.scale(scale, scale)

    funnel_pen = QPen(color)
    funnel_pen.setWidthF(1.35)
    funnel_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    funnel_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(funnel_pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    funnel = QPainterPath()
    funnel.moveTo(1.5, 2.5)
    funnel.lineTo(11.5, 2.5)
    funnel.lineTo(7.8, 7.6)
    funnel.lineTo(7.8, 13.5)
    funnel.lineTo(5.2, 12.2)
    funnel.lineTo(5.2, 7.6)
    funnel.closeSubpath()
    painter.drawPath(funnel)

    bar_pen = QPen(accent)
    bar_pen.setWidthF(1.5)
    bar_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(bar_pen)
    painter.drawLine(QPointF(10.3, 7.2), QPointF(14.5, 7.2))
    painter.drawLine(QPointF(10.3, 10.2), QPointF(14.5, 10.2))
    painter.drawLine(QPointF(10.3, 13.2), QPointF(13.5, 13.2))

    painter.end()
    return pm


def create_standard_filter_icon(palette: QPalette) -> QIcon:
    """Create a theme-aware LibreOffice-style standard filter icon (Normal + Disabled)."""
    icon = QIcon()
    normal_color = palette.color(QPalette.ColorGroup.Active, QPalette.ColorRole.ButtonText)
    disabled_color = palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText)
    window = palette.color(QPalette.ColorGroup.Active, QPalette.ColorRole.Window)
    accent_on = QColor("#7CC4FA") if window.lightness() < 128 else QColor("#1A5FB4")
    for dpr in (1.0, 2.0):
        icon.addPixmap(
            _render_standard_filter_icon_pixmap(normal_color, accent_on, 16, dpr),
            QIcon.Mode.Normal,
            QIcon.State.Off,
        )
        icon.addPixmap(
            _render_standard_filter_icon_pixmap(disabled_color, disabled_color, 16, dpr),
            QIcon.Mode.Disabled,
            QIcon.State.Off,
        )
    return icon


def build_actions_and_menus(window: MainWindow) -> None:
    """Create all actions, menu bar entries, and toolbars on `window`."""
    # Actions
    window.action_new = QAction(t("menu.actions.new_csv"), window)
    window.action_new.setShortcut(QKeySequence.StandardKey.New)
    window.action_new.setToolTip(t("menu.actions.new_csv_tooltip"))
    window.action_new.triggered.connect(lambda: window.new_document())

    window.action_open = QAction(t("menu.actions.open"), window)
    window.action_open.setShortcut(QKeySequence.StandardKey.Open)
    window.action_open.setIcon(create_file_action_icon("open", window.palette()))
    window.action_open.setToolTip(t("menu.actions.open_tooltip"))
    window.action_open.triggered.connect(window.open_file_dialog)

    window.action_save = QAction(t("menu.actions.save"), window)
    window.action_save.setShortcut(QKeySequence.StandardKey.Save)
    window.action_save.setIcon(create_file_action_icon("save", window.palette()))
    window.action_save.setToolTip(t("menu.actions.save_tooltip"))
    window.action_save.triggered.connect(lambda: window.save_current_file())

    window.action_export = QAction(t("menu.actions.save_as"), window)
    window.action_export.setShortcut(QKeySequence("Ctrl+Shift+S"))
    window.action_export.setIcon(create_file_action_icon("save_as", window.palette()))
    window.action_export.setToolTip(t("menu.actions.save_as_tooltip"))
    window.action_export.triggered.connect(lambda: window.export_file_dialog())

    window.action_run_template = QAction(t("menu.actions.run_template"), window)
    window.action_run_template.triggered.connect(window.run_template_file_dialog)

    window.action_exit = QAction(t("menu.actions.exit"), window)
    window.action_exit.setShortcut(QKeySequence.StandardKey.Quit)
    window.action_exit.setMenuRole(QAction.MenuRole.QuitRole)
    window.action_exit.triggered.connect(window.close)

    window.action_undo = QAction(t("menu.actions.undo"), window)
    window.action_undo.setIcon(create_history_arrow_icon("undo", window.palette()))
    window.action_undo.setIconText("↩")
    window.action_undo.setToolTip(t("menu.actions.undo_tooltip"))
    window.action_undo.setShortcut(QKeySequence.StandardKey.Undo)
    window.action_undo.triggered.connect(window.perform_undo)

    window.action_redo = QAction(t("menu.actions.redo"), window)
    window.action_redo.setIcon(create_history_arrow_icon("redo", window.palette()))
    window.action_redo.setIconText("↪")
    window.action_redo.setToolTip(t("menu.actions.redo_tooltip"))
    window.action_redo.setShortcut(QKeySequence.StandardKey.Redo)
    window.action_redo.triggered.connect(window.perform_redo)

    table_view = window.table_view

    window.action_copy = QAction(t("menu.actions.copy"), window)
    window.action_copy.triggered.connect(table_view.copy_selection)

    window.action_cut = QAction(t("menu.actions.cut"), window)
    window.action_cut.triggered.connect(table_view.cut_selection)

    window.action_paste = QAction(t("menu.actions.paste"), window)
    window.action_paste.triggered.connect(table_view.paste_from_clipboard)

    window.action_clear = QAction(t("menu.actions.clear_selection"), window)
    window.action_clear.triggered.connect(table_view.clear_selection)

    window.action_insert_rows = QAction(t("menu.actions.insert_rows"), window)
    window.action_insert_rows.triggered.connect(table_view.insert_rows_above_selection)

    window.action_delete_rows = QAction(t("menu.actions.delete_rows"), window)
    window.action_delete_rows.triggered.connect(table_view.delete_selected_rows)

    window.action_fill_down = QAction(t("menu.actions.fill_down"), window)
    window.action_fill_down.triggered.connect(table_view.fill_down_selection)

    window.action_fill_right = QAction(t("menu.actions.fill_right"), window)
    window.action_fill_right.triggered.connect(table_view.fill_right_selection)

    window.action_goto = QAction(t("menu.actions.goto"), window)
    window.action_goto.setShortcut(QKeySequence("Ctrl+G"))
    window.action_goto.triggered.connect(window.open_goto_dialog)

    window.action_find = QAction(t("menu.actions.find"), window)
    window.action_find.setShortcut(QKeySequence.StandardKey.Find)
    window.action_find.triggered.connect(window.open_find_dialog)

    window.action_replace = QAction(t("menu.actions.replace"), window)
    window.action_replace.setShortcut(
        QKeySequence("Alt+Ctrl+F") if sys.platform == "darwin" else QKeySequence("Ctrl+H")
    )
    window.action_replace.triggered.connect(window.open_replace_dialog)

    window.action_sort = QAction(t("menu.actions.sort"), window)
    window.action_sort.triggered.connect(window.open_sort_dialog)

    window.action_toggle_autofilter = QAction(t("menu.actions.autofilter"), window)
    window.action_toggle_autofilter.setCheckable(True)
    window.action_toggle_autofilter.setChecked(table_view.autofilter_enabled)
    window.action_toggle_autofilter.setShortcut(QKeySequence("Ctrl+Shift+L"))
    window.action_toggle_autofilter.setToolTip(t("menu.actions.autofilter_tooltip"))
    window.action_toggle_autofilter.toggled.connect(window.toggle_autofilter)

    window.action_standard_filter = QAction(t("menu.actions.standard_filter"), window)
    window.action_standard_filter.setIcon(create_standard_filter_icon(window.palette()))
    window.action_standard_filter.setToolTip(t("menu.actions.standard_filter_tooltip"))
    window.action_standard_filter.triggered.connect(window.open_standard_filter_dialog)

    window.action_reset_filters = QAction(t("menu.actions.reset_filters"), window)
    window.action_reset_filters.triggered.connect(window.reset_all_filters)

    window.action_promote_row_header_delete_above = QAction(
        t("menu.actions.promote_header_delete_above"), window
    )
    window.action_promote_row_header_delete_above.triggered.connect(
        lambda: window.promote_current_row_to_header(delete_above=True)
    )

    window.action_promote_row_header = QAction(t("menu.actions.promote_header_only"), window)
    window.action_promote_row_header.triggered.connect(
        lambda: window.promote_current_row_to_header(delete_above=False)
    )

    window.action_demote_header_to_row = QAction(t("menu.actions.demote_header_to_row"), window)
    window.action_demote_header_to_row.triggered.connect(window.demote_header_to_row_action)

    window.action_delete_header_row = QAction(t("menu.actions.delete_header_row"), window)
    window.action_delete_header_row.triggered.connect(window.delete_header_row_action)

    window.action_delete_visible_filtered = QAction(
        t("menu.actions.delete_visible_filtered"), window
    )
    window.action_delete_visible_filtered.setIconText(
        t("menu.actions.delete_visible_filtered_icon")
    )
    window.action_delete_visible_filtered.setToolTip(
        t("menu.actions.delete_visible_filtered_tooltip")
    )
    window.action_delete_visible_filtered.triggered.connect(
        lambda: window.delete_filtered_rows_action(keep_instead_of_delete=False)
    )

    window.action_keep_only_filtered = QAction(t("menu.actions.keep_only_filtered"), window)
    window.action_keep_only_filtered.setIconText(t("menu.actions.keep_only_filtered_icon"))
    window.action_keep_only_filtered.setToolTip(t("menu.actions.keep_only_filtered_tooltip"))
    window.action_keep_only_filtered.triggered.connect(
        lambda: window.delete_filtered_rows_action(keep_instead_of_delete=True)
    )

    window.action_delete_every_nth = QAction(t("menu.actions.delete_every_nth"), window)
    window.action_delete_every_nth.triggered.connect(window.open_delete_every_nth_dialog)

    window.action_deduplicate = QAction(t("menu.actions.deduplicate"), window)
    window.action_deduplicate.triggered.connect(window.open_deduplicate_dialog)

    window.action_transform_text = QAction(t("menu.actions.transform_text"), window)
    window.action_transform_text.triggered.connect(window.open_text_transform_dialog)

    window.action_text_to_cols = QAction(t("menu.actions.text_to_cols"), window)
    window.action_text_to_cols.triggered.connect(window.open_text_to_columns_dialog)

    window.action_mojibake_repair = QAction(t("menu.actions.mojibake_repair"), window)
    window.action_mojibake_repair.triggered.connect(lambda: window.open_mojibake_dialog(None))

    window.action_column_type = QAction(t("menu.actions.column_type"), window)
    window.action_column_type.triggered.connect(lambda: window.open_column_type_dialog(None))

    window.action_date_format = QAction(t("menu.actions.date_format"), window)
    window.action_date_format.setShortcut(QKeySequence("Ctrl+1"))
    window.action_date_format.triggered.connect(lambda: window.open_date_format_dialog(None))

    window.action_collapse_overlong = QAction(t("menu.actions.collapse_overlong"), window)
    window.action_collapse_overlong.triggered.connect(
        lambda: window.open_collapse_overlong_dialog()
    )

    window.action_merge_newline_row = QAction(t("menu.actions.merge_newline_row"), window)
    window.action_merge_newline_row.triggered.connect(
        lambda: window.merge_next_unfiltered_row_at()
    )

    window.action_formula_wizard = QAction(t("menu.actions.formula_wizard"), window)
    window.action_formula_wizard.setShortcut(QKeySequence("Ctrl+E"))
    window.action_formula_wizard.setToolTip(t("menu.actions.formula_wizard_tooltip"))
    window.action_formula_wizard.triggered.connect(lambda: window.open_formula_wizard())

    window.action_formula_count_freq = QAction(t("menu.actions.formula_count_freq"), window)
    window.action_formula_count_freq.setToolTip(t("menu.actions.formula_count_freq_tooltip"))
    window.action_formula_count_freq.triggered.connect(
        lambda: window.open_formula_wizard(initial_preset="freq")
    )

    window.action_formula_lookup_col = QAction(t("menu.actions.formula_lookup_col"), window)
    window.action_formula_lookup_col.setToolTip(t("menu.actions.formula_lookup_col_tooltip"))
    window.action_formula_lookup_col.triggered.connect(
        lambda: window.open_formula_wizard(initial_preset="lookup")
    )

    window.action_enable_python_code = QAction(t("menu.actions.enable_python_code"), window)
    window.action_enable_python_code.setCheckable(True)
    window.action_enable_python_code.setChecked(False)
    window.action_enable_python_code.setToolTip(t("menu.actions.enable_python_code_tooltip"))
    window.action_enable_python_code.toggled.connect(
        lambda checked: window.set_python_code_expressions_enabled(checked, persist=True)
    )

    window.action_python_calc = QAction(t("menu.actions.python_calc"), window)
    window.action_python_calc.setToolTip(t("menu.actions.python_calc_tooltip"))
    window.action_python_calc.triggered.connect(window.open_python_calc_dialog)

    window.action_recipe_panel = QAction(t("menu.actions.recipe_panel"), window)
    window.action_recipe_panel.triggered.connect(lambda: window.open_recipe_panel(None))

    # Menu bar
    menu_bar = window.menuBar()
    file_menu = menu_bar.addMenu(t("menu.file"))
    file_menu.addAction(window.action_new)
    file_menu.addAction(window.action_open)
    file_menu.addAction(window.action_save)
    file_menu.addAction(window.action_export)
    file_menu.addSeparator()
    file_menu.addAction(window.action_run_template)
    file_menu.addSeparator()
    file_menu.addAction(window.action_exit)

    edit_menu = menu_bar.addMenu(t("menu.edit"))
    edit_menu.addAction(window.action_undo)
    edit_menu.addAction(window.action_redo)
    edit_menu.addSeparator()
    edit_menu.addAction(window.action_copy)
    edit_menu.addAction(window.action_cut)
    edit_menu.addAction(window.action_paste)
    edit_menu.addAction(window.action_clear)
    edit_menu.addSeparator()
    edit_menu.addAction(window.action_insert_rows)
    edit_menu.addAction(window.action_delete_rows)
    edit_menu.addAction(window.action_fill_down)
    edit_menu.addAction(window.action_fill_right)
    edit_menu.addSeparator()
    edit_menu.addAction(window.action_goto)
    edit_menu.addAction(window.action_find)
    edit_menu.addAction(window.action_replace)

    data_menu = menu_bar.addMenu(t("menu.data"))
    data_menu.addAction(window.action_sort)
    data_menu.addAction(window.action_toggle_autofilter)
    data_menu.addAction(window.action_standard_filter)
    data_menu.addAction(window.action_reset_filters)
    data_menu.addSeparator()
    header_menu = data_menu.addMenu(t("menu.header_row"))
    header_menu.addAction(window.action_promote_row_header_delete_above)
    header_menu.addAction(window.action_promote_row_header)
    header_menu.addAction(window.action_demote_header_to_row)
    header_menu.addAction(window.action_delete_header_row)
    data_menu.addSeparator()
    data_menu.addAction(window.action_delete_visible_filtered)
    data_menu.addAction(window.action_keep_only_filtered)
    data_menu.addAction(window.action_delete_every_nth)
    data_menu.addSeparator()
    data_menu.addAction(window.action_deduplicate)
    data_menu.addAction(window.action_transform_text)
    data_menu.addAction(window.action_text_to_cols)
    data_menu.addAction(window.action_mojibake_repair)
    data_menu.addAction(window.action_column_type)
    data_menu.addAction(window.action_date_format)
    data_menu.addSeparator()
    data_menu.addAction(window.action_collapse_overlong)
    data_menu.addAction(window.action_merge_newline_row)
    data_menu.addSeparator()
    data_menu.addAction(window.action_recipe_panel)

    window.formulas_menu = menu_bar.addMenu(t("menu.formulas"))
    window.formulas_menu.addAction(window.action_formula_wizard)
    window.formulas_menu.addAction(window.action_formula_count_freq)
    window.formulas_menu.addAction(window.action_formula_lookup_col)
    window.formulas_menu.addSeparator()
    window.formulas_menu.addAction(window.action_enable_python_code)
    window.formulas_menu.addAction(window.action_python_calc)

    view_menu = menu_bar.addMenu(t("menu.view"))
    mem_menu = view_menu.addMenu(t("menu.memory_mode"))
    mem_group = QActionGroup(window)
    mem_group.setExclusive(True)

    window.action_mem_auto = QAction(t("common.memory_modes.auto"), window)
    window.action_mem_auto.setCheckable(True)
    window.action_mem_auto.triggered.connect(lambda: window.apply_memory_mode("auto"))

    window.action_mem_eco = QAction(t("common.memory_modes.eco"), window)
    window.action_mem_eco.setCheckable(True)
    window.action_mem_eco.triggered.connect(lambda: window.apply_memory_mode("eco"))

    window.action_mem_turbo = QAction(t("common.memory_modes.turbo_menu"), window)
    window.action_mem_turbo.setCheckable(True)
    window.action_mem_turbo.triggered.connect(window.configure_turbo_memory_mode)

    for act in (window.action_mem_auto, window.action_mem_eco, window.action_mem_turbo):
        mem_group.addAction(act)
        mem_menu.addAction(act)

    num_fmt_menu = view_menu.addMenu(t("menu.number_format"))
    num_fmt_group = QActionGroup(window)
    num_fmt_group.setExclusive(True)

    window.action_num_fmt_international = QAction(
        t("common.number_formats.international"), window
    )
    window.action_num_fmt_international.setCheckable(True)
    window.action_num_fmt_international.triggered.connect(
        lambda: window.apply_number_display_format("international")
    )

    window.action_num_fmt_german = QAction(t("common.number_formats.german"), window)
    window.action_num_fmt_german.setCheckable(True)
    window.action_num_fmt_german.triggered.connect(
        lambda: window.apply_number_display_format("german")
    )

    window.action_num_fmt_dot_only = QAction(t("common.number_formats.dot_only"), window)
    window.action_num_fmt_dot_only.setCheckable(True)
    window.action_num_fmt_dot_only.triggered.connect(
        lambda: window.apply_number_display_format("dot_only")
    )

    window.action_num_fmt_comma_only = QAction(t("common.number_formats.comma_only"), window)
    window.action_num_fmt_comma_only.setCheckable(True)
    window.action_num_fmt_comma_only.triggered.connect(
        lambda: window.apply_number_display_format("comma_only")
    )

    for act in (
        window.action_num_fmt_international,
        window.action_num_fmt_german,
        window.action_num_fmt_dot_only,
        window.action_num_fmt_comma_only,
    ):
        num_fmt_group.addAction(act)
        num_fmt_menu.addAction(act)

    # Dynamic language menu (auto-populated from locales/*.json)
    window.language_menu = view_menu.addMenu(t("menu.language"))
    window.language_action_group = QActionGroup(window)
    window.language_action_group.setExclusive(True)
    window.language_actions = {}
    active_lang = get_language()
    for lang_code, display_name in available_languages():
        lang_action = QAction(display_name, window)
        lang_action.setCheckable(True)
        lang_action.setChecked(lang_code == active_lang)
        lang_action.setData(lang_code)
        lang_action.triggered.connect(
            lambda _checked=False, code=lang_code: window.request_language_change(code)
        )
        window.language_action_group.addAction(lang_action)
        window.language_menu.addAction(lang_action)
        window.language_actions[lang_code] = lang_action

    view_menu.addSeparator()
    window.action_settings = QAction(t("menu.actions.settings"), window)
    window.action_settings.setToolTip(t("menu.actions.settings_tooltip"))
    window.action_settings.setMenuRole(QAction.MenuRole.PreferencesRole)
    window.action_settings.setShortcut(QKeySequence.StandardKey.Preferences)
    window.action_settings.triggered.connect(window.open_settings_dialog)
    view_menu.addAction(window.action_settings)

    window.action_about = QAction(t("menu.actions.about"), window)
    window.action_about.setMenuRole(QAction.MenuRole.AboutRole)
    window.action_about.triggered.connect(window.open_about_dialog)
    view_menu.addAction(window.action_about)

    # Toolbars (two permanently expanded rows so no buttons hide behind overflow '>>')
    window.main_toolbar = QToolBar(t("toolbar.main"), window)
    window.main_toolbar.setMovable(False)
    window.main_toolbar.setFloatable(False)
    window.main_toolbar.addAction(window.action_open)
    window.main_toolbar.addAction(window.action_save)
    window.main_toolbar.addAction(window.action_export)
    window.main_toolbar.addSeparator()
    window.main_toolbar.addAction(window.action_undo)
    window.main_toolbar.addAction(window.action_redo)
    for hist_action in (
        window.action_open,
        window.action_save,
        window.action_export,
        window.action_undo,
        window.action_redo,
    ):
        btn = window.main_toolbar.widgetForAction(hist_action)
        if isinstance(btn, QToolButton):
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
    window.main_toolbar.addSeparator()
    window.main_toolbar.addAction(window.action_sort)
    window.main_toolbar.addAction(window.action_toggle_autofilter)
    window.main_toolbar.addAction(window.action_standard_filter)
    std_flt_btn = window.main_toolbar.widgetForAction(window.action_standard_filter)
    if isinstance(std_flt_btn, QToolButton):
        std_flt_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
    window.main_toolbar.addAction(window.action_reset_filters)
    window.main_toolbar.addAction(window.action_delete_visible_filtered)
    window.main_toolbar.addAction(window.action_keep_only_filtered)
    window.main_toolbar.addAction(window.action_find)
    window.addToolBar(window.main_toolbar)

    window.addToolBarBreak()

    window.data_toolbar = QToolBar(t("toolbar.data"), window)
    window.data_toolbar.setMovable(False)
    window.data_toolbar.setFloatable(False)
    window.data_toolbar.addAction(window.action_deduplicate)
    window.data_toolbar.addAction(window.action_text_to_cols)
    window.data_toolbar.addAction(window.action_formula_wizard)
    window.data_toolbar.addAction(window.action_python_calc)
    window.data_toolbar.addAction(window.action_recipe_panel)
    window.addToolBar(window.data_toolbar)
