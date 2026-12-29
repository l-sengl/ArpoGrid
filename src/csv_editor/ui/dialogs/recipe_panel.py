"""Recipe & Automation dialog: 1-click JSON templates, Dropzone, Headless-CLI & AI-Prompt export."""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QFontDatabase
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from csv_editor.engine.recipe import (
    Recipe,
    RecipeStep,
    format_recipe_as_prompt,
    sanitize_recipe_filename,
)
from csv_editor.i18n import t
from csv_editor.ui._text_safety import escape_html, safe_plain_dialog_text


class RecipeCodeWarningDialog(QDialog):
    """Security confirmation dialog displaying all Python/Polars expressions in a recipe."""

    def __init__(self, recipe: Recipe, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._recipe = recipe
        self.setWindowTitle(t("dialogs.recipe_security.title"))
        self.resize(680, 420)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        root = QVBoxLayout(self)
        root.setSpacing(10)

        banner = QLabel(
            t(
                "dialogs.recipe_security.warning_banner",
                name=escape_html(recipe.name),
                count=len(recipe.code_steps()),
            ),
            self,
        )
        banner.setTextFormat(Qt.TextFormat.RichText)
        banner.setWordWrap(True)
        banner.setStyleSheet(
            "QLabel { background-color: #FFF3CD; color: #5C3D00; "
            "border: 1px solid #FFCA2C; border-radius: 4px; padding: 8px; }"
        )
        root.addWidget(banner)

        intro = QLabel(t("dialogs.recipe_security.intro"), self)
        intro.setTextFormat(Qt.TextFormat.PlainText)
        intro.setWordWrap(True)
        root.addWidget(intro)

        self.code_preview = QPlainTextEdit(self)
        self.code_preview.setReadOnly(True)
        self.code_preview.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.code_preview.setPlainText(recipe.format_code_steps_preview())
        root.addWidget(self.code_preview, 1)

        note = QLabel(t("dialogs.recipe_security.sandbox_note"), self)
        note.setTextFormat(Qt.TextFormat.PlainText)
        note.setWordWrap(True)
        note.setStyleSheet("QLabel { color: palette(mid); font-size: 11px; }")
        root.addWidget(note)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.btn_cancel = QPushButton(t("common.cancel"), self)
        self.btn_cancel.setDefault(True)
        self.btn_cancel.setAutoDefault(True)
        self.btn_cancel.clicked.connect(self.reject)

        self.btn_proceed = QPushButton(t("dialogs.recipe_security.confirm_run"), self)
        self.btn_proceed.setAutoDefault(False)
        self.btn_proceed.clicked.connect(self.accept)

        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_proceed)
        root.addLayout(btn_row)


def confirm_recipe_code_execution(recipe: Recipe, parent: QWidget | None = None) -> bool:
    """Prompt the user to review and explicitly approve executable Python/Polars recipe steps."""
    if not recipe.contains_code_steps():
        return True
    dlg = RecipeCodeWarningDialog(recipe, parent=parent)
    return dlg.exec() == QDialog.DialogCode.Accepted


class _TemplateDropZone(QLabel):
    """Drag-&-Drop target accepting CSV files to immediately execute the active recipe."""

    csv_dropped = Signal(Path)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            t("dialogs.recipe_panel.dropzone"),
            parent,
        )
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setAcceptDrops(True)
        self.setMinimumHeight(46)
        self.setStyleSheet(
            "QLabel { border: 2px dashed palette(mid); border-radius: 6px; padding: 8px; }"
        )

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    p = Path(url.toLocalFile())
                    if p.is_file() and p.suffix.lower() in (".csv", ".tsv", ".txt"):
                        event.acceptProposedAction()
                        return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    p = Path(url.toLocalFile())
                    if p.is_file() and p.suffix.lower() in (".csv", ".tsv", ".txt"):
                        event.acceptProposedAction()
                        self.csv_dropped.emit(p)
                        return
        event.ignore()


class RecipePanelDialog(QDialog):
    """View, toggle, save (.csvrecipe.json), run, and copy CLI / AI-Prompt specs for recipes."""

    run_recipe_requested = Signal(object, Path, Path)

    def __init__(
        self,
        recipe: Recipe,
        parent: QWidget | None = None,
        *,
        is_external: bool = False,
    ) -> None:
        super().__init__(parent)
        self._base_recipe = recipe
        self._steps: list[RecipeStep] = list(recipe.steps)
        self._is_external_template = bool(is_external)

        self.setWindowTitle(t("dialogs.recipe_panel.title"))
        self.resize(960, 660)

        self._build_ui()
        self._populate_steps()
        self._refresh_previews()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(8)

        # Top bar: Recipe Name + Load Template button
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel(t("dialogs.recipe_panel.recipe_name"), self))
        self.name_edit = QLineEdit(self._base_recipe.name, self)
        name_row.addWidget(self.name_edit, 1)

        self.btn_load_template = QPushButton(t("dialogs.recipe_panel.load_template"), self)
        self.btn_load_template.clicked.connect(self._on_load_template)
        name_row.addWidget(self.btn_load_template)
        root.addLayout(name_row)

        # Import / Export summary line
        self.io_summary_label = QLabel("", self)
        self.io_summary_label.setTextFormat(Qt.TextFormat.RichText)
        root.addWidget(self.io_summary_label)

        # Security notice banner when recipe contains Python/Polars expressions
        self.code_warning_label = QLabel("", self)
        self.code_warning_label.setTextFormat(Qt.TextFormat.PlainText)
        self.code_warning_label.setWordWrap(True)
        self.code_warning_label.setStyleSheet(
            "QLabel { background-color: #FFF3CD; color: #5C3D00; "
            "border: 1px solid #FFCA2C; border-radius: 4px; padding: 6px 8px; }"
        )
        self.code_warning_label.setVisible(False)
        root.addWidget(self.code_warning_label)

        # Splitter: left = step checklist, right = CLI one-liner + AI-Prompt / JSON spec
        splitter = QSplitter(Qt.Orientation.Horizontal, self)

        left_group = QGroupBox(t("dialogs.recipe_panel.group_steps"), self)
        left_layout = QVBoxLayout(left_group)
        self.step_list = QListWidget(self)
        left_layout.addWidget(self.step_list, 1)

        step_btns = QHBoxLayout()
        self.btn_remove_step = QPushButton(t("dialogs.recipe_panel.remove_step"), self)
        self.btn_remove_step.clicked.connect(self._on_remove_selected_step)
        step_btns.addWidget(self.btn_remove_step)
        step_btns.addStretch(1)
        left_layout.addLayout(step_btns)
        splitter.addWidget(left_group)

        right_group = QGroupBox(t("dialogs.recipe_panel.group_cli"), self)
        right_layout = QVBoxLayout(right_group)

        cli_row = QHBoxLayout()
        self.cli_edit = QLineEdit(self)
        self.cli_edit.setReadOnly(True)
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.cli_edit.setFont(mono)
        self.btn_copy_cli = QPushButton(t("dialogs.recipe_panel.copy_cli"), self)
        self.btn_copy_cli.clicked.connect(self._on_copy_cli)
        cli_row.addWidget(self.cli_edit, 1)
        cli_row.addWidget(self.btn_copy_cli)
        right_layout.addLayout(cli_row)

        self.spec_preview = QPlainTextEdit(self)
        self.spec_preview.setReadOnly(True)
        self.spec_preview.setFont(mono)
        right_layout.addWidget(self.spec_preview, 1)

        spec_btns = QHBoxLayout()
        self.btn_copy_prompt = QPushButton(t("dialogs.recipe_panel.copy_prompt"), self)
        self.btn_copy_prompt.clicked.connect(self._on_copy_prompt)
        spec_btns.addStretch(1)
        spec_btns.addWidget(self.btn_copy_prompt)
        right_layout.addLayout(spec_btns)
        splitter.addWidget(right_group)

        splitter.setSizes([360, 580])
        root.addWidget(splitter, 1)

        # Drag & Drop zone for immediate batch execution
        self.drop_zone = _TemplateDropZone(self)
        self.drop_zone.csv_dropped.connect(self._on_csv_dropped)
        root.addWidget(self.drop_zone)

        # Bottom action buttons
        action_row = QHBoxLayout()
        self.btn_save_template = QPushButton(t("dialogs.recipe_panel.save_template"), self)
        self.btn_save_template.clicked.connect(self._on_save_template)
        self.btn_run_on_csv = QPushButton(t("dialogs.recipe_panel.run_on_csv"), self)
        self.btn_run_on_csv.clicked.connect(self._on_run_on_csv)
        self.btn_close = QPushButton(t("common.close"), self)
        self.btn_close.clicked.connect(self.accept)

        action_row.addWidget(self.btn_save_template)
        action_row.addWidget(self.btn_run_on_csv)
        action_row.addStretch(1)
        action_row.addWidget(self.btn_close)
        root.addLayout(action_row)

        # Live preview updates
        self.name_edit.textChanged.connect(self._refresh_previews)
        self.step_list.itemChanged.connect(self._on_step_toggled)

    def _populate_steps(self) -> None:
        self.step_list.blockSignals(True)
        try:
            self.step_list.clear()
            imp = self._base_recipe.import_config
            exp = self._base_recipe.export_config
            imp_desc = (
                t(
                    "dialogs.recipe_panel.io_desc",
                    encoding=imp.get("encoding", "utf-8"),
                    delimiter=imp.get("delimiter", ";"),
                )
                if imp
                else t("dialogs.recipe_panel.io_default")
            )
            exp_desc = (
                t(
                    "dialogs.recipe_panel.io_desc",
                    encoding=exp.get("encoding", "utf-8"),
                    delimiter=exp.get("delimiter", ";"),
                )
                if exp
                else t("dialogs.recipe_panel.io_default")
            )
            self.io_summary_label.setText(
                t(
                    "dialogs.recipe_panel.io_summary",
                    imp=escape_html(imp_desc),
                    exp=escape_html(exp_desc),
                    steps=len(self._steps),
                )
            )
            for idx, step in enumerate(self._steps, start=1):
                item = QListWidgetItem(f"{idx}. {step.label}", self.step_list)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(
                    Qt.CheckState.Checked if step.enabled else Qt.CheckState.Unchecked
                )
        finally:
            self.step_list.blockSignals(False)

    def _on_step_toggled(self, item: QListWidgetItem) -> None:
        row = self.step_list.row(item)
        if 0 <= row < len(self._steps):
            step = self._steps[row]
            self._steps[row] = RecipeStep(
                kind=step.kind,
                params=step.params,
                label=step.label,
                enabled=(item.checkState() == Qt.CheckState.Checked),
            )
            self._refresh_previews()

    def _on_remove_selected_step(self) -> None:
        row = self.step_list.currentRow()
        if 0 <= row < len(self._steps):
            self._steps.pop(row)
            self._populate_steps()
            self._refresh_previews()

    def build_recipe(self) -> Recipe:
        """Build the current `Recipe` reflecting checked/removed steps and name."""
        return Recipe(
            version=self._base_recipe.version,
            name=self.name_edit.text().strip() or t("engine.recipe.untitled"),
            created_at=self._base_recipe.created_at,
            import_config=dict(self._base_recipe.import_config),
            steps=tuple(self._steps),
            export_config=dict(self._base_recipe.export_config),
            engine_version=self._base_recipe.engine_version,
            polars_version=self._base_recipe.polars_version,
        )

    def _build_cli_command(self, recipe: Recipe) -> str:
        safe_name = sanitize_recipe_filename(recipe.name)
        filename = f"{safe_name}.csvrecipe.json"
        if os.name == "nt":
            quoted = subprocess.list2cmdline([filename])
        else:
            quoted = shlex.quote(filename)
        cmd = f"csv-editor run {quoted} --input input.csv --output output.csv"
        if recipe.contains_code_steps() and not self._is_external_template:
            cmd += " --allow-code"
        return cmd

    def _refresh_previews(self) -> None:
        recipe = self.build_recipe()
        self.cli_edit.setText(self._build_cli_command(recipe))
        self.spec_preview.setPlainText(format_recipe_as_prompt(recipe))
        code_count = len(recipe.code_steps())
        if code_count > 0:
            self.code_warning_label.setText(
                t("dialogs.recipe_panel.code_warning_banner", count=code_count)
            )
            self.code_warning_label.setVisible(True)
        else:
            self.code_warning_label.setVisible(False)

    def _on_copy_cli(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self.cli_edit.text())

    def _on_copy_prompt(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self.spec_preview.toPlainText())

    def _on_save_template(self) -> None:
        safe_stem = sanitize_recipe_filename(self.build_recipe().name)
        default_name = f"{safe_stem}.csvrecipe.json"
        filename, _ = QFileDialog.getSaveFileName(
            self,
            t("dialogs.recipe_panel.save_dialog_title"),
            str(Path.home() / default_name),
            t("common.file_filters.recipe_save"),
        )
        if not filename:
            return
        path = Path(filename)
        lower_name = path.name.lower()
        if lower_name.endswith(".csvrecipe"):
            path = path.with_name(f"{path.name}.json")
        elif not lower_name.endswith(".json"):
            path = path.with_name(f"{path.name}.csvrecipe.json")
        try:
            self.build_recipe().save(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(
                self,
                t("dialogs.recipe_panel.save_error_title"),
                safe_plain_dialog_text(
                    t("dialogs.recipe_panel.save_error_msg", path=path, error=exc)
                ),
            )
            return
        QMessageBox.information(
            self,
            t("dialogs.recipe_panel.saved_title"),
            safe_plain_dialog_text(
                t("dialogs.recipe_panel.saved_msg", path=path, name=path.name)
            ),
        )

    def _on_load_template(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            t("dialogs.recipe_panel.load_dialog_title"),
            str(Path.home()),
            t("common.file_filters.recipe_open"),
        )
        if not filename:
            return
        try:
            loaded = Recipe.load(Path(filename))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(
                self,
                t("dialogs.recipe_panel.load_error_title"),
                safe_plain_dialog_text(
                    t("dialogs.recipe_panel.load_error_msg", error=exc)
                ),
            )
            return
        self._base_recipe = loaded
        self._steps = list(loaded.steps)
        self._is_external_template = True
        self.name_edit.setText(loaded.name)
        self._populate_steps()
        self._refresh_previews()

    def _on_csv_dropped(self, input_path: Path) -> None:
        default_out = input_path.with_name(f"{input_path.stem}_processed.csv")
        if default_out.exists():
            reply = QMessageBox.question(
                self,
                t("dialogs.export.overwrite_title"),
                safe_plain_dialog_text(t("dialogs.export.overwrite_msg", name=default_out.name)),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        self.run_recipe_requested.emit(self.build_recipe(), input_path, default_out)

    def _on_run_on_csv(self) -> None:
        in_name, _ = QFileDialog.getOpenFileName(
            self,
            t("dialogs.recipe_panel.pick_input_title"),
            str(Path.home()),
            t("common.file_filters.csv_open_star"),
        )
        if not in_name:
            return
        in_path = Path(in_name)
        default_out = in_path.with_name(f"{in_path.stem}_processed.csv")
        out_name, _ = QFileDialog.getSaveFileName(
            self,
            t("dialogs.recipe_panel.pick_output_title"),
            str(default_out),
            t("common.file_filters.csv_save_simple"),
        )
        if not out_name:
            return
        self.run_recipe_requested.emit(self.build_recipe(), in_path, Path(out_name))
