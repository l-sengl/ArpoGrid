"""Phase 27 tests: Regex column filters (regex / not_regex), live UI validation & recipes."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest
from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtWidgets import QMessageBox

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.operations import (
    get_regex_fallback_warning,
    validate_regex_pattern,
)
from csv_editor.engine.recipe import Recipe, RecipeRunner, format_recipe_as_prompt
from csv_editor.engine.types import (
    BATCH_SIZE,
    CancelToken,
    CsvImportConfig,
    FilterCondition,
    OperationCancelledError,
    SortSpec,
)
from csv_editor.i18n import load_locale_catalog
from csv_editor.ui.dialogs.autofilter import AutoFilterDialog
from csv_editor.ui.dialogs.find_replace import FindReplaceDialog
from csv_editor.ui.main_window import MainWindow


def _write_sample_csv(path: Path) -> Path:
    rows = [
        "code;category;amount;note",
        "ABC-001;Hardware;120;Priority",
        "abc-002;Hardware;85;normal",
        "ABC-123;Software;450;VIP",
        "XYZ-999;Software;300;",
        "DEF-45;Service;50;ok",
        "ABC-item-777;Hardware;199;urgent",
        ";Service;10;empty_code",
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Engine: Regex & Not-Regex Matching, Case Sensitivity & Validation
# ---------------------------------------------------------------------------


def test_validate_regex_pattern_accepts_valid_and_rejects_invalid() -> None:
    assert validate_regex_pattern(r"^ABC.*\d{3}$") is None
    assert validate_regex_pattern(r"^(foo|bar)$", case_sensitive=True) is None
    assert validate_regex_pattern("") is None

    err_bracket = validate_regex_pattern("[unclosed")
    assert err_bracket is not None
    assert "Ungültiger regulärer Ausdruck" in err_bracket

    err_group = validate_regex_pattern("(abc")
    assert err_group is not None
    assert "Ungültiger regulärer Ausdruck" in err_group

    # Look-arounds and backreferences fall back to Python `re`: valid, with performance warning!
    assert validate_regex_pattern("(?<=a)b") is None
    assert validate_regex_pattern(r"(a)\1") is None
    assert validate_regex_pattern(r"^(?!XYZ).*") is None

    assert get_regex_fallback_warning(r"^ABC.*\d{3}$") is None
    assert get_regex_fallback_warning("") is None
    assert get_regex_fallback_warning("[unclosed") is None

    warn_lb = get_regex_fallback_warning("(?<=a)b")
    assert warn_lb is not None
    assert "langsamer" in warn_lb.lower()

    warn_br = get_regex_fallback_warning(r"(a)\1")
    assert warn_br is not None
    assert "Python" in warn_br


def test_regex_and_not_regex_case_sensitivity_and_empty_cells(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = _write_sample_csv(tmp_csv_dir / "regex_basic.csv")
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_code, _c_cat, c_amt, _c_note = (c.col_id for c in snap0.columns)

        # Case-insensitive regex: matches ABC-001, abc-002, ABC-123, ABC-item-777
        snap_ci = engine.apply_filters_and_sort(
            [
                FilterCondition(
                    col_id=c_code, op="regex", value=r"^ABC.*\d{3}$", case_sensitive=False
                )
            ],
            [],
        )
        assert snap_ci.visible_rows == 4
        assert engine.fetch_page(0, 4, [c_code])[c_code] == [
            "ABC-001",
            "abc-002",
            "ABC-123",
            "ABC-item-777",
        ]

        # Case-sensitive regex: excludes lowercase "abc-002"
        snap_cs = engine.apply_filters_and_sort(
            [
                FilterCondition(
                    col_id=c_code, op="regex", value=r"^ABC.*\d{3}$", case_sensitive=True
                )
            ],
            [],
        )
        assert snap_cs.visible_rows == 3
        assert engine.fetch_page(0, 3, [c_code])[c_code] == [
            "ABC-001",
            "ABC-123",
            "ABC-item-777",
        ]

        # Negation (not_regex, case-insensitive): keeps XYZ-999, DEF-45, and empty cell ("")
        snap_not_ci = engine.apply_filters_and_sort(
            [
                FilterCondition(
                    col_id=c_code, op="not_regex", value=r"^ABC.*\d{3}$", case_sensitive=False
                )
            ],
            [],
        )
        assert snap_not_ci.visible_rows == 3
        assert engine.fetch_page(0, 3, [c_code])[c_code] == ["XYZ-999", "DEF-45", ""]

        # Negation (not_regex, case-sensitive): also keeps "abc-002"
        snap_not_cs = engine.apply_filters_and_sort(
            [
                FilterCondition(
                    col_id=c_code, op="not_regex", value=r"^ABC.*\d{3}$", case_sensitive=True
                )
            ],
            [],
        )
        assert snap_not_cs.visible_rows == 4
        assert engine.fetch_page(0, 4, [c_code])[c_code] == ["abc-002", "XYZ-999", "DEF-45", ""]

        # Empty-string regex `^$` matches empty cell; `not_regex` `^$` excludes it
        snap_empty = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_code, op="regex", value=r"^$")],
            [],
        )
        assert snap_empty.visible_rows == 1
        assert engine.fetch_page(0, 1, [c_code])[c_code] == [""]

        snap_non_empty = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_code, op="not_regex", value=r"^$")],
            [],
        )
        assert snap_non_empty.visible_rows == 6

        # Regex on numeric column (Int64) works via string cast: 3-digit amounts
        snap_num = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_amt, op="regex", value=r"^\d{3}$")],
            [],
        )
        assert snap_num.visible_rows == 4
        assert engine.fetch_page(0, 4, [c_amt])[c_amt] == [120, 450, 300, 199]

        # Explicit None in overlay is also treated as "" for `^$` and `not_regex`
        engine.apply_filters_and_sort([], [])
        engine.set_cells([(4, c_code, None)])
        snap_null_empty = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_code, op="regex", value=r"^$")],
            [],
        )
        assert snap_null_empty.visible_rows == 2


def test_invalid_regex_raises_value_error_cleanly(tmp_csv_dir: Path, tmp_path: Path) -> None:
    csv_path = _write_sample_csv(tmp_csv_dir / "regex_invalid.csv")
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_code = snap0.columns[0].col_id

        with pytest.raises(ValueError, match="Ungültiger regulärer Ausdruck"):
            engine.apply_filters_and_sort(
                [FilterCondition(col_id=c_code, op="regex", value="[unclosed")],
                [],
            )

        with pytest.raises(ValueError, match="Ungültiger regulärer Ausdruck"):
            engine.apply_filters_and_sort(
                [FilterCondition(col_id=c_code, op="not_regex", value="(abc")],
                [],
            )

        # Snapshot remains unchanged after validation error
        assert engine.current_snapshot.visible_rows == 7
        assert engine.current_snapshot.active_filters == ()


def test_python_regex_fallback_filter_find_replace_and_cascade(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = _write_sample_csv(tmp_csv_dir / "regex_py_fallback.csv")
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_code, c_cat, c_amt, _c_note = (c.col_id for c in snap0.columns)

        # 1. Negative lookahead: rows whose code does NOT start with ABC (case-insensitive)
        snap_la = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_code, op="regex", value=r"^(?!ABC).+$")],
            [],
        )
        assert snap_la.visible_rows == 2
        assert engine.fetch_page(0, 2, [c_code])[c_code] == ["XYZ-999", "DEF-45"]

        # 2. Positive lookbehind + combined Polars filter + sort
        snap_lb = engine.apply_filters_and_sort(
            [
                FilterCondition(
                    col_id=c_code, op="regex", value=r"(?<=ABC-)\d{3}$", case_sensitive=True
                ),
                FilterCondition(col_id=c_cat, op="equals", value="Hardware"),
            ],
            [SortSpec(col_id=c_amt, descending=True)],
        )
        assert snap_lb.visible_rows == 1
        assert engine.fetch_page(0, 1, [c_code])[c_code] == ["ABC-001"]

        # 3. Backreference with not_regex + cascading distinct_column_sample
        snap_br = engine.apply_filters_and_sort(
            [
                FilterCondition(col_id=c_code, op="regex", value=r"(\d)\1"),
                FilterCondition(col_id=c_cat, op="not_equals", value="Service"),
            ],
            [],
        )
        # Repeated digits: ABC-001 (00), abc-002 (00), XYZ-999 (99), ABC-item-777 (77)
        assert snap_br.visible_rows == 4
        cats, has_more = engine.distinct_column_sample(c_cat, limit=50, cascade=True)
        assert has_more is False
        assert set(cats) == {"Hardware", "Software"}

        # 4. find_next with lookbehind
        engine.apply_filters_and_sort([], [])
        hit = engine.find_next(
            r"(?<=ABC-)123", start_row=0, start_col=0, col_ids=[c_code], regex=True
        )
        assert hit == (2, c_code)

        # 5. replace_all (global) with lookbehind & capture group `$1`
        snap_rep, cnt = engine.replace_all(
            query=r"(?<=ABC-)(\d{3})",
            replacement="ID$1",
            col_ids=[c_code],
            regex=True,
            case_sensitive=True,
        )
        assert cnt == 2
        assert snap_rep.visible_rows == 7
        codes_after = engine.fetch_page(0, 7, [c_code])[c_code]
        assert codes_after[0] == "ABC-ID001"
        assert codes_after[1] == "abc-002"
        assert codes_after[2] == "ABC-ID123"

        # 6. replace_all in selection with lookahead (both small & streaming threshold paths)
        _snap_sel, sel_cnt = engine.replace_all(
            query=r"ID(?=\d{3})",
            replacement="NUM-",
            col_ids=[c_code],
            regex=True,
            case_sensitive=True,
            selection_blocks=[(slice(0, 2), [c_code])],
        )
        assert sel_cnt == 1
        codes_sel = engine.fetch_page(0, 3, [c_code])[c_code]
        assert codes_sel[0] == "ABC-NUM-001"
        assert codes_sel[2] == "ABC-ID123"

        # Also test streaming path of replace_in_selection_op via low promotion_threshold
        from csv_editor.engine.operations import replace_in_selection_op

        cols_out, ov_out, stream_cnt = replace_in_selection_op(
            snapshot=engine.current_snapshot,
            query=r"(?<=ABC-)ID(\d{3})",
            replacement="STR-$1",
            selection_blocks=[(slice(0, 7), [c_code])],
            regex=True,
            case_sensitive=True,
            overlay=engine._get_overlay_for(engine.current_snapshot),
            temp_store=engine._temp_store,
            promotion_threshold=1,
        )
        assert stream_cnt == 1
        assert ov_out is not None
        assert cols_out[0].ipc_path is not None
        out_arr = engine._temp_store.get_column_batch(
            cols_out[0].ipc_path, 0, cols_out[0].physical_name
        )
        assert out_arr.to_pylist()[2] == "ABC-STR-123"


# ---------------------------------------------------------------------------
# 2. Overlay, Inserted Rows, Combinations, Sorting, Delete Filtered & Undo
# ---------------------------------------------------------------------------


def test_regex_with_overlay_inserted_rows_combined_filters_sort_delete_and_undo(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = _write_sample_csv(tmp_csv_dir / "regex_combo.csv")
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_code, c_cat, c_amt, _c_note = (c.col_id for c in snap0.columns)

        # Edit existing row in overlay so it now matches ^ABC.*\d{3}$
        engine.set_cells([(4, c_code, "ABC-555")])
        # Insert a new row at the top that matches regex too
        engine.insert_rows(0, 1)
        engine.set_cells([(0, c_code, "ABC-888"), (0, c_cat, "Hardware"), (0, c_amt, 999)])

        # Combine regex on `code` + equals on `category` + sort by `amount` DESC
        snap_combo = engine.apply_filters_and_sort(
            [
                FilterCondition(
                    col_id=c_code, op="regex", value=r"^ABC.*\d{3}$", case_sensitive=True
                ),
                FilterCondition(col_id=c_cat, op="equals", value="Hardware"),
            ],
            [SortSpec(col_id=c_amt, descending=True)],
        )
        # Matches: ABC-888 (999, inserted), ABC-item-777 (199), ABC-001 (120)
        # Excludes: abc-002 (case), ABC-123 (Software), ABC-555 (Service)
        assert snap_combo.visible_rows == 3
        page = engine.fetch_page(0, 3, [c_code, c_amt])
        assert page[c_code] == ["ABC-888", "ABC-item-777", "ABC-001"]
        assert page[c_amt] == [999, 199, 120]

        # Cascading distinct_column_sample on `category` respects regex filter on `code`
        cats, has_more = engine.distinct_column_sample(c_cat, limit=100, cascade=True)
        assert has_more is False
        assert set(cats) == {"Hardware", "Software", "Service"}

        # Delete filtered rows ("Angezeigte Reihen löschen") -> removes those 3 rows, 5 remain
        snap_deleted = engine.delete_filtered_rows(keep_instead_of_delete=False)
        assert snap_deleted.total_rows == 5
        assert snap_deleted.visible_rows == 5
        remaining_codes = engine.fetch_page(0, 5, [c_code])[c_code]
        assert "ABC-888" not in remaining_codes
        assert "ABC-001" not in remaining_codes
        assert "ABC-item-777" not in remaining_codes
        assert "ABC-555" in remaining_codes

        # Undo restores the filtered view (3 visible of 8 total)
        snap_undo = engine.undo()
        assert snap_undo.total_rows == 8
        assert snap_undo.visible_rows == 3
        assert engine.fetch_page(0, 3, [c_code])[c_code] == ["ABC-888", "ABC-item-777", "ABC-001"]

        # Redo reapplies deletion
        snap_redo = engine.redo()
        assert snap_redo.total_rows == 5


# ---------------------------------------------------------------------------
# 3. Multi-Batch (> 65,536 rows) Streaming & Cancellation
# ---------------------------------------------------------------------------


def test_regex_filter_multi_batch_and_cancellation(tmp_csv_dir: Path, tmp_path: Path) -> None:
    row_count = BATCH_SIZE + 500  # 66,036 rows -> spans 2 Arrow IPC batches
    csv_path = tmp_csv_dir / "multi_batch_regex.csv"
    lines = ["id;tag"]
    for i in range(row_count):
        tag = f"ABC-{i:05d}" if i % 1000 == 0 else f"ZZZ-{i:05d}"
        lines.append(f"{i};{tag}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        _c_id, c_tag = (c.col_id for c in snap0.columns)

        snap_match = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_tag, op="regex", value=r"^ABC-\d{5}$")],
            [],
        )
        expected_matches = (row_count - 1) // 1000 + 1  # 0, 1000, ..., 66000 -> 67 rows
        assert snap_match.visible_rows == expected_matches

        snap_neg = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_tag, op="not_regex", value=r"^ABC-\d{5}$")],
            [],
        )
        assert snap_neg.visible_rows == row_count - expected_matches

        # Cooperative cancellation aborts cleanly
        token = CancelToken()
        token.cancel()
        with pytest.raises(OperationCancelledError):
            engine.apply_filters_and_sort(
                [FilterCondition(col_id=c_tag, op="regex", value=r"^ABC-")],
                [],
                cancel=token,
            )


# ---------------------------------------------------------------------------
# 4. Recipe Recording, JSON Roundtrip & Headless Replay
# ---------------------------------------------------------------------------


def test_regex_filter_recipe_recording_and_replay(tmp_csv_dir: Path, tmp_path: Path) -> None:
    in1 = _write_sample_csv(tmp_csv_dir / "rec_in1.csv")
    in2 = tmp_csv_dir / "rec_in2.csv"
    in2.write_text(
        "code;category;amount;note\n"
        "ABC-900;Hardware;250;ok\n"
        "abc-901;Hardware;100;low\n"
        "ABC-902;Software;300;skip\n"
        "XYZ-100;Hardware;400;other\n",
        encoding="utf-8",
    )
    out2 = tmp_path / "rec_out2.csv"
    recipe_file = tmp_path / "regex_filter.csvrecipe.json"

    with CsvEngine(temp_root=tmp_path / "temp_rec") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=in1, delimiter=";"))
        c_code, c_cat, _c_amt, _c_note = (c.col_id for c in snap0.columns)

        engine.apply_filters_and_sort(
            [
                FilterCondition(
                    col_id=c_code, op="regex", value=r"^ABC-\d{3}$", case_sensitive=True
                ),
                FilterCondition(
                    col_id=c_cat, op="not_regex", value=r"^Soft", case_sensitive=False
                ),
            ],
            [],
        )
        engine.delete_filtered_rows(keep_instead_of_delete=True)
        recipe = engine.get_active_recipe(name="Regex Pipeline")
        recipe.save(recipe_file)

        prompt_text = format_recipe_as_prompt(recipe)
        assert "=~ /^ABC-\\d{3}$/ [Aa]" in prompt_text
        assert "!~ /^Soft/" in prompt_text

    loaded_recipe = Recipe.load(recipe_file)
    RecipeRunner.run(loaded_recipe, in2, out2, temp_root=tmp_path / "temp_run")

    result_lines = out2.read_text(encoding="utf-8").splitlines()
    # Only ABC-900 (Hardware) survives both regex ^ABC-\d{3}$ (case-sensitive) and not_regex ^Soft
    assert len(result_lines) == 2
    assert result_lines[0] == "code;category;amount;note"
    assert result_lines[1].startswith("ABC-900;Hardware;250;")


# ---------------------------------------------------------------------------
# 5. UI Tests: AutoFilterDialog Live Validation & MainWindow Indicators
# ---------------------------------------------------------------------------


def test_autofilter_dialog_regex_operators_and_live_validation(qtbot) -> None:
    dlg = AutoFilterDialog(
        col_id="c0",
        col_name="code",
        distinct_values=["ABC-001", "abc-002", "XYZ-999"],
        has_more=False,
    )
    qtbot.addWidget(dlg)
    dlg.show()

    # Locate both regex operators in combo box
    regex_idx = dlg._op_combo.findData("regex")
    not_regex_idx = dlg._op_combo.findData("not_regex")
    assert regex_idx >= 0
    assert not_regex_idx >= 0
    assert dlg._op_combo.itemText(regex_idx) == "Entspricht Regex"
    assert dlg._op_combo.itemText(not_regex_idx) == "Entspricht Regex nicht"

    # Select "Entspricht Regex"
    dlg._op_combo.setCurrentIndex(regex_idx)
    assert dlg._case_check.isEnabled()
    assert "Regex" in dlg._val1_edit.placeholderText()
    assert dlg.is_regex_valid is True
    assert dlg._apply_btn.isEnabled()

    # Enter invalid regex -> red highlight, error label visible, Apply disabled
    dlg._val1_edit.setText("[unclosed")
    assert dlg.is_regex_valid is False
    assert dlg.regex_error is not None
    assert "Ungültiger regulärer Ausdruck" in dlg.regex_error
    assert dlg._regex_error_label.isVisible()
    assert "#D32F2F" in dlg._val1_edit.styleSheet()
    assert not dlg._apply_btn.isEnabled()

    # Programmatic _on_apply with invalid regex warns and does not accept
    warned: list[str] = []
    orig_warn = QMessageBox.warning
    try:
        QMessageBox.warning = staticmethod(
            lambda _p, title, text: warned.append(f"{title}: {text}")
        )
        dlg._on_apply()
    finally:
        QMessageBox.warning = orig_warn
    assert len(warned) == 1
    assert dlg.result() != AutoFilterDialog.DialogCode.Accepted

    # Enter lookahead regex -> non-blocking amber warning, Apply stays enabled!
    dlg._val1_edit.setText(r"^(?!XYZ).*")
    assert dlg.is_regex_valid is True
    assert dlg.regex_error is None
    assert dlg.regex_warning is not None
    assert "langsamer" in dlg.regex_warning.lower()
    assert not dlg._regex_error_label.isVisible()
    assert dlg._regex_warning_label.isVisible()
    assert "#F57C00" in dlg._val1_edit.styleSheet()
    assert dlg._apply_btn.isEnabled()

    # Enter valid regex with case-sensitive checked -> error & warning clear, Apply re-enabled
    dlg._val1_edit.setText(r"^ABC.*\d{3}$")
    dlg._case_check.setChecked(True)
    assert dlg.is_regex_valid is True
    assert dlg.regex_error is None
    assert dlg.regex_warning is None
    assert not dlg._regex_error_label.isVisible()
    assert not dlg._regex_warning_label.isVisible()
    assert dlg._val1_edit.styleSheet() == ""
    assert dlg._apply_btn.isEnabled()

    conds = dlg.build_conditions()
    assert conds == [
        FilterCondition(col_id="c0", op="regex", value=r"^ABC.*\d{3}$", case_sensitive=True)
    ]

    # Switch to "Entspricht Regex nicht" and verify restoration on re-open
    dlg._op_combo.setCurrentIndex(not_regex_idx)
    assert dlg._case_check.isEnabled()
    neg_conds = dlg.build_conditions()
    assert neg_conds == [
        FilterCondition(col_id="c0", op="not_regex", value=r"^ABC.*\d{3}$", case_sensitive=True)
    ]

    dlg_reopen = AutoFilterDialog(
        col_id="c0",
        col_name="code",
        distinct_values=["ABC-001", "abc-002", "XYZ-999"],
        has_more=False,
        existing_conditions=neg_conds,
    )
    qtbot.addWidget(dlg_reopen)
    assert dlg_reopen._op_combo.currentData() == "not_regex"
    assert dlg_reopen._val1_edit.text() == r"^ABC.*\d{3}$"
    assert dlg_reopen._case_check.isChecked() is True
    assert dlg_reopen.is_regex_valid is True


def test_find_replace_dialog_regex_warning_and_validation(qtbot) -> None:
    dlg = FindReplaceDialog()
    qtbot.addWidget(dlg)
    dlg.show()

    dlg.regex_check.setChecked(True)
    dlg.find_edit.setText("[unclosed")
    assert dlg.is_regex_valid is False
    assert dlg.regex_error is not None
    assert dlg.regex_warning is None
    assert dlg.regex_error_label.isVisible()
    assert not dlg.regex_warning_label.isVisible()
    assert not dlg.find_next_btn.isEnabled()
    assert not dlg.replace_all_btn.isEnabled()

    # Lookbehind -> non-blocking warning, buttons enabled
    dlg.find_edit.setText(r"(?<=ABC-)\d+")
    assert dlg.is_regex_valid is True
    assert dlg.regex_error is None
    assert dlg.regex_warning is not None
    assert not dlg.regex_error_label.isVisible()
    assert dlg.regex_warning_label.isVisible()
    assert dlg.find_next_btn.isEnabled()
    assert dlg.replace_all_btn.isEnabled()

    # Unchecking regex clears warning
    dlg.regex_check.setChecked(False)
    assert dlg.regex_warning is None
    assert not dlg.regex_warning_label.isVisible()


def test_memory_mode_ui_labels_have_no_hardware_target_references() -> None:
    forbidden = ("laptop", "aws", "workstation", "workspaces")
    for lang in ("de", "en"):
        catalog = load_locale_catalog(lang)
        for key in (
            "common.memory_modes.auto",
            "common.memory_modes.eco",
            "common.memory_modes.turbo",
            "common.memory_modes.turbo_menu",
            "dialogs.turbo_memory.title",
            "dialogs.turbo_memory.label",
        ):
            val = catalog[key].lower()
            for term in forbidden:
                assert term not in val, f"Unexpected hardware term {term!r} in {lang}:{key}={val!r}"


def test_main_window_regex_filter_header_and_status_indicators(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = _write_sample_csv(tmp_csv_dir / "ui_regex.csv")
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_code, c_cat, _c_amt, _c_note = (c.col_id for c in snap.columns)

        win = MainWindow(engine=engine)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.show()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

        # Apply regex filter asynchronously via MainWindow helper
        win._apply_filters_and_sort_async(
            [
                FilterCondition(
                    col_id=c_code, op="regex", value=r"^ABC.*\d{3}$", case_sensitive=False
                )
            ],
            [],
            title="Autofilter: code",
        )
        qtbot.waitUntil(lambda: win.table_model.data_row_count == 4, timeout=3000)

        # Header indicator shows both filter funnel and [.*] regex badge + tooltip
        hdr0 = str(win.table_model.headerData(0, Qt.Orientation.Horizontal))
        assert "⏷" in hdr0
        assert "[.*]" in hdr0
        assert win.table_model.is_column_regex_filtered(0) is True
        assert win.table_model.is_column_regex_filtered(1) is False
        tip0 = str(
            win.table_model.headerData(0, Qt.Orientation.Horizontal, Qt.ItemDataRole.ToolTipRole)
        )
        assert r"^ABC.*\d{3}$" in tip0

        # Status bar indicates active Regex filter
        assert "(gefiltert, Regex)" in win.row_count_label.text()
        assert "4 von 7" in win.row_count_label.text()
        assert r"^ABC.*\d{3}$" in win.row_count_label.toolTip()

        # Apply second regex filter (negated) on category -> status shows "Regex: 2"
        win._apply_filters_and_sort_async(
            [
                FilterCondition(col_id=c_code, op="regex", value=r"^ABC.*\d{3}$"),
                FilterCondition(col_id=c_cat, op="not_regex", value=r"^Soft"),
            ],
            [],
            title="Autofilter: category",
        )
        qtbot.waitUntil(lambda: win.table_model.data_row_count == 3, timeout=3000)
        assert "(gefiltert, Regex: 2)" in win.row_count_label.text()
        assert win.table_model.is_column_regex_filtered(1) is True

        # Reset filters clears both header and status bar indicators
        win.reset_all_filters()
        qtbot.waitUntil(lambda: win.table_model.data_row_count == 7, timeout=3000)
        assert win.table_model.is_column_regex_filtered(0) is False
        assert "[.*]" not in str(win.table_model.headerData(0, Qt.Orientation.Horizontal))
        assert "Regex" not in win.row_count_label.text()

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


# ---------------------------------------------------------------------------
# 6. Architecture Boundary Guard (engine Qt-free, ui pyarrow-free)
# ---------------------------------------------------------------------------


def test_phase27_architecture_boundaries() -> None:
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import csv_editor.engine.operations; "
            "assert not any(m.startswith('PySide6') for m in sys.modules)",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0

    ui_files = [
        Path("src/csv_editor/ui/dialogs/autofilter.py"),
        Path("src/csv_editor/ui/table_model.py"),
        Path("src/csv_editor/ui/table_view.py"),
        Path("src/csv_editor/ui/main_window.py"),
    ]
    for path in ui_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("pyarrow"), f"pyarrow import in {path}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("pyarrow"), f"pyarrow import in {path}"
