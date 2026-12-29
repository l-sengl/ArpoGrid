"""Phase 4 tests: Autofilter, multi-column sorting, find/replace, selection stats & UI."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QItemSelection, QItemSelectionModel, Qt, QThreadPool

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import (
    CsvImportConfig,
    FilterCondition,
    SortSpec,
)
from csv_editor.ui.dialogs.autofilter import AutoFilterDialog
from csv_editor.ui.dialogs.find_replace import FindReplaceDialog
from csv_editor.ui.dialogs.sort_dialog import SortDialog
from csv_editor.ui.main_window import MainWindow


def _write_sales_csv(path: Path) -> Path:
    rows = [
        "country;product;revenue;note",
        "DE;Alpha;100.5;ok",
        "DE;Beta;20.0;",
        "US;Gamma;300.0;VIP",
        "DE;Delta;50.0;vip",
        "FR;Alpha;15.5;check",
        "US;Beta;;empty_rev",
        "AT;Epsilon;1200.0;Big Deal",
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Engine: Filtering & Critical "Edit while Filtered -> Clear Filter" Scenario
# ---------------------------------------------------------------------------


def test_filter_operators_and_edit_sticks_to_original_row(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = _write_sales_csv(tmp_csv_dir / "sales.csv")
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_country, c_prod, c_rev, c_note = (c.col_id for c in snap0.columns)

        # 1. Filter: country == "DE" -> physical rows 0 (Alpha), 1 (Beta), 3 (Delta)
        snap_de = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_country, op="equals", value="DE")],
            [],
        )
        assert snap_de.visible_rows == 3
        assert snap_de.total_rows == 7
        assert engine.fetch_page(0, 3, [c_prod])[c_prod] == ["Alpha", "Beta", "Delta"]

        # 2. CRITICAL: Edit visual row 2 (which is physical row 3: Delta) while filtered!
        engine.set_cells([(2, c_note, "EDITED_WHILE_FILTERED")])
        assert engine.fetch_page(2, 1, [c_note])[c_note] == ["EDITED_WHILE_FILTERED"]

        # 3. Clear filter -> edit MUST sit on original physical row 3!
        snap_all = engine.apply_filters_and_sort([], [])
        assert snap_all.visible_rows == 7
        assert snap_all.view_row_ids_path is None
        all_notes = engine.fetch_page(0, 7, [c_note])[c_note]
        assert all_notes[3] == "EDITED_WHILE_FILTERED"
        assert all_notes[0] == "ok"

        # 4. Numeric filter: revenue between 20 and 300 -> rows 0 (100.5), 1 (20), 2 (300), 3 (50)
        snap_between = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_rev, op="between", value="20", value2="300")],
            [],
        )
        assert snap_between.visible_rows == 4
        assert engine.fetch_page(0, 4, [c_prod])[c_prod] == ["Alpha", "Beta", "Gamma", "Delta"]

        # 5. Regex + case sensitivity + is_empty / not_empty / in_set
        snap_regex = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_note, op="regex", value="^vip$", case_sensitive=False)],
            [],
        )
        assert snap_regex.visible_rows == 1  # row 2 ("VIP"); row 3 was edited!

        snap_empty = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_note, op="is_empty")],
            [],
        )
        assert snap_empty.visible_rows == 1
        assert engine.fetch_page(0, 1, [c_prod])[c_prod] == ["Beta"]

        snap_in = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_country, op="in_set", value=("AT", "FR"))],
            [],
        )
        assert snap_in.visible_rows == 2
        assert engine.fetch_page(0, 2, [c_country])[c_country] == ["FR", "AT"]


# ---------------------------------------------------------------------------
# Engine: Multi-Column Sorting (Numeric + String + Nulls Last + Overlay)
# ---------------------------------------------------------------------------


def test_multi_column_sort_numeric_and_nulls_last(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = _write_sales_csv(tmp_csv_dir / "sort.csv")
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_country, c_prod, c_rev, _c_note = (c.col_id for c in snap0.columns)

        # Sort by country ASC, revenue DESC (nulls last!)
        snap_sorted = engine.apply_filters_and_sort(
            [],
            [
                SortSpec(col_id=c_country, descending=False, nulls_last=True),
                SortSpec(col_id=c_rev, descending=True, nulls_last=True),
            ],
        )
        assert snap_sorted.visible_rows == 7
        page = engine.fetch_page(0, 7, [c_country, c_prod, c_rev])
        assert page[c_country] == ["AT", "DE", "DE", "DE", "FR", "US", "US"]
        # DE revenues descending numerically: 100.5 -> 50.0 -> 20.0 (NOT lexicographic!)
        assert page[c_rev][1:4] == [100.5, 50.0, 20.0]
        # US: 300.0 first, None last
        assert page[c_rev][5:7] == [300.0, None]

        # Numeric sort alone: verify 1200.0 > 300.0 > 100.5 > 50.0 > 20.0 > 15.5 > None
        engine.apply_filters_and_sort(
            [],
            [SortSpec(col_id=c_rev, descending=True, nulls_last=True)],
        )
        revs = engine.fetch_page(0, 7, [c_rev])[c_rev]
        assert revs == [1200.0, 300.0, 100.5, 50.0, 20.0, 15.5, None]


# ---------------------------------------------------------------------------
# Engine: distinct_column_sample, find_next, replace_all & SelectionStats
# ---------------------------------------------------------------------------


def test_distinct_column_sample_with_limit(tmp_csv_dir: Path, tmp_path: Path) -> None:
    csv_path = tmp_csv_dir / "distinct.csv"
    lines = ["k"] + [f"val_{i:03d}" for i in range(50)]
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        cid = snap.columns[0].col_id

        vals, has_more = engine.distinct_column_sample(cid, limit=10)
        assert len(vals) == 10
        assert has_more is True

        all_vals, has_more_all = engine.distinct_column_sample(cid, limit=100)
        assert len(all_vals) == 50
        assert has_more_all is False


def test_find_next_wrap_around_and_replace_all_with_undo(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = _write_sales_csv(tmp_csv_dir / "find_rep.csv")
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        c_country, c_prod, _c_rev, c_note = (c.col_id for c in snap0.columns)

        # Find "vip" case-insensitive starting from row 0, col 0 -> row 2 ("VIP")
        hit1 = engine.find_next("vip", start_row=0, start_col=0)
        assert hit1 == (2, c_note)

        # Next from row 3, col 0 -> row 3 ("vip")
        hit2 = engine.find_next("vip", start_row=3, start_col=0)
        assert hit2 == (3, c_note)

        # Wrap-around from row 4, col 0 -> wraps back to row 2 ("VIP")!
        hit3 = engine.find_next("vip", start_row=4, start_col=0)
        assert hit3 == (2, c_note)

        # Regex search scoped to product column
        hit_re = engine.find_next(
            r"^(Gam|Eps)", start_row=0, start_col=0, col_ids=[c_prod], regex=True
        )
        assert hit_re == (2, c_prod)

        # Insert a synthetic row with "vip" and replace_all case-insensitive across c_note
        engine.insert_rows(0, 1)
        engine.set_cells([(0, c_note, "super vip")])

        snap_rep, count = engine.replace_all(
            query="vip",
            replacement="GOLD",
            col_ids=[c_note],
            regex=False,
            case_sensitive=False,
        )
        assert count == 3  # inserted row 0 + original rows 2 & 3 (now visual 3 & 4)
        notes = engine.fetch_page(0, 8, [c_note])[c_note]
        assert notes[0] == "super GOLD"
        assert notes[3] == "GOLD"
        assert notes[4] == "GOLD"
        # Untouched column kept original IPC path
        assert snap_rep.columns[0].ipc_path == snap0.columns[0].ipc_path

        # Undo replace_all restores previous values
        engine.undo()
        notes_undo = engine.fetch_page(0, 8, [c_note])[c_note]
        assert notes_undo[0] == "super vip"
        assert notes_undo[3] == "VIP"
        assert notes_undo[4] == "vip"


def test_compute_selection_stats_with_german_decimals_and_text(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = tmp_csv_dir / "stats.csv"
    csv_path.write_text(
        "a;b\n10;12,50\n20;text\n;1.000,50\n30;\n",
        encoding="utf-8",
    )
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        c0, c1 = (c.col_id for c in snap.columns)

        stats = engine.compute_selection_stats([slice(0, 4)], [c0, c1])
        assert stats.cell_count == 8
        assert stats.non_empty_count == 6
        assert stats.numeric_count == 5  # 10, 20, 30, 12.50, 1000.50
        assert stats.sum_val == pytest.approx(1073.0)
        assert stats.avg_val == pytest.approx(1073.0 / 5)
        assert stats.min_val == pytest.approx(10.0)
        assert stats.max_val == pytest.approx(1000.5)


# ---------------------------------------------------------------------------
# UI Tests: AutoFilterDialog, SortDialog, FindReplaceDialog, MainWindow Statusbar
# ---------------------------------------------------------------------------


def test_phase4_dialogs_and_mainwindow_statusbar_stats(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = _write_sales_csv(tmp_csv_dir / "ui_phase4.csv")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_country, _c_prod, c_rev, _c_note = (c.col_id for c in snap.columns)

        # 1. AutoFilterDialog unit test
        af_dlg = AutoFilterDialog(
            col_id=c_country,
            col_name="country",
            distinct_values=["AT", "DE", "FR", "US"],
            has_more=True,
        )
        qtbot.addWidget(af_dlg)
        # Uncheck "FR" and "US" with has_more=True -> builds not_in_set("FR", "US")
        # so unseen values beyond the sample are never silently dropped (Phase 52f)
        af_dlg._value_list.item(2).setCheckState(Qt.CheckState.Unchecked)
        af_dlg._value_list.item(3).setCheckState(Qt.CheckState.Unchecked)
        conds = af_dlg.build_conditions()
        assert len(conds) == 1
        assert conds[0].op == "not_in_set"
        assert set(conds[0].value) == {"FR", "US"}

        # 2. SortDialog unit test
        sort_dlg = SortDialog(columns=snap.columns)
        qtbot.addWidget(sort_dlg)
        assert sort_dlg.level_count == 1
        sort_dlg.add_level(SortSpec(col_id=c_rev, descending=True))
        assert sort_dlg.level_count == 2
        sorts = sort_dlg.get_sorts()
        assert len(sorts) == 2
        assert sorts[1].col_id == c_rev and sorts[1].descending is True

        # 3. FindReplaceDialog unit test
        fr_dlg = FindReplaceDialog()
        qtbot.addWidget(fr_dlg)
        fr_dlg.set_columns(snap.columns)
        received: list[tuple[str, object, bool, bool]] = []
        fr_dlg.find_next_requested.connect(lambda q, c, r, cs: received.append((q, c, r, cs)))
        fr_dlg.find_edit.setText("VIP")
        fr_dlg.find_next_btn.click()
        assert received == [("VIP", None, False, False)]

        # 4. MainWindow live status bar stats + filtered row display + reset filters button
        win = MainWindow(engine=engine)
        qtbot.addWidget(win)
        win.table_model.set_snapshot(snap)
        win.show()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=3000)

        # Select revenue column rows 0..3 -> debounced async status bar stats appear
        sel = win.table_view.selectionModel()
        sel.select(
            QItemSelection(win.table_model.index(0, 2), win.table_model.index(3, 2)),
            QItemSelectionModel.SelectionFlag.ClearAndSelect,
        )
        qtbot.waitUntil(
            lambda: "Summe: 470.5" in win.selection_stats_label.text(),
            timeout=3000,
        )
        assert "Anzahl: 4" in win.selection_stats_label.text()
        assert "Numerisch: 4" in win.selection_stats_label.text()

        # Apply a filter and verify status bar shows "3 von 7 (gefiltert)" + reset button visible
        snap_filtered = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_country, op="equals", value="DE")],
            [],
        )
        win.table_model.apply_snapshot(snap_filtered)
        assert "3 von 7 (gefiltert)" in win.row_count_label.text()
        assert win.reset_filters_button.isVisible()
        assert "⏷" in str(win.table_model.headerData(0, Qt.Orientation.Horizontal))

        # Click "Alle Filter zurücksetzen" button -> restores all 7 rows asynchronously
        win.reset_filters_button.click()
        qtbot.waitUntil(
            lambda: (
                win.table_model.data_row_count == 7 and not win.reset_filters_button.isVisible()
            ),
            timeout=3000,
        )

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


# ---------------------------------------------------------------------------
# Phase 5: Mass Operations (Delete Filtered, N-th, Dedup, Text, Split) + Undo
# ---------------------------------------------------------------------------


def test_delete_filtered_rows_both_modes_and_undo(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = _write_sales_csv(tmp_csv_dir / "del_filt.csv")
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_country, c_prod, _c_rev, _c_note = (c.col_id for c in snap0.columns)
        base_ipc = snap0.columns[0].ipc_path

        # Filter country == "DE" (3 rows visible: Alpha, Beta, Delta)
        engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_country, op="equals", value="DE")],
            [],
        )

        # Mode A: Delete currently visible (filtered) rows -> 4 non-DE rows remain, filter cleared
        snap_del = engine.delete_filtered_rows(keep_instead_of_delete=False)
        assert snap_del.total_rows == 4
        assert snap_del.visible_rows == 4
        assert snap_del.active_filters == ()
        assert snap_del.view_row_ids_path is None
        # Zero string columns rewritten!
        assert snap_del.columns[0].ipc_path == base_ipc
        assert engine.fetch_page(0, 4, [c_country])[c_country] == ["US", "FR", "US", "AT"]

        # Undo restores the filtered state with all 7 base rows
        snap_undo = engine.undo()
        assert snap_undo.total_rows == 7
        assert snap_undo.visible_rows == 3

        # Mode B: Keep ONLY visible (filtered) rows -> 3 DE rows remain
        snap_keep = engine.delete_filtered_rows(keep_instead_of_delete=True)
        assert snap_keep.total_rows == 3
        assert snap_keep.visible_rows == 3
        assert snap_keep.active_filters == ()
        assert engine.fetch_page(0, 3, [c_prod])[c_prod] == ["Alpha", "Beta", "Delta"]

        # Undo + Redo works cleanly
        engine.undo()
        assert engine.current_snapshot.total_rows == 7
        engine.redo()
        assert engine.current_snapshot.total_rows == 3


def test_delete_every_nth_row_all_and_visible_only(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = tmp_csv_dir / "nth.csv"
    lines = ["id;grp"] + [f"{i};{'A' if i % 2 == 0 else 'B'}" for i in range(10)]
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_id, c_grp = (c.col_id for c in snap0.columns)

        # Delete every 2nd row starting at offset 0 -> deletes 0, 2, 4, 6, 8 -> keeps 1, 3, 5, 7, 9
        snap1 = engine.delete_every_nth_row(n=2, offset=0, on_visible_only=False)
        assert snap1.total_rows == 5
        assert engine.fetch_page(0, 5, [c_id])[c_id] == [1, 3, 5, 7, 9]

        # Undo back to 10 rows
        engine.undo()
        assert engine.current_snapshot.total_rows == 10

        # Filter to grp == "A" (visible: 0, 2, 4, 6, 8), delete every 2nd visible row from offset 1
        # -> deletes visible indices 1 (id=2) and 3 (id=6)
        engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_grp, op="equals", value="A")],
            [],
        )
        snap2 = engine.delete_every_nth_row(n=2, offset=1, on_visible_only=True)
        assert snap2.visible_rows == 3
        assert snap2.total_rows == 8
        assert engine.fetch_page(0, 3, [c_id])[c_id] == [0, 4, 8]

        with pytest.raises(ValueError):
            engine.delete_every_nth_row(n=1)


def test_deduplicate_first_last_and_undo(tmp_csv_dir: Path, tmp_path: Path) -> None:
    csv_path = tmp_csv_dir / "dedup.csv"
    csv_path.write_text(
        "k;v\nA;1\nB;2\nA;3\nC;4\nB;5\n",
        encoding="utf-8",
    )
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_k, c_v = (c.col_id for c in snap0.columns)

        # Keep first -> A;1, B;2, C;4 (2 duplicates removed)
        snap_first, removed = engine.deduplicate([c_k], keep="first")
        assert removed == 2
        assert snap_first.total_rows == 3
        page = engine.fetch_page(0, 3, [c_k, c_v])
        assert page[c_k] == ["A", "B", "C"]
        assert page[c_v] == [1, 2, 4]

        # Undo restores all 5 rows
        engine.undo()
        assert engine.current_snapshot.total_rows == 5

        # Keep last -> A;3, C;4, B;5 (maintaining order)
        snap_last, removed2 = engine.deduplicate([c_k], keep="last")
        assert removed2 == 2
        assert snap_last.total_rows == 3
        page2 = engine.fetch_page(0, 3, [c_k, c_v])
        assert page2[c_k] == ["A", "C", "B"]
        assert page2[c_v] == [3, 4, 5]


def test_transform_text_modes_with_inserted_row_and_undo(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = tmp_csv_dir / "text_ops.csv"
    csv_path.write_text("name;code\n  alice smith  ;ab-1\nBOB JONES;cd-2\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        c_name, c_code = (c.col_id for c in snap0.columns)

        # Insert synthetic row with whitespace
        engine.insert_rows(2, 1)
        engine.set_cells([(2, c_name, "  charlie brown ")])

        engine.transform_text([c_name], mode="trim")
        assert engine.fetch_page(0, 3, [c_name])[c_name] == [
            "alice smith",
            "BOB JONES",
            "charlie brown",
        ]

        engine.transform_text([c_name], mode="title")
        assert engine.fetch_page(0, 3, [c_name])[c_name] == [
            "Alice Smith",
            "Bob Jones",
            "Charlie Brown",
        ]

        engine.transform_text([c_code], mode="upper")
        assert engine.fetch_page(0, 2, [c_code])[c_code] == ["AB-1", "CD-2"]

        engine.transform_text([c_code], mode="lower")
        assert engine.fetch_page(0, 2, [c_code])[c_code] == ["ab-1", "cd-2"]

        # Undo lower -> back to upper
        engine.undo()
        assert engine.fetch_page(0, 2, [c_code])[c_code] == ["AB-1", "CD-2"]


def test_split_text_to_columns_auto_and_max_splits_with_undo(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = tmp_csv_dir / "split.csv"
    csv_path.write_text(
        "full;extra\nMax-Mustermann-Berlin;1\nErika-Muster;2\nSingle;3\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        c_full, c_extra = (c.col_id for c in snap0.columns)

        # Auto split (max_splits=0) -> 3 new columns inserted right of `full`
        snap_auto = engine.split_text_to_columns(c_full, delimiter="-", max_splits=0)
        assert [c.name for c in snap_auto.columns] == [
            "full",
            "full_1",
            "full_2",
            "full_3",
            "extra",
        ]
        p = engine.fetch_page(0, 3)
        assert p[snap_auto.columns[1].col_id] == ["Max", "Erika", "Single"]
        assert p[snap_auto.columns[2].col_id] == ["Mustermann", "Muster", None]
        assert p[snap_auto.columns[3].col_id] == ["Berlin", None, None]
        assert p[c_extra] == ["1", "2", "3"]

        # Undo restores 2 original columns
        engine.undo()
        assert [c.name for c in engine.current_snapshot.columns] == ["full", "extra"]

        # Explicit max_splits=1 -> 2 columns, remainder preserved in 2nd column
        snap_lim = engine.split_text_to_columns(c_full, delimiter="-", max_splits=1)
        assert [c.name for c in snap_lim.columns] == ["full", "full_1", "full_2", "extra"]
        p2 = engine.fetch_page(0, 3)
        assert p2[snap_lim.columns[1].col_id] == ["Max", "Erika", "Single"]
        assert p2[snap_lim.columns[2].col_id] == ["Mustermann-Berlin", "Muster", None]


def test_phase5_dialogs_preview_and_params(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    from csv_editor.ui.dialogs.mass_ops import (
        DeduplicateDialog,
        DeleteEveryNthDialog,
        TextTransformDialog,
    )
    from csv_editor.ui.dialogs.text_to_cols import TextToColumnsDialog

    csv_path = tmp_csv_dir / "ui_p5.csv"
    csv_path.write_text("name;tag\nA-B-C;x\nD-E;y\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))

        # DeleteEveryNthDialog preview
        nth_dlg = DeleteEveryNthDialog(total_rows=10, visible_rows=10, has_active_filters=False)
        qtbot.addWidget(nth_dlg)
        nth_dlg.n_spin.setValue(3)
        nth_dlg.start_row_spin.setValue(2)
        assert nth_dlg.get_params() == (3, 1, False)
        assert "2, 5, 8" in nth_dlg.preview_label.text()

        # DeduplicateDialog
        dedup_dlg = DeduplicateDialog(snap.columns)
        qtbot.addWidget(dedup_dlg)
        dedup_dlg.keep_combo.setCurrentIndex(1)
        subset, keep = dedup_dlg.get_params()
        assert len(subset) == 2 and keep == "last"

        # TextTransformDialog
        txt_dlg = TextTransformDialog(snap.columns)
        qtbot.addWidget(txt_dlg)
        txt_dlg.mode_combo.setCurrentIndex(1)
        cols, mode = txt_dlg.get_params()
        assert len(cols) == 2 and mode == "upper"

        # TextToColumnsDialog live 20-row preview
        split_dlg = TextToColumnsDialog(engine, snap.columns, initial_col_idx=0)
        qtbot.addWidget(split_dlg)
        split_dlg.delim_combo.setCurrentIndex(3)  # "-"
        assert split_dlg.preview_table.rowCount() == 2
        assert split_dlg.preview_table.columnCount() == 3
        assert split_dlg.preview_table.item(0, 0).text() == "A"
        assert split_dlg.preview_table.item(0, 2).text() == "C"
        assert split_dlg.get_params() == (snap.columns[0].col_id, "-", 0)


def test_cascading_autofilter_distinct_samples(tmp_csv_dir: Path, tmp_path: Path) -> None:
    """Phase 11: AutoFilter distinct values cascade from other columns' filters (excl. self)."""
    csv_path = tmp_csv_dir / "cascade_filter.csv"
    csv_path.write_text(
        "land;stadt;umsatz\n"
        "DE;Berlin;100\n"
        "DE;München;200\n"
        "AT;Wien;150\n"
        "CH;Zürich;300\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        land_cid = snap.columns[0].col_id
        stadt_cid = snap.columns[1].col_id

        # 1. No filters -> all 4 cities
        vals_all, has_more = engine.distinct_column_sample(stadt_cid)
        assert vals_all == ["Berlin", "München", "Wien", "Zürich"]
        assert has_more is False

        # 2. Filter Land == DE -> Stadt cascades to ONLY German cities
        engine.apply_filters_and_sort(
            [FilterCondition(col_id=land_cid, op="equals", value="DE")], []
        )
        vals_de, _ = engine.distinct_column_sample(stadt_cid)
        assert vals_de == ["Berlin", "München"]

        # Opening Land's own AutoFilter still shows ALL countries (excludes self-filter!)
        vals_land, _ = engine.distinct_column_sample(land_cid)
        assert vals_land == ["AT", "CH", "DE"]

        # 3. Filter Land == DE AND Stadt == München -> Stadt STILL shows all German cities
        #    (excludes self-filter on Stadt, keeps other-column filter on Land!)
        engine.apply_filters_and_sort(
            [
                FilterCondition(col_id=land_cid, op="equals", value="DE"),
                FilterCondition(col_id=stadt_cid, op="equals", value="München"),
            ],
            [],
        )
        vals_de_self, _ = engine.distinct_column_sample(stadt_cid)
        assert vals_de_self == ["Berlin", "München"]

        # 4. Explicit cascade=False returns full base table distinct values
        vals_nocascade, _ = engine.distinct_column_sample(stadt_cid, cascade=False)
        assert vals_nocascade == ["Berlin", "München", "Wien", "Zürich"]

