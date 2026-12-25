"""Phase 46 tests: Qt timer hygiene, PageCache offload, staged AND/OR & StandardFilterDialog."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QSize, Qt, qInstallMessageHandler
from PySide6.QtGui import QIcon, QPalette
from PySide6.QtWidgets import QApplication, QDialog, QToolButton

import csv_editor.ui.table_model as table_model_mod
from csv_editor.engine import operations
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.recipe import Recipe, RecipeRunner, RecipeStep
from csv_editor.engine.types import (
    CsvImportConfig,
    FilterCondition,
    SortSpec,
)
from csv_editor.i18n import t
from csv_editor.ui.dialogs.autofilter import AutoFilterDialog
from csv_editor.ui.dialogs.import_wizard import ImportWizardDialog
from csv_editor.ui.dialogs.jagged_repair_dialog import JaggedRepairDialog
from csv_editor.ui.dialogs.standard_filter_dialog import StandardFilterDialog
from csv_editor.ui.main_window import MainWindow, _create_standard_filter_icon
from csv_editor.ui.table_model import VirtualCsvTableModel
from csv_editor.ui.workers import (
    DebouncedPageFetcher,
    PreparedPagePayload,
    estimate_col_values_bytes,
)


def _write_csv(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _load_engine(tmp_path: Path, text: str, *, memory_mode: str = "auto") -> CsvEngine:
    csv_path = _write_csv(tmp_path / "data.csv", text)
    eng = CsvEngine(temp_root=tmp_path / "tmp", memory_mode=memory_mode)  # type: ignore[arg-type]
    eng.load_csv(
        CsvImportConfig(path=csv_path, delimiter=";", encoding="utf-8", all_as_text=True)
    )
    return eng


def _visible_rows_by_col(eng: CsvEngine, col_name: str) -> list[Any]:
    snap = eng.current_snapshot
    assert snap is not None
    cid = next(c.col_id for c in snap.columns if c.name == col_name)
    if snap.visible_rows == 0:
        return []
    page = eng.fetch_page(0, snap.visible_rows, col_ids=[cid])
    return list(page[cid])


# ---------------------------------------------------------------------------
# 1. Windows Qt 6 Timer Hygiene & Lazy Popup Width
# ---------------------------------------------------------------------------


def test_zero_precise_timer_warnings_wide_dialogs(tmp_path: Path, qtbot: Any) -> None:
    """40-col ImportWizard, 30-col JaggedRepair, and 40-col StandardFilter emit 0 timer warnings."""
    n_cols = 42
    headers = [f"Col_{i}" for i in range(n_cols)]
    row = [f"v{i}" for i in range(n_cols)]
    wide_csv = _write_csv(
        tmp_path / "wide42.csv",
        ";".join(headers) + "\n" + ";".join(row) + "\n" + ";".join(row + ["extra"]) + "\n",
    )

    eng = CsvEngine(temp_root=tmp_path / "tmp")
    cfg = CsvImportConfig(path=wide_csv, delimiter=";", encoding="utf-8", all_as_text=True)
    snap = eng.load_csv(cfg)

    warnings: list[str] = []
    prev_handler = qInstallMessageHandler(
        lambda _mode, _ctx, msg: warnings.append(str(msg))
    )
    try:
        # 1) ImportWizardDialog with 42+ columns (42 header cols + 1 jagged overhang col = 43)
        wiz = ImportWizardDialog(eng, wide_csv)
        qtbot.addWidget(wiz)
        wiz.show()
        QApplication.processEvents()
        assert len(wiz.column_type_combos) >= n_cols
        combo0 = wiz.column_type_combo_for(0)
        combo0.showPopup()
        QApplication.processEvents()
        assert combo0.view().minimumWidth() >= 220
        combo0.hidePopup()
        wiz.close()

        # 2) JaggedRepairDialog with 42 columns (>= 30)
        jagged_dlg = JaggedRepairDialog(cfg)
        qtbot.addWidget(jagged_dlg)
        jagged_dlg.show()
        QApplication.processEvents()
        assert jagged_dlg.rules_table.rowCount() == n_cols
        jagged_dlg.close()

        # 3) StandardFilterDialog with 42 columns and 10 conditions across 3 stages
        std_dlg = StandardFilterDialog(
            columns=snap.columns,
            existing_filters=[
                FilterCondition(
                    col_id=snap.columns[i].col_id, op="contains", value="v", stage=i % 3
                )
                for i in range(10)
            ],
        )
        qtbot.addWidget(std_dlg)
        std_dlg.show()
        QApplication.processEvents()
        assert std_dlg.stage_count() == 3
        std_dlg.close()
        QApplication.processEvents()
    finally:
        qInstallMessageHandler(prev_handler)
        eng.close()

    timer_warns = [
        m for m in warnings if "registerTimer" in m or "precise timer" in m.lower()
    ]
    assert timer_warns == [], f"Unexpected Qt timer warnings: {timer_warns[:5]}"


def test_debounced_page_fetcher_uses_coarse_timer_and_safe_debounce(
    tmp_path: Path, qtbot: Any
) -> None:
    """DebouncedPageFetcher & VirtualCsvTableModel default to >= 21 ms + CoarseTimer."""
    eng = _load_engine(tmp_path, "A;B\n1;2\n3;4\n")
    try:
        fetcher = DebouncedPageFetcher(eng)
        assert fetcher._debounce_ms >= 21
        assert fetcher._timer.timerType() == Qt.TimerType.CoarseTimer

        model = VirtualCsvTableModel(eng)
        assert model._fetcher._debounce_ms >= 21
        assert model._fetcher._timer.timerType() == Qt.TimerType.CoarseTimer

        # Explicit debounce_ms=0 dispatches immediately without starting the debounce timer
        sync_model = VirtualCsvTableModel(eng, debounce_ms=0)
        assert sync_model._fetcher._debounce_ms == 0
        sync_model.apply_snapshot(eng.current_snapshot)
        assert sync_model._fetcher._timer.isActive() is False
        assert sync_model.wait_for_done(5000)
        qtbot.waitUntil(lambda: 0 in sync_model.cached_page_indices, timeout=3000)
        assert sync_model.data(sync_model.index(0, 0), Qt.ItemDataRole.DisplayRole) == "1"

        model.shutdown()
        sync_model.shutdown()
        fetcher.shutdown()
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# 2. Background PageCache Byte-Estimation Offload & Legacy Fallback
# ---------------------------------------------------------------------------


def test_page_fetch_runnable_precomputes_byte_estimates_and_legacy_fallback(
    tmp_path: Path, qtbot: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Background page fetch pre-computes byte estimates; GUI thread skips recomputation."""
    rows = "\n".join(f"r{i};val_{i}" for i in range(40))
    eng = _load_engine(tmp_path, f"K;V\n{rows}\n")
    try:
        # Filter without sort to exercise row_numbers_bytes too
        c_k = eng.current_snapshot.columns[0].col_id  # type: ignore[union-attr]
        eng.apply_filters_and_sort([FilterCondition(col_id=c_k, op="contains", value="r")], [])
        snap = eng.current_snapshot
        assert snap is not None

        # Reference byte total via direct calculation
        ref_data, ref_formulas, ref_row_nums = eng.fetch_page_bundle(0, 16)
        expected_bytes = sum(
            estimate_col_values_bytes(vals) for vals in ref_data.values()
        ) + estimate_col_values_bytes(ref_row_nums)

        model = VirtualCsvTableModel(eng, page_size=16, debounce_ms=0)
        model.apply_snapshot(snap)
        assert model.wait_for_done(5000)
        QApplication.processEvents()
        model._page_cache.clear()
        model._page_col_bytes.clear()
        model._page_row_numbers.clear()
        model._page_row_num_bytes.clear()
        model._cached_bytes = 0

        captured_payloads: list[object] = []
        model._fetcher.page_loaded.connect(
            lambda _g, _p, pl: captured_payloads.append(pl)
        )

        # Ensure GUI _estimate_col_values_bytes is NOT called when PreparedPagePayload arrives
        gui_estimate_calls = 0
        orig_est = table_model_mod._estimate_col_values_bytes

        def _counting_est(vals: Any) -> int:
            nonlocal gui_estimate_calls
            gui_estimate_calls += 1
            return orig_est(vals)

        monkeypatch.setattr(table_model_mod, "_estimate_col_values_bytes", _counting_est)

        model._fetcher.request_page(0, model._generation, 0)
        assert model.wait_for_done(5000)
        qtbot.waitUntil(lambda: 0 in model._page_cache, timeout=3000)

        assert captured_payloads
        assert isinstance(captured_payloads[0], PreparedPagePayload)
        assert captured_payloads[0].col_byte_estimates is not None
        assert captured_payloads[0].row_numbers_bytes is not None
        assert gui_estimate_calls == 0
        assert model.cached_bytes == expected_bytes

        # Legacy 3-tuple / 2-tuple / dict payloads still fall back cleanly to identical byte totals
        model._page_cache.clear()
        model._page_col_bytes.clear()
        model._page_row_numbers.clear()
        model._page_row_num_bytes.clear()
        model._cached_bytes = 0
        model._on_page_loaded(model._generation, 0, (ref_data, ref_formulas, ref_row_nums))
        assert gui_estimate_calls > 0
        assert model.cached_bytes == expected_bytes

        model.shutdown()
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# 3. Staged Filter Engine: AND/OR, Python-re Fallback, Aggregates, Order & OOC
# ---------------------------------------------------------------------------


def test_or_and_within_stage_including_python_regex_fallback(tmp_path: Path) -> None:
    """OR within a stage works with Polars-native ops and Python-re fallback (no early filter)."""
    csv_text = (
        "ID;Code;Land\n"
        "1;12A;DE\n"
        "2;XXA;DE\n"
        "3;ZZZ;FR\n"
        "4;99B;AT\n"
        "5;34A;CH\n"
    )
    eng = _load_engine(tmp_path, csv_text)
    try:
        snap = eng.current_snapshot
        assert snap is not None
        c_code = snap.columns[1].col_id
        c_land = snap.columns[2].col_id

        # Lookbehind `(?<=\d)A` triggers Python `re` fallback!
        # Stage 0: (Code =~ /(?<=\d)A/  OR  Land == "FR")
        # Matches rows 1 (12A), 3 (FR), 5 (34A).
        # Stage 1: (Land != "CH")
        # Final result: rows 1 and 3!
        filters = [
            FilterCondition(col_id=c_code, op="regex", value=r"(?<=\d)A", stage=0, combinator="or"),
            FilterCondition(col_id=c_land, op="equals", value="FR", stage=0, combinator="or"),
            FilterCondition(col_id=c_land, op="not_equals", value="CH", stage=1, combinator="and"),
        ]
        eng.apply_filters_and_sort(filters, [])
        assert _visible_rows_by_col(eng, "ID") == ["1", "3"]
    finally:
        eng.close()


def test_staged_pipeline_order_with_non_unique_or_is_empty_and_overlay_and_base_idx(
    tmp_path: Path,
) -> None:
    """[Land=='DE'] -> [KID non_unique OR is_empty] differs from reverse; overlay/base_idx ok."""
    csv_text = (
        "RowTag;Land;KID\n"
        "r0;DE;K1\n"
        "r1;AT;K1\n"
        "r2;DE;\n"
        "r3;DE;K2\n"
        "r4;DE;K2\n"
        "r5;DE;K3\n"
        "r6;AT;\n"
    )
    eng = _load_engine(tmp_path, csv_text)
    try:
        snap = eng.current_snapshot
        assert snap is not None
        c_tag, c_land, c_kid = (c.col_id for c in snap.columns)

        # Delete row 5 ("r5") so base_row_ids_path is non-None (tests base_row_idx preservation)
        eng.delete_visual_rows([slice(5, 6)])
        # Edit r4's KID via EditOverlay from "K2" to "k2" (tests EditOverlay + case_sensitive=False)
        eng.set_cells([(4, c_kid, "k2")])

        # Order A: Stage 0: Land == "DE"  ->  Stage 1: KID non_unique OR KID is_empty
        # After Stage 0 (DE rows): r0(K1), r2(""), r3(K2), r4(k2)
        # DE subset: K1 unique -> excluded; "" empty -> included; K2/k2 dup (cs=False) -> included
        filters_a = [
            FilterCondition(col_id=c_land, op="equals", value="DE", stage=0, combinator="and"),
            FilterCondition(
                col_id=c_kid, op="non_unique", case_sensitive=False, stage=1, combinator="or"
            ),
            FilterCondition(col_id=c_kid, op="is_empty", stage=1, combinator="or"),
        ]
        eng.apply_filters_and_sort(filters_a, [])
        assert _visible_rows_by_col(eng, "RowTag") == ["r2", "r3", "r4"]
        # Unfiltered 1-based row numbers in 6-row table (after deleting r5): r2=3, r3=4, r4=5
        _, _, row_nums = eng.fetch_page_bundle(0, 10)
        assert row_nums == [3, 4, 5]

        # Same Order A with case_sensitive=True: K2 != k2 -> only r2("") survives!
        filters_a_cs = [
            FilterCondition(col_id=c_land, op="equals", value="DE", stage=0, combinator="and"),
            FilterCondition(
                col_id=c_kid, op="non_unique", case_sensitive=True, stage=1, combinator="or"
            ),
            FilterCondition(col_id=c_kid, op="is_empty", stage=1, combinator="or"),
        ]
        eng.apply_filters_and_sort(filters_a_cs, [])
        assert _visible_rows_by_col(eng, "RowTag") == ["r2"]

        # Order B (reversed): Stage 0: KID non_unique OR KID is_empty -> Stage 1: Land == "DE"
        # Over ALL rows: K1 appears in r0(DE) and r1(AT) -> non_unique!
        # So r0(K1), r2(""), r3(K2), r4(k2) all survive Stage 0 and Stage 1!
        filters_b = [
            FilterCondition(
                col_id=c_kid, op="non_unique", case_sensitive=False, stage=0, combinator="or"
            ),
            FilterCondition(col_id=c_kid, op="is_empty", stage=0, combinator="or"),
            FilterCondition(col_id=c_land, op="equals", value="DE", stage=1, combinator="and"),
        ]
        eng.apply_filters_and_sort(
            filters_b, [SortSpec(col_id=c_tag, descending=True)]
        )
        assert _visible_rows_by_col(eng, "RowTag") == ["r4", "r3", "r2", "r0"]
    finally:
        eng.close()


def test_staged_mixed_aggregate_eco_ooc_matches_ram(tmp_path: Path) -> None:
    """Mixed aggregate OR stage produces identical rows in Eco / forced Out-of-Core mode."""
    lines = ["ID;Land;Key"]
    for i in range(600):
        land = "DE" if i % 2 == 0 else "AT"
        if i % 15 == 0:
            key = ""
        elif i % 7 == 0:
            key = f"DUP_{i % 10}"
        else:
            key = f"UNIQ_{i}"
        lines.append(f"{i};{land};{key}")
    csv_text = "\n".join(lines) + "\n"

    ram_eng = _load_engine(tmp_path / "ram", csv_text, memory_mode="auto")
    eco_eng = _load_engine(tmp_path / "eco", csv_text, memory_mode="eco")
    try:
        r_snap = ram_eng.current_snapshot
        e_snap = eco_eng.current_snapshot
        assert r_snap is not None and e_snap is not None
        r_land, r_key = r_snap.columns[1].col_id, r_snap.columns[2].col_id
        e_land, e_key = e_snap.columns[1].col_id, e_snap.columns[2].col_id

        r_filters = [
            FilterCondition(col_id=r_land, op="equals", value="DE", stage=0, combinator="and"),
            FilterCondition(col_id=r_key, op="non_unique", stage=1, combinator="or"),
            FilterCondition(col_id=r_key, op="is_empty", stage=1, combinator="or"),
        ]
        e_filters = [
            FilterCondition(col_id=e_land, op="equals", value="DE", stage=0, combinator="and"),
            FilterCondition(col_id=e_key, op="non_unique", stage=1, combinator="or"),
            FilterCondition(col_id=e_key, op="is_empty", stage=1, combinator="or"),
        ]

        ram_eng.apply_filters_and_sort(r_filters, [])
        expected_ids = _visible_rows_by_col(ram_eng, "ID")
        assert len(expected_ids) > 0

        # Force tiny OOC spill threshold in Eco mode
        ooc_snap = operations.apply_filters_and_sort_op(
            e_snap,
            e_filters,
            [],
            eco_eng._get_overlay_for(e_snap),
            eco_eng._temp_store,
            ooc_threshold_bytes=512,
        )
        eco_eng._push_snapshot(ooc_snap)
        assert _visible_rows_by_col(eco_eng, "ID") == expected_ids
        leftovers = [
            p.name
            for p in eco_eng._temp_store.session_dir.iterdir()
            if p.name.startswith(("uniq_keys_", "uniq_dups_", "filter_stage_", "agg_mask_pos_"))
        ]
        assert leftovers == []
    finally:
        ram_eng.close()
        eco_eng.close()


# ---------------------------------------------------------------------------
# 4. Recipe Serialization, Roundtrip & Backward-Compatible Validation
# ---------------------------------------------------------------------------


def test_recipe_staged_filter_roundtrip_and_backward_compat(tmp_path: Path) -> None:
    """Recipes save/load/validate `stage` & `combinator`; legacy recipes without them stay valid."""
    in_csv = _write_csv(
        tmp_path / "in.csv",
        "ID;Land;KID\n1;DE;K1\n2;AT;K1\n3;DE;\n4;DE;K2\n5;DE;K2\n",
    )
    out_csv = tmp_path / "out.csv"

    eng = CsvEngine(temp_root=tmp_path / "tmp")
    try:
        snap = eng.load_csv(
            CsvImportConfig(path=in_csv, delimiter=";", encoding="utf-8", all_as_text=True)
        )
        c_land, c_kid = snap.columns[1].col_id, snap.columns[2].col_id
        eng.apply_filters_and_sort(
            [
                FilterCondition(col_id=c_land, op="equals", value="DE", stage=0, combinator="and"),
                FilterCondition(col_id=c_kid, op="non_unique", stage=1, combinator="or"),
                FilterCondition(col_id=c_kid, op="is_empty", stage=1, combinator="or"),
            ],
            [],
        )
        recipe = eng.get_active_recipe(name="staged_test")
        raw_json = recipe.to_json()
        reloaded = Recipe.from_json(raw_json)
        reloaded.validate()

        reloaded_with_vis = Recipe(
            version=reloaded.version,
            name=reloaded.name,
            import_config=dict(reloaded.import_config),
            steps=reloaded.steps,
            export_config={**reloaded.export_config, "only_visible": True},
        )
        RecipeRunner.run(reloaded_with_vis, in_csv, out_csv, temp_root=tmp_path / "run_tmp")
        lines = out_csv.read_text(encoding="utf-8").splitlines()
        assert lines == ["ID;Land;KID", "3;DE;", "4;DE;K2", "5;DE;K2"]
    finally:
        eng.close()

    # Legacy recipe JSON without `stage` or `combinator` fields must validate & execute cleanly
    legacy_recipe = Recipe(
        name="legacy",
        import_config={"delimiter": ";", "encoding": "utf-8", "all_as_text": True},
        steps=(
            RecipeStep(
                kind="filter",
                params={"filters": [{"col": "Land", "op": "equals", "value": "AT"}]},
                label="legacy filter",
            ),
        ),
        export_config={"delimiter": ";", "only_visible": True},
    )
    legacy_recipe.validate()
    legacy_out = tmp_path / "legacy_out.csv"
    RecipeRunner.run(legacy_recipe, in_csv, legacy_out, temp_root=tmp_path / "legacy_tmp")
    assert legacy_out.read_text(encoding="utf-8").splitlines() == ["ID;Land;KID", "2;AT;K1"]

    # Invalid `stage` / `combinator` rejected upfront by Recipe.validate()
    bad_stage = Recipe(
        steps=(
            RecipeStep(
                kind="filter",
                params={"filters": [{"col": "Land", "op": "equals", "value": "DE", "stage": -1}]},
                label="bad",
            ),
        )
    )
    with pytest.raises(ValueError):
        bad_stage.validate()

    bad_stage_type = Recipe(
        steps=(
            RecipeStep(
                kind="filter",
                params={"filters": [{"col": "Land", "op": "equals", "value": "DE", "stage": "0"}]},
                label="bad",
            ),
        )
    )
    with pytest.raises(ValueError):
        bad_stage_type.validate()

    bad_comb = Recipe(
        steps=(
            RecipeStep(
                kind="filter",
                params={
                    "filters": [{"col": "Land", "op": "equals", "value": "DE", "combinator": "xor"}]
                },
                label="bad",
            ),
        )
    )
    with pytest.raises(ValueError):
        bad_comb.validate()


# ---------------------------------------------------------------------------
# 5. StandardFilterDialog UI, MainWindow Menu/Toolbar Icon & Cleanup
# ---------------------------------------------------------------------------


def test_standard_filter_dialog_ui_reorder_preview_and_validation(
    tmp_path: Path, qtbot: Any
) -> None:
    """StandardFilterDialog supports stages, OR/AND, ↑/↓ reordering, live preview & regex checks."""
    eng = _load_engine(tmp_path, "Land;KID;Betrag\nDE;K1;10\nAT;K1;20\n")
    try:
        snap = eng.current_snapshot
        assert snap is not None
        c_land, c_kid, _c_amt = (c.col_id for c in snap.columns)

        dlg = StandardFilterDialog(columns=snap.columns)
        qtbot.addWidget(dlg)

        # Stage 1: Land == "DE" (default case_sensitive is False)
        st0 = dlg.stage_at(0)
        row0 = st0.condition_rows[0]
        assert row0.case_check.isChecked() is False
        row0.col_combo.setCurrentIndex(row0.col_combo.findData(c_land))
        row0.op_combo.setCurrentIndex(row0.op_combo.findData("equals"))
        row0.val1_edit.setText("DE")

        # Stage 2: KID non_unique OR KID is_empty
        st1 = dlg.add_stage(combinator="or")
        row1a = st1.condition_rows[0]
        row1a.col_combo.setCurrentIndex(row1a.col_combo.findData(c_kid))
        row1a.op_combo.setCurrentIndex(row1a.op_combo.findData("non_unique"))
        row1b = st1.add_condition_row()
        row1b.col_combo.setCurrentIndex(row1b.col_combo.findData(c_kid))
        row1b.op_combo.setCurrentIndex(row1b.op_combo.findData("is_empty"))

        preview_before = dlg.preview_text
        assert "1." in preview_before and "2." in preview_before
        assert "➜" in preview_before
        assert t("dialogs.standard_filter.combinator_or") in preview_before

        # Move Stage 2 up to position 0 via ↑
        dlg.move_stage(1, -1)
        conds = dlg.build_conditions()
        assert len(conds) == 3
        assert conds[0] == FilterCondition(
            col_id=c_kid, op="non_unique", case_sensitive=False, stage=0, combinator="or"
        )
        assert conds[1] == FilterCondition(
            col_id=c_kid, op="is_empty", case_sensitive=False, stage=0, combinator="or"
        )
        assert conds[2] == FilterCondition(
            col_id=c_land, op="equals", value="DE", case_sensitive=False, stage=1, combinator="and"
        )

        # Regex live validation disables Apply on invalid syntax and re-enables when valid
        row_re = dlg.stage_at(1).add_condition_row()
        row_re.op_combo.setCurrentIndex(row_re.op_combo.findData("regex"))
        row_re.val1_edit.setText("[unclosed")
        assert dlg.has_regex_error is True
        assert dlg.apply_btn.isEnabled() is False
        row_re.val1_edit.setText(r"(?<=\d)A")
        assert dlg.has_regex_error is False
        assert row_re.regex_warning is not None
        assert dlg.apply_btn.isEnabled() is True

        # Reset all clears build_conditions()
        dlg._on_reset_all()
        assert dlg.build_conditions() == []
    finally:
        eng.close()


def test_mainwindow_standard_filter_menu_toolbar_icon_and_dialog_cleanup(
    tmp_path: Path, qtbot: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MainWindow exposes Data menu + toolbar icon, updates headers, and deletes modal dialogs."""
    csv_path = _write_csv(
        tmp_path / "mw.csv",
        "ID;Land;KID\n1;DE;K1\n2;AT;K1\n3;DE;\n4;DE;K2\n5;DE;K2\n",
    )
    win = MainWindow(config_path=tmp_path / "cfg.json")
    qtbot.addWidget(win)
    try:
        # 1) Standard Filter action in Data menu directly above Reset All Filters
        data_menu = next(
            act.menu()
            for act in win.menuBar().actions()
            if act.menu() is not None and act.text() == t("menu.data")
        )
        data_actions = data_menu.actions()
        assert win.action_standard_filter in data_actions
        assert (
            data_actions.index(win.action_standard_filter)
            < data_actions.index(win.action_reset_filters)
        )

        # 2) Toolbar symbol button with non-empty theme-aware QIcon (Normal + Disabled)
        tb_btn = win.main_toolbar.widgetForAction(win.action_standard_filter)
        assert isinstance(tb_btn, QToolButton)
        icon = win.action_standard_filter.icon()
        assert not icon.isNull()
        assert not icon.pixmap(QSize(16, 16), QIcon.Mode.Normal).isNull()
        assert not icon.pixmap(QSize(16, 16), QIcon.Mode.Disabled).isNull()

        dark_pal = QPalette()
        dark_pal.setColor(QPalette.ColorRole.Window, Qt.GlobalColor.black)
        assert not _create_standard_filter_icon(dark_pal).isNull()

        # Disabled before file load, enabled after file load
        assert win.action_standard_filter.isEnabled() is False

        snap = win._engine.load_csv(
            CsvImportConfig(path=csv_path, delimiter=";", encoding="utf-8", all_as_text=True)
        )
        win._model.apply_snapshot(snap)
        win._update_ui_state()
        assert win.action_standard_filter.isEnabled() is True

        c_land, c_kid = snap.columns[1].col_id, snap.columns[2].col_id

        # 3) Applying StandardFilterDialog via MainWindow updates view & column header indicators,
        #    and schedules deleteLater() on the modal dialog
        created_dlgs: list[StandardFilterDialog] = []
        orig_exec = StandardFilterDialog.exec

        def _fake_std_exec(self_dlg: StandardFilterDialog) -> int:
            created_dlgs.append(self_dlg)
            r0 = self_dlg.stage_at(0).condition_rows[0]
            r0.col_combo.setCurrentIndex(r0.col_combo.findData(c_land))
            r0.op_combo.setCurrentIndex(r0.op_combo.findData("equals"))
            r0.val1_edit.setText("DE")
            st1 = self_dlg.add_stage(combinator="or")
            r1 = st1.condition_rows[0]
            r1.col_combo.setCurrentIndex(r1.col_combo.findData(c_kid))
            r1.op_combo.setCurrentIndex(r1.op_combo.findData("non_unique"))
            r2 = st1.add_condition_row()
            r2.col_combo.setCurrentIndex(r2.col_combo.findData(c_kid))
            r2.op_combo.setCurrentIndex(r2.op_combo.findData("is_empty"))
            return int(QDialog.DialogCode.Accepted)

        monkeypatch.setattr(StandardFilterDialog, "exec", _fake_std_exec)
        win.open_standard_filter_dialog()
        qtbot.waitUntil(lambda: not win._active_tasks, timeout=5000)
        QApplication.processEvents()

        # Dialog was destroyed via deleteLater() (no leaked child QDialog under MainWindow)
        assert len(created_dlgs) == 1
        assert win.findChildren(StandardFilterDialog) == []

        # Resulting filtered view & column header filter indicators
        assert win._model.snapshot is not None
        assert win._model.snapshot.visible_rows == 3
        assert win._model.is_column_filtered(1) is True
        assert win._model.is_column_filtered(2) is True
        assert win._model.is_column_filtered(0) is False

        # 4) AutoFilter on a new column assigns next free stage (> existing max stage)
        monkeypatch.setattr(StandardFilterDialog, "exec", orig_exec)

        def _fake_af_exec(self_dlg: AutoFilterDialog) -> int:
            self_dlg._op_combo.setCurrentIndex(self_dlg._op_combo.findData("not_empty"))
            return int(QDialog.DialogCode.Accepted)

        monkeypatch.setattr(AutoFilterDialog, "exec", _fake_af_exec)
        win.open_autofilter_dialog(0)
        qtbot.waitUntil(lambda: not win._active_tasks, timeout=5000)
        QApplication.processEvents()
        assert win.findChildren(AutoFilterDialog) == []

        active = win._model.snapshot.active_filters
        col0_filters = [f for f in active if f.col_id == snap.columns[0].col_id]
        assert len(col0_filters) == 1
        assert col0_filters[0].stage == 2  # stages 0 and 1 already occupied
    finally:
        win.close()
        win._engine.close()
