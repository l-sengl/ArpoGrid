"""Phase 45 tests: `non_unique` & `is_unique` column filters in set order (RAM-First & OOC)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PySide6.QtWidgets import QApplication

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.operations import apply_filters_and_sort_op
from csv_editor.engine.recipe import Recipe, RecipeRunner
from csv_editor.engine.types import (
    CsvExportConfig,
    CsvImportConfig,
    FilterCondition,
    SortSpec,
)
from csv_editor.ui.dialogs.autofilter import AutoFilterDialog
from csv_editor.ui.main_window import MainWindow
from csv_editor.ui.table_model import VirtualCsvTableModel


def _visible_rows(engine: CsvEngine) -> list[dict[str, Any]]:
    snap = engine.current_snapshot
    if snap.visible_rows == 0:
        return []
    col_ids = [c.col_id for c in snap.columns]
    col_names = [c.name for c in snap.columns]
    page = engine.fetch_page(0, snap.visible_rows, col_ids)
    return [
        {name: page[cid][r] for name, cid in zip(col_names, col_ids, strict=True)}
        for r in range(snap.visible_rows)
    ]


def test_non_unique_and_is_unique_strings_and_empty_cells(tmp_path: Path) -> None:
    """`non_unique` keeps count > 1, `is_unique` keeps count == 1; empty cells excluded."""
    csv_path = tmp_path / "basic.csv"
    csv_path.write_text(
        "id;code\n"
        "1;A\n"
        "2;B\n"
        "3;A\n"
        "4;\n"
        "5;\n"
        "6;C\n"
        "7;B\n"
        "8;B\n"
        "9;001\n"
        "10;1\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        code_cid = snap.columns[1].col_id

        # non_unique: A (rows 1,3) and B (rows 2,7,8); empty rows 4,5 excluded; "001" != "1"
        engine.apply_filters_and_sort([FilterCondition(col_id=code_cid, op="non_unique")], [])
        rows = _visible_rows(engine)
        assert [r["id"] for r in rows] == ["1", "2", "3", "7", "8"]

        # is_unique: C (row 6), 001 (row 9), 1 (row 10); empty rows 4,5 excluded
        engine.apply_filters_and_sort([FilterCondition(col_id=code_cid, op="is_unique")], [])
        rows = _visible_rows(engine)
        assert [r["id"] for r in rows] == ["6", "9", "10"]


def test_non_unique_and_is_unique_numeric_and_nulls(tmp_path: Path) -> None:
    """Works on typed Int64 and Float64 columns with nulls excluded."""
    csv_path = tmp_path / "nums.csv"
    csv_path.write_text(
        "id;qty;price\n"
        "1;10;1.5\n"
        "2;20;2.5\n"
        "3;10;\n"
        "4;;1.5\n"
        "5;;\n"
        "6;30;3.5\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        qty_cid = snap.columns[1].col_id
        price_cid = snap.columns[2].col_id

        engine.apply_filters_and_sort([FilterCondition(col_id=qty_cid, op="non_unique")], [])
        assert [r["id"] for r in _visible_rows(engine)] == [1, 3]

        engine.apply_filters_and_sort([FilterCondition(col_id=qty_cid, op="is_unique")], [])
        assert [r["id"] for r in _visible_rows(engine)] == [2, 6]

        engine.apply_filters_and_sort([FilterCondition(col_id=price_cid, op="non_unique")], [])
        assert [r["id"] for r in _visible_rows(engine)] == [1, 4]

        engine.apply_filters_and_sort([FilterCondition(col_id=price_cid, op="is_unique")], [])
        assert [r["id"] for r in _visible_rows(engine)] == [2, 6]


def test_all_empty_and_all_unique_edge_cases(tmp_path: Path) -> None:
    """All-empty and all-unique columns produce exact empty/full results."""
    csv_path = tmp_path / "edges.csv"
    csv_path.write_text(
        "id;empty_col;uniq_col\n"
        "1;;x1\n"
        "2;;x2\n"
        "3;;x3\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        empty_cid = snap.columns[1].col_id
        uniq_cid = snap.columns[2].col_id

        engine.apply_filters_and_sort([FilterCondition(col_id=empty_cid, op="non_unique")], [])
        assert _visible_rows(engine) == []

        engine.apply_filters_and_sort([FilterCondition(col_id=empty_cid, op="is_unique")], [])
        assert _visible_rows(engine) == []

        engine.apply_filters_and_sort([FilterCondition(col_id=uniq_cid, op="non_unique")], [])
        assert _visible_rows(engine) == []

        engine.apply_filters_and_sort([FilterCondition(col_id=uniq_cid, op="is_unique")], [])
        assert [r["id"] for r in _visible_rows(engine)] == ["1", "2", "3"]


def test_case_sensitivity_toggle(tmp_path: Path) -> None:
    """`case_sensitive=False` merges 'abc'/'ABC'; `case_sensitive=True` distinguishes them."""
    csv_path = tmp_path / "case.csv"
    csv_path.write_text(
        "id;tag\n"
        "1;abc\n"
        "2;ABC\n"
        "3;xyz\n"
        "4;xyz\n"
        "5;Solo\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        tag_cid = snap.columns[1].col_id

        # Default case_sensitive=False: abc/ABC are duplicates, xyz/xyz are duplicates
        engine.apply_filters_and_sort(
            [FilterCondition(col_id=tag_cid, op="non_unique", case_sensitive=False)], []
        )
        assert [r["id"] for r in _visible_rows(engine)] == ["1", "2", "3", "4"]

        engine.apply_filters_and_sort(
            [FilterCondition(col_id=tag_cid, op="is_unique", case_sensitive=False)], []
        )
        assert [r["id"] for r in _visible_rows(engine)] == ["5"]

        # case_sensitive=True: abc and ABC are distinct -> both unique; only xyz is duplicate
        engine.apply_filters_and_sort(
            [FilterCondition(col_id=tag_cid, op="non_unique", case_sensitive=True)], []
        )
        assert [r["id"] for r in _visible_rows(engine)] == ["3", "4"]

        engine.apply_filters_and_sort(
            [FilterCondition(col_id=tag_cid, op="is_unique", case_sensitive=True)], []
        )
        assert [r["id"] for r in _visible_rows(engine)] == ["1", "2", "5"]


def test_filter_set_order_determines_result(tmp_path: Path) -> None:
    """`[Land == 'DE', Kunden_ID non_unique]` differs deterministically from reverse order."""
    csv_path = tmp_path / "order.csv"
    csv_path.write_text(
        "row;Kunden_ID;Land\n"
        "1;K1;DE\n"
        "2;K1;AT\n"
        "3;K2;DE\n"
        "4;K2;DE\n"
        "5;K3;DE\n"
        "6;K4;AT\n"
        "7;K4;AT\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        kid_cid = snap.columns[1].col_id
        land_cid = snap.columns[2].col_id

        # Order 1: First restrict to DE, then find non_unique Kunden_ID within DE -> only K2
        engine.apply_filters_and_sort(
            [
                FilterCondition(col_id=land_cid, op="equals", value="DE"),
                FilterCondition(col_id=kid_cid, op="non_unique"),
            ],
            [],
        )
        assert [r["row"] for r in _visible_rows(engine)] == ["3", "4"]

        # Order 2: Global non_unique Kunden_ID (K1, K2, K4), then restrict to DE -> K1, K2
        engine.apply_filters_and_sort(
            [
                FilterCondition(col_id=kid_cid, op="non_unique"),
                FilterCondition(col_id=land_cid, op="equals", value="DE"),
            ],
            [],
        )
        assert [r["row"] for r in _visible_rows(engine)] == ["1", "3", "4"]

        # Same order-sensitivity for `is_unique`
        # Order 1: DE rows are K1, K2, K2, K3 -> unique within DE are K1 (row 1) and K3 (row 5)
        engine.apply_filters_and_sort(
            [
                FilterCondition(col_id=land_cid, op="equals", value="DE"),
                FilterCondition(col_id=kid_cid, op="is_unique"),
            ],
            [],
        )
        assert [r["row"] for r in _visible_rows(engine)] == ["1", "5"]

        # Order 2: Global unique Kunden_ID is only K3 (row 5) -> then DE -> only K3 (row 5)
        engine.apply_filters_and_sort(
            [
                FilterCondition(col_id=kid_cid, op="is_unique"),
                FilterCondition(col_id=land_cid, op="equals", value="DE"),
            ],
            [],
        )
        assert [r["row"] for r in _visible_rows(engine)] == ["5"]


def test_edit_overlay_overrides_and_mixed_type_widening(tmp_path: Path) -> None:
    """`EditOverlay` edits (new duplicates, cleared cells, mixed types) are respected."""
    csv_path = tmp_path / "overlay.csv"
    csv_path.write_text(
        "id;num;label\n"
        "1;10;alpha\n"
        "2;20;beta\n"
        "3;30;gamma\n"
        "4;40;delta\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        num_cid = snap.columns[1].col_id
        label_cid = snap.columns[2].col_id

        # Edit label row 1 -> "ALPHA" (case-insensitive dup with row 0) and row 2 -> "" (empty)
        engine.set_cells([(1, label_cid, "ALPHA"), (2, label_cid, "")])

        engine.apply_filters_and_sort(
            [FilterCondition(col_id=label_cid, op="non_unique", case_sensitive=False)], []
        )
        assert [r["id"] for r in _visible_rows(engine)] == [1, 2]

        engine.apply_filters_and_sort(
            [FilterCondition(col_id=label_cid, op="is_unique", case_sensitive=False)], []
        )
        assert [r["id"] for r in _visible_rows(engine)] == [4]

        # Reset filter and edit Int64 column with string "10" (triggers string widening)
        engine.apply_filters_and_sort([], [])
        engine.set_cells([(3, num_cid, "10")])
        engine.apply_filters_and_sort([FilterCondition(col_id=num_cid, op="non_unique")], [])
        assert [r["id"] for r in _visible_rows(engine)] == [1, 4]


def test_base_row_ids_and_phase42_original_row_numbers(tmp_path: Path) -> None:
    """Preserves Phase-42 original unfiltered row numbers after row deletes/inserts."""
    csv_path = tmp_path / "phase42.csv"
    csv_path.write_text(
        "name;grp;land\n"
        "r0_drop;X;DE\n"
        "r1;K1;DE\n"
        "r2;K1;AT\n"
        "r3;K2;DE\n"
        "r4;K2;DE\n"
        "r5;K3;DE\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        name_cid = snap0.columns[0].col_id
        grp_cid = snap0.columns[1].col_id
        land_cid = snap0.columns[2].col_id

        # Delete row 0 and insert a row at index 1 so `base_row_ids_path` is active
        engine.delete_visual_rows([slice(0, 1)])
        engine.insert_rows(1, count=1)
        engine.set_cells([(1, name_cid, "ins"), (1, grp_cid, "K2"), (1, land_cid, "AT")])
        # Unfiltered table now has 6 rows:
        # idx 0 (row 1): r1 / K1 / DE
        # idx 1 (row 2): ins / K2 / AT
        # idx 2 (row 3): r2 / K1 / AT
        # idx 3 (row 4): r3 / K2 / DE
        # idx 4 (row 5): r4 / K2 / DE
        # idx 5 (row 6): r5 / K3 / DE
        assert engine.current_snapshot.base_row_ids_path is not None

        # [Land == DE, grp non_unique] -> idx 3 (r3) and idx 4 (r4)
        engine.apply_filters_and_sort(
            [
                FilterCondition(col_id=land_cid, op="equals", value="DE"),
                FilterCondition(col_id=grp_cid, op="non_unique"),
            ],
            [],
        )
        assert [r["name"] for r in _visible_rows(engine)] == ["r3", "r4"]
        assert engine.fetch_page_bundle(0, 2)[2] == [4, 5]

        # [grp non_unique, Land == DE] -> idx 0 (r1), idx 3 (r3), idx 4 (r4)
        engine.apply_filters_and_sort(
            [
                FilterCondition(col_id=grp_cid, op="non_unique"),
                FilterCondition(col_id=land_cid, op="equals", value="DE"),
            ],
            [],
        )
        assert [r["name"] for r in _visible_rows(engine)] == ["r1", "r3", "r4"]
        assert engine.fetch_page_bundle(0, 3)[2] == [1, 4, 5]


def test_combined_with_sorting_and_cascading_distinct_sample(tmp_path: Path) -> None:
    """Works with sorting and cascading `distinct_column_sample` without errors."""
    csv_path = tmp_path / "sort_cascade.csv"
    csv_path.write_text(
        "score;key;land\n"
        "30;K1;DE\n"
        "10;K1;AT\n"
        "50;K2;DE\n"
        "20;K2;DE\n"
        "40;K3;CH\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        score_cid = snap.columns[0].col_id
        key_cid = snap.columns[1].col_id
        land_cid = snap.columns[2].col_id

        # Filter + descending sort on score
        engine.apply_filters_and_sort(
            [
                FilterCondition(col_id=key_cid, op="non_unique"),
                FilterCondition(col_id=land_cid, op="equals", value="DE"),
            ],
            [SortSpec(col_id=score_cid, descending=True)],
        )
        rows = _visible_rows(engine)
        assert [r["score"] for r in rows] == [50, 30, 20]

        # Open AutoFilter on `land` (has_self_filter=True, other_filters=[key non_unique])
        # Must cascade over `key non_unique` (DE and AT, excluding CH!)
        vals, has_more = engine.distinct_column_sample(land_cid, limit=100, cascade=True)
        assert not has_more
        assert set(vals) == {"DE", "AT"}


@pytest.mark.parametrize("ooc_threshold", [0, 4_096, None])
def test_eco_and_forced_out_of_core_paths_match_ram_fast_path(
    tmp_path: Path, ooc_threshold: int | None
) -> None:
    """Eco mode & forced OOC spill (in-RAM dups + spilled semi/anti join) match exact results."""
    csv_path = tmp_path / "ooc_data.csv"
    lines = ["id;key;grp\n"]
    # 2,000 rows with mix of duplicated keys, unique keys, and empty cells
    for i in range(2_000):
        grp = "DE" if i % 2 == 0 else "AT"
        if i % 10 == 0:
            key = ""
        elif i % 3 == 0:
            key = f"DUP_{i % 50}" if i % 2 == 0 else f"dup_{i % 50}"
        else:
            key = f"UNIQ_{i}"
        lines.append(f"{i};{key};{grp}\n")
    csv_path.write_text("".join(lines), encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp_ram", memory_mode="auto") as ram_engine:
        ram_snap = ram_engine.load_csv(
            CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
        )
        key_cid = ram_snap.columns[1].col_id
        grp_cid = ram_snap.columns[2].col_id

        cases = [
            [FilterCondition(col_id=key_cid, op="non_unique", case_sensitive=False)],
            [FilterCondition(col_id=key_cid, op="non_unique", case_sensitive=True)],
            [FilterCondition(col_id=key_cid, op="is_unique", case_sensitive=False)],
            [
                FilterCondition(col_id=grp_cid, op="equals", value="DE"),
                FilterCondition(col_id=key_cid, op="non_unique", case_sensitive=False),
            ],
            [
                FilterCondition(col_id=key_cid, op="non_unique", case_sensitive=False),
                FilterCondition(col_id=grp_cid, op="equals", value="DE"),
            ],
        ]
        expected: list[list[str]] = []
        for flts in cases:
            ram_engine.apply_filters_and_sort(flts, [])
            expected.append([r["id"] for r in _visible_rows(ram_engine)])

    with CsvEngine(temp_root=tmp_path / "temp_eco", memory_mode="eco") as eco_engine:
        eco_snap = eco_engine.load_csv(
            CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
        )
        ekey = eco_snap.columns[1].col_id
        egrp = eco_snap.columns[2].col_id
        eco_cases = [
            [FilterCondition(col_id=ekey, op="non_unique", case_sensitive=False)],
            [FilterCondition(col_id=ekey, op="non_unique", case_sensitive=True)],
            [FilterCondition(col_id=ekey, op="is_unique", case_sensitive=False)],
            [
                FilterCondition(col_id=egrp, op="equals", value="DE"),
                FilterCondition(col_id=ekey, op="non_unique", case_sensitive=False),
            ],
            [
                FilterCondition(col_id=ekey, op="non_unique", case_sensitive=False),
                FilterCondition(col_id=egrp, op="equals", value="DE"),
            ],
        ]

        for flts, exp_ids in zip(eco_cases, expected, strict=True):
            res_snap = apply_filters_and_sort_op(
                eco_snap,
                flts,
                [],
                eco_engine._get_overlay_for(eco_snap),
                eco_engine._temp_store,
                ooc_threshold_bytes=ooc_threshold,
            )
            eco_engine._push_snapshot(res_snap)
            assert [r["id"] for r in _visible_rows(eco_engine)] == exp_ids

        # Verify no leaked uniq_keys / uniq_dups / filter_stage scratch files on disk
        leftovers = [
            p.name
            for p in eco_engine._temp_store.session_dir.iterdir()
            if p.name.startswith(("uniq_keys_", "uniq_dups_", "filter_stage_"))
        ]
        assert leftovers == []


def test_ooc_all_unique_zero_duplicates_spill_path(tmp_path: Path) -> None:
    """Forced OOC spill (`ooc_threshold_bytes=0`) when there are 0 duplicates."""
    csv_path = tmp_path / "all_uniq.csv"
    csv_path.write_text(
        "id;k\n1;a\n2;b\n3;\n4;c\n",
        encoding="utf-8",
    )
    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="eco") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        k_cid = snap.columns[1].col_id

        s_nu = apply_filters_and_sort_op(
            snap,
            [FilterCondition(col_id=k_cid, op="non_unique")],
            [],
            engine._get_overlay_for(snap),
            engine._temp_store,
            ooc_threshold_bytes=0,
        )
        assert s_nu.visible_rows == 0

        s_iu = apply_filters_and_sort_op(
            snap,
            [FilterCondition(col_id=k_cid, op="is_unique")],
            [],
            engine._get_overlay_for(snap),
            engine._temp_store,
            ooc_threshold_bytes=0,
        )
        engine._push_snapshot(s_iu)
        assert [r["id"] for r in _visible_rows(engine)] == ["1", "2", "4"]


def test_recipe_roundtrip_and_runner_with_unique_filters(tmp_path: Path) -> None:
    """Recipes record, serialize, reload, and replay `non_unique`/`is_unique` in exact order."""
    csv_in = tmp_path / "in.csv"
    csv_in.write_text(
        "id;Kunden_ID;Land\n"
        "1;K1;DE\n"
        "2;K1;AT\n"
        "3;K2;DE\n"
        "4;K2;DE\n"
        "5;K3;DE\n",
        encoding="utf-8",
    )
    recipe_path = tmp_path / "dup_filter.csvrecipe.json"
    out_interactive = tmp_path / "out_interactive.csv"
    out_runner = tmp_path / "out_runner.csv"

    with CsvEngine(temp_root=tmp_path / "temp_rec") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_in, delimiter=";", all_as_text=True))
        kid_cid = snap.columns[1].col_id
        land_cid = snap.columns[2].col_id

        engine.apply_filters_and_sort(
            [
                FilterCondition(col_id=land_cid, op="equals", value="DE"),
                FilterCondition(col_id=kid_cid, op="non_unique", case_sensitive=False),
            ],
            [],
        )
        engine.export_csv(
            CsvExportConfig(
                path=out_interactive, delimiter=";", line_terminator="\n"
            ),
            only_visible=True,
        )
        recipe = engine.get_active_recipe(name="DE-Duplikate")
        # Mark export_config only_visible so runner exports filtered rows
        d = recipe.to_dict()
        d["export_config"]["only_visible"] = True
        Recipe.from_dict(d).save(recipe_path)

    reloaded = Recipe.load(recipe_path)
    RecipeRunner.run(
        reloaded,
        input_path=csv_in,
        output_path=out_runner,
        temp_root=tmp_path / "temp_run",
        memory_mode="eco",
    )
    assert out_runner.read_text(encoding="utf-8") == (
        "id;Kunden_ID;Land\n"
        "3;K2;DE\n"
        "4;K2;DE\n"
    )
    assert out_runner.read_text(encoding="utf-8") == out_interactive.read_text(encoding="utf-8")


def test_autofilter_dialog_unique_operators_ui_and_merge_order(qtbot: Any) -> None:
    """`AutoFilterDialog` hides value edits, keeps case checkbox active, and preserves set order."""
    _app = QApplication.instance()
    assert _app is not None

    dlg = AutoFilterDialog(
        col_id="c1",
        col_name="Kunden_ID",
        distinct_values=["A", "B", ""],
        has_more=False,
    )
    qtbot.addWidget(dlg)

    # Select `non_unique`
    nu_idx = dlg._op_combo.findData("non_unique")
    iu_idx = dlg._op_combo.findData("is_unique")
    assert nu_idx >= 0
    assert iu_idx >= 0

    dlg._op_combo.setCurrentIndex(nu_idx)
    assert not dlg._val1_edit.isEnabled()
    assert not dlg._val1_edit.isVisible()
    assert not dlg._val2_edit.isEnabled()
    assert not dlg._val2_edit.isVisible()
    assert dlg._case_check.isEnabled()
    assert not dlg._case_check.isChecked()

    conds = dlg.build_conditions()
    assert conds == [FilterCondition(col_id="c1", op="non_unique", case_sensitive=False)]

    # Switch to `is_unique` + case_sensitive=True
    dlg._op_combo.setCurrentIndex(iu_idx)
    dlg._case_check.setChecked(True)
    assert not dlg._val1_edit.isEnabled()
    assert dlg._case_check.isEnabled()
    conds_cs = dlg.build_conditions()
    assert conds_cs == [FilterCondition(col_id="c1", op="is_unique", case_sensitive=True)]

    # Reopen with existing `is_unique` + `case_sensitive=True`
    dlg2 = AutoFilterDialog(
        col_id="c1",
        col_name="Kunden_ID",
        distinct_values=["A", "B"],
        has_more=False,
        existing_conditions=conds_cs,
    )
    qtbot.addWidget(dlg2)
    assert dlg2._op_combo.currentData() == "is_unique"
    assert dlg2._case_check.isChecked()
    assert not dlg2._val1_edit.isEnabled()

    # Verify MainWindow._merge_column_filters preserves set order
    f_land = FilterCondition(col_id="land", op="equals", value="DE")
    f_kid = FilterCondition(col_id="kid", op="non_unique", case_sensitive=False)
    f_kid_cs = FilterCondition(col_id="kid", op="non_unique", case_sensitive=True)

    # New filter appended at end
    assert MainWindow._merge_column_filters([f_land], "kid", [f_kid]) == [f_land, f_kid]
    assert MainWindow._merge_column_filters([f_kid], "land", [f_land]) == [f_kid, f_land]
    # Updating existing filter keeps its position
    assert MainWindow._merge_column_filters([f_kid, f_land], "kid", [f_kid_cs]) == [
        f_kid_cs,
        f_land,
    ]
    # Clearing removes filter cleanly
    assert MainWindow._merge_column_filters([f_kid, f_land], "kid", []) == [f_land]


def test_table_model_header_tooltips_for_unique_filters(tmp_path: Path) -> None:
    """Header filter tooltips format `non_unique` and `is_unique` cleanly without `None`."""
    csv_path = tmp_path / "tip.csv"
    csv_path.write_text("a;b\n1;x\n1;y\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        c0, c1 = snap.columns[0].col_id, snap.columns[1].col_id
        snap_f = engine.apply_filters_and_sort(
            [
                FilterCondition(col_id=c0, op="non_unique", case_sensitive=True),
                FilterCondition(col_id=c1, op="is_unique", case_sensitive=False),
            ],
            [],
        )
        tips = VirtualCsvTableModel._build_header_tooltips(snap_f)
        assert "None" not in tips[0]
        assert "None" not in tips[1]
        assert tips[0] != ""
        assert tips[1] != ""
