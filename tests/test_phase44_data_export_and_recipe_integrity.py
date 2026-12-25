"""Phase 44 tests: base_row_idx monotonicity, exporter hardening, TZ parity, recipe & CLI."""

from __future__ import annotations

import errno
import json
import logging
import signal
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

import csv_editor
from csv_editor.engine import exporter as exporter_mod
from csv_editor.engine._arrow_utils import (
    iter_row_id_chunks,
    iter_view_row_id_and_base_idx_chunks,
)
from csv_editor.engine._formula_dates import (
    build_parse_calc_date_expr,
    eval_date_func_scalar,
    parse_calc_date_scalar,
)
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.recipe import Recipe, RecipeRunner, RecipeStep
from csv_editor.engine.types import (
    CancelToken,
    CsvExportConfig,
    CsvImportConfig,
    FilterCondition,
    OperationCancelledError,
    SortSpec,
)
from csv_editor.i18n import set_language
from csv_editor.main import _run_headless_cli
from csv_editor.ui.dialogs import recipe_panel as recipe_panel_mod
from csv_editor.ui.dialogs.recipe_panel import RecipePanelDialog


def _assert_base_row_idx_invariant(engine: CsvEngine) -> tuple[list[int], list[int], list[int]]:
    """Verify strict monotonicity of `base_row_idx` and exact 1:1 parity with `base_row_ids`."""
    snap = engine.current_snapshot
    assert snap is not None
    assert snap.view_row_ids_path is not None

    base_ids: list[int] = []
    for chunk in iter_row_id_chunks(snap.base_row_ids_path, snap.total_rows, engine._temp_store):
        base_ids.extend(int(x) for x in chunk.tolist())
    assert len(base_ids) == snap.total_rows

    view_ids: list[int] = []
    view_base_indices: list[int] = []
    for v_chunk, b_chunk in iter_view_row_id_and_base_idx_chunks(
        snap.view_row_ids_path, engine._temp_store
    ):
        view_ids.extend(int(x) for x in v_chunk.tolist())
        view_base_indices.extend(int(x) for x in b_chunk.tolist())

    assert len(view_ids) == snap.visible_rows
    assert len(view_base_indices) == snap.visible_rows

    # Strict monotonicity
    for i in range(1, len(view_base_indices)):
        assert view_base_indices[i - 1] < view_base_indices[i], (
            f"base_row_idx not strictly monotonic at visual row {i}: "
            f"{view_base_indices[i - 1]} >= {view_base_indices[i]}"
        )

    # Exact 1:1 correspondence with base_row_ids_path
    for vis_idx, (vid, bidx) in enumerate(zip(view_ids, view_base_indices, strict=True)):
        assert 0 <= bidx < len(base_ids), f"base_row_idx {bidx} out of range at vis {vis_idx}"
        assert base_ids[bidx] == vid, (
            f"Mismatch at visual row {vis_idx}: base_ids[{bidx}]={base_ids[bidx]} != view_id={vid}"
        )

    return base_ids, view_ids, view_base_indices


def _write_basic_csv(path: Path, n_rows: int = 20) -> Path:
    lines = ["id;tag;val"]
    for i in range(1, n_rows + 1):
        tag = "keep" if i in (2, 6, 10, 15, 19) else "skip"
        lines.append(f"{i};{tag};{i * 10}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. base_row_idx Monotonicity, Filter -> Insert -> Ctrl+G / Delete & Sequences
# ---------------------------------------------------------------------------


def test_filter_insert_beginning_middle_end_preserves_monotonicity_ctrl_g_and_calc_position(
    tmp_path: Path,
) -> None:
    """Filter -> insert (start/middle/end) preserves base_row_idx, Ctrl+G, and Calc position."""
    csv_path = _write_basic_csv(tmp_path / "base.csv", n_rows=20)
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_id, c_tag = snap0.columns[0].col_id, snap0.columns[1].col_id

        # Visible rows correspond to 0-based base indices [1, 5, 9, 14, 18] (ids 2, 6, 10, 15, 19)
        engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_tag, op="equals", value="keep")], []
        )
        _, _, b_init = _assert_base_row_idx_invariant(engine)
        assert b_init == [1, 5, 9, 14, 18]

        # Insert 1 row at beginning (visual row 0 -> base pos 1, right before id=2)
        engine.insert_rows(0, 1)
        engine.set_cells([(0, c_id, "INS_START")])
        _, _, b_after_start = _assert_base_row_idx_invariant(engine)
        assert b_after_start == [1, 2, 6, 10, 15, 19]

        # Insert 2 rows in the middle (visual row 3 -> right before old id=10 at base_pos 10)
        engine.insert_rows(3, 2)
        engine.set_cells([(3, c_id, "INS_MID_1"), (4, c_id, "INS_MID_2")])
        _, _, b_after_mid = _assert_base_row_idx_invariant(engine)
        assert b_after_mid == [1, 2, 6, 10, 11, 12, 17, 21]

        # Insert 1 row at the end (visual row == visible_rows -> base pos == total_rows == 23)
        vis_end = engine.current_snapshot.visible_rows  # type: ignore[union-attr]
        engine.insert_rows(vis_end, 1)
        engine.set_cells([(vis_end, c_id, "INS_END")])
        _, _, b_after_end = _assert_base_row_idx_invariant(engine)
        assert b_after_end == [1, 2, 6, 10, 11, 12, 17, 21, 23]

        # O(log N) Ctrl+G must find every single visible row (including inserted ones) accurately
        for expected_vis, bidx in enumerate(b_after_end):
            vis_found, exact, actual_1b = engine.find_visual_row_for_unfiltered_row(bidx + 1)
            assert (vis_found, exact, actual_1b) == (expected_vis, True, bidx + 1)

        # Clear filter: inserted rows must sit at their exact Calc positions in the full table
        engine.apply_filters_and_sort([], [])
        full_page = engine.fetch_page(0, 50)
        ids_full = [str(v) for v in full_page[c_id]]
        assert len(ids_full) == 24
        assert ids_full[1] == "INS_START"
        assert ids_full[2] == "2"
        assert ids_full[10] == "INS_MID_1"
        assert ids_full[11] == "INS_MID_2"
        assert ids_full[12] == "10"
        assert ids_full[23] == "INS_END"


def test_filter_insert_then_delete_preserves_base_row_idx_parity(tmp_path: Path) -> None:
    """Filter -> insert -> delete maintains exact base_row_idx parity with base_row_ids_path."""
    csv_path = _write_basic_csv(tmp_path / "ins_del.csv", n_rows=20)
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_id, c_tag = snap0.columns[0].col_id, snap0.columns[1].col_id

        engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_tag, op="equals", value="keep")], []
        )
        engine.insert_rows(1, 2)
        engine.set_cells([(1, c_id, "NEW_A"), (2, c_id, "NEW_B")])
        _assert_base_row_idx_invariant(engine)

        # Delete a mix of existing & newly inserted visual rows (vis 0, 2, 5)
        engine.delete_visual_rows([slice(0, 1), slice(2, 3), slice(5, 6)])
        _, _, b_after_del = _assert_base_row_idx_invariant(engine)

        # Ctrl+G still resolves every surviving visible row with 100% accuracy
        for vis_i, bidx in enumerate(b_after_del):
            assert engine.find_visual_row_for_unfiltered_row(bidx + 1) == (vis_i, True, bidx + 1)

        # Verify page row numbers match base_row_idx + 1
        _, _, row_nums = engine.fetch_page_bundle(0, 20)
        assert row_nums == [b + 1 for b in b_after_del]


def test_undo_redo_25_step_chain_and_branch_truncation(tmp_path: Path) -> None:
    """25x Edit -> 25x Undo -> 25x Redo and Undo -> new edit clears Redo stack."""
    csv_path = tmp_path / "undo25.csv"
    csv_path.write_text("k;v\n0;init\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_v = snap0.columns[1].col_id

        for step in range(1, 26):
            engine.set_cells([(0, c_v, f"v{step}")])

        assert engine.fetch_page(0, 1)[c_v] == ["v25"]

        for step in range(24, -1, -1):
            assert engine.can_undo()
            engine.undo()
            expected = "init" if step == 0 else f"v{step}"
            assert engine.fetch_page(0, 1)[c_v] == [expected]

        assert not engine.can_undo()

        for step in range(1, 26):
            assert engine.can_redo()
            engine.redo()
            assert engine.fetch_page(0, 1)[c_v] == [f"v{step}"]

        assert not engine.can_redo()

        # Undo once -> perform new edit -> Redo must be empty
        engine.undo()
        assert engine.can_redo()
        engine.set_cells([(0, c_v, "branched")])
        assert not engine.can_redo()
        assert engine.fetch_page(0, 1)[c_v] == ["branched"]


def test_combined_operation_sequences_remain_consistent(tmp_path: Path) -> None:
    """Verify combined Filter/Sort/Insert/Delete/Undo/Reorder+Formula sequences."""
    csv_path = tmp_path / "seq.csv"
    csv_path.write_text(
        "id;cat;num\n1;A;30\n2;B;10\n3;A;20\n4;B;40\n5;A;50\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        c_id, c_cat, c_num = (c.col_id for c in snap0.columns)

        # Sequence 1: Filter -> Sort -> Insert -> Clear filter (keep sort) -> Clear all
        engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_cat, op="equals", value="A")],
            [SortSpec(col_id=c_num, descending=True)],
        )
        engine.insert_rows(1, 1)
        engine.set_cells([(1, c_id, 99), (1, c_cat, "A"), (1, c_num, 25)])
        engine.apply_filters_and_sort([], [])
        assert engine.current_snapshot is not None
        assert engine.current_snapshot.total_rows == 6
        assert engine.current_snapshot.visible_rows == 6

        # Sequence 2: Sort -> Delete -> Undo
        pre_delete_page = engine.fetch_page(0, 10)[c_id]
        engine.apply_filters_and_sort([], [SortSpec(col_id=c_num, descending=False)])
        engine.delete_visual_rows([slice(0, 2)])
        assert engine.current_snapshot.total_rows == 4
        engine.undo()  # undo delete
        assert engine.current_snapshot.total_rows == 6
        engine.undo()  # undo sort
        assert engine.fetch_page(0, 10)[c_id] == pre_delete_page

        # Sequence 3: Multiple Insert -> Delete -> Filter
        engine.insert_rows(0, 2)
        engine.set_cells([(0, c_cat, "Z"), (1, c_cat, "Z")])
        engine.delete_visual_rows([slice(0, 1)])
        engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_cat, op="equals", value="Z")], []
        )
        _assert_base_row_idx_invariant(engine)
        assert engine.current_snapshot.visible_rows == 1

        # Sequence 4: Clear filter -> Reorder columns + Formula column
        engine.apply_filters_and_sort([], [])
        engine.reorder_columns([c_num, c_cat, c_id])
        # After reorder, col A is `num`
        snap_f = engine.apply_expression_column(
            target_col_name="doubled",
            overwrite_col_id=None,
            expr_text="=A1*2",
            mode="calc",
        )
        c_dbl = snap_f.columns[-1].col_id
        page = engine.fetch_page(0, 10)
        # First row was inserted (num is None/empty -> 0*2=0), remaining have numeric values
        num_vals = page[c_num]
        dbl_vals = page[c_dbl]
        for nv, dv in zip(num_vals, dbl_vals, strict=True):
            if nv is not None and nv != "":
                assert float(dv) == pytest.approx(float(nv) * 2.0)


# ---------------------------------------------------------------------------
# 2. Export Robustness (`quote_char=None` & Post-`os.replace()` fsync failure)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_value", ["a;b", "line1\nline2"])
@pytest.mark.parametrize("quote_char", [None, ""])
def test_export_quote_none_unrepresentable_gives_localized_error_and_preserves_target(
    tmp_path: Path,
    bad_value: str,
    quote_char: str | None,
) -> None:
    """quote_char=None/'' with delimiter/newline raises localized ValueError without clobbering."""
    src_csv = tmp_path / "src.csv"
    src_csv.write_text("col1;col2\nnormal;ok\n", encoding="utf-8")
    out_csv = tmp_path / "existing_target.csv"
    original_bytes = b"PROTECTED_EXISTING_CONTENT\n"
    out_csv.write_bytes(original_bytes)

    set_language("de")
    try:
        with CsvEngine(temp_root=tmp_path / "temp") as engine:
            snap = engine.load_csv(CsvImportConfig(path=src_csv, delimiter=";"))
            engine.set_cells([(0, snap.columns[0].col_id, bad_value)])

            with pytest.raises(ValueError) as exc_info:
                engine.export_csv(
                    CsvExportConfig(
                        path=out_csv,
                        encoding="utf-8",
                        delimiter=";",
                        quote_char=quote_char,
                        line_terminator="\n",
                    )
                )

            msg = str(exc_info.value)
            assert "Texttrenner" in msg or "Quote" in msg
            assert "';'" in msg

        # Existing destination file untouched and no lingering .part files
        assert out_csv.read_bytes() == original_bytes
        assert list(tmp_path.glob("*.part")) == []
    finally:
        set_language("de")


def test_export_fsync_directory_error_after_replace_logs_warning_and_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An OSError in `_fsync_directory_posix()` after `os.replace()` must not fail the export."""
    src_csv = tmp_path / "src.csv"
    src_csv.write_text("a;b\n1;2\n3;4\n", encoding="utf-8")
    out_csv = tmp_path / "out.csv"

    def _boom_fsync(_dir_path: Path) -> None:
        raise OSError(errno.EIO, "Simulated POSIX directory fsync I/O error")

    monkeypatch.setattr(exporter_mod, "_fsync_directory_posix", _boom_fsync)

    with caplog.at_level(logging.WARNING, logger="csv_editor.engine.exporter"):
        with CsvEngine(temp_root=tmp_path / "temp") as engine:
            engine.load_csv(CsvImportConfig(path=src_csv, delimiter=";"))
            engine.export_csv(
                CsvExportConfig(
                    path=out_csv,
                    encoding="utf-8",
                    delimiter=";",
                    quote_char='"',
                    line_terminator="\n",
                )
            )

    assert out_csv.read_text(encoding="utf-8") == "a;b\n1;2\n3;4\n"
    assert any("Best-effort directory fsync failed" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# 3. Timezone Day/Year Rollover Parity in `_formula_dates.py`
# ---------------------------------------------------------------------------


def test_formula_dates_tz_rollover_scalar_and_vectorized_parity(tmp_path: Path) -> None:
    """Scalar and vectorized date paths agree on ISO timezone day/year rollovers."""
    samples = [
        ("2024-01-01T00:30:00+02:00", 2023, 12, 31),
        ("2023-12-31T23:30:00-02:00", 2024, 1, 1),
        ("2024-01-01T00:30:00.500+02:00", 2023, 12, 31),
        ("2024-06-15T12:00:00Z", 2024, 6, 15),
    ]

    # Direct scalar vs. vectorized expression check (`build_parse_calc_date_expr`)
    df = pl.DataFrame({"ts": [s[0] for s in samples]})
    vec_dates = df.select(build_parse_calc_date_expr(pl.col("ts"), "str").alias("d"))["d"].to_list()

    for (raw, exp_y, exp_m, exp_d), vec_d in zip(samples, vec_dates, strict=True):
        scalar_d = parse_calc_date_scalar(raw)
        assert scalar_d is not None
        assert (scalar_d.year, scalar_d.month, scalar_d.day) == (exp_y, exp_m, exp_d)
        assert vec_d == scalar_d
        assert eval_date_func_scalar("YEAR", "YEAR", [raw]) == exp_y
        assert eval_date_func_scalar("MONTH", "MONTH", [raw]) == exp_m
        assert eval_date_func_scalar("DAY", "DAY", [raw]) == exp_d

    # End-to-end Calc formula column using `YEAR(TRIM(A1))` (forces non-col expression path)
    csv_path = tmp_path / "tz.csv"
    csv_path.write_text(
        "ts\n"
        "  2024-01-01T00:30:00+02:00  \n"
        "  2023-12-31T23:30:00-02:00  \n"
        "  2024-05-10T10:00:00+00:00  \n",
        encoding="utf-8",
    )
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        snap_lit = engine.apply_expression_column(
            target_col_name="lit_year",
            overwrite_col_id=None,
            expr_text='=YEAR("2024-01-01T00:30:00+02:00")',
            mode="calc",
        )
        snap_trim = engine.apply_expression_column(
            target_col_name="trim_year",
            overwrite_col_id=None,
            expr_text="=YEAR(TRIM(A1))",
            mode="calc",
        )
        page = engine.fetch_page(0, 10)
        assert page[snap_lit.columns[-1].col_id] == [2023, 2023, 2023]
        assert page[snap_trim.columns[-1].col_id] == [2023, 2024, 2024]


# ---------------------------------------------------------------------------
# 4. Strict Recipe Validation, Upfront Check, Metadata & GUI/CLI Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_payload",
    [
        # "false" string instead of JSON bool in step.enabled
        {
            "version": 1,
            "steps": [
                {"kind": "trim", "params": {"cols": ["a"]}, "label": "t", "enabled": "false"}
            ],
        },
        # "false" string in import_config.has_header
        {"version": 1, "import_config": {"has_header": "false"}, "steps": []},
        # "false" string in export_config.only_visible
        {"version": 1, "export_config": {"only_visible": "false"}, "steps": []},
        # float 1.5 instead of int in version
        {"version": 1.5, "steps": []},
        # bool True instead of int in skip_rows
        {"version": 1, "import_config": {"skip_rows": True}, "steps": []},
        # float 1.5 instead of int in delete_every_nth_row.n
        {
            "version": 1,
            "steps": [{"kind": "delete_every_nth_row", "params": {"n": 1.5}, "label": "d"}],
        },
        # bool True instead of int in insert_column.at_idx
        {
            "version": 1,
            "steps": [
                {"kind": "insert_column", "params": {"at_idx": True, "name": "x"}, "label": "i"}
            ],
        },
        # unknown filter operator
        {
            "version": 1,
            "steps": [
                {
                    "kind": "filter",
                    "params": {"filters": [{"col": "a", "op": "bogus_op", "value": "1"}]},
                    "label": "f",
                }
            ],
        },
        # "false" string in filter case_sensitive
        {
            "version": 1,
            "steps": [
                {
                    "kind": "filter",
                    "params": {
                        "filters": [
                            {"col": "a", "op": "contains", "value": "x", "case_sensitive": "false"}
                        ]
                    },
                    "label": "f",
                }
            ],
        },
    ],
)
def test_strict_recipe_validation_rejects_bad_types_before_csv_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_payload: dict[str, Any],
) -> None:
    """Invalid bool/int/operator recipes fail with ValueError BEFORE `load_csv()` is ever called."""
    csv_in = tmp_path / "in.csv"
    csv_in.write_text("a;b\n1;2\n", encoding="utf-8")
    csv_out = tmp_path / "out.csv"

    load_called = False
    orig_load = CsvEngine.load_csv

    def _spy_load(self: CsvEngine, *args: Any, **kwargs: Any) -> Any:
        nonlocal load_called
        load_called = True
        return orig_load(self, *args, **kwargs)

    monkeypatch.setattr(CsvEngine, "load_csv", _spy_load)

    with pytest.raises(ValueError):
        recipe = Recipe.from_dict(bad_payload)
        RecipeRunner.run(recipe, csv_in, csv_out, temp_root=tmp_path / "temp")

    assert load_called is False
    assert not csv_out.exists()


def test_disabled_delete_step_is_skipped_by_recipe_runner(tmp_path: Path) -> None:
    """A disabled delete step (`enabled=False`) must NOT delete any rows or columns."""
    csv_in = tmp_path / "in.csv"
    csv_in.write_text("a;b\n1;x\n2;y\n3;x\n4;y\n", encoding="utf-8")
    csv_out = tmp_path / "out.csv"

    recipe = Recipe(
        name="disabled_del",
        import_config={"delimiter": ";", "encoding": "utf-8", "all_as_text": True},
        steps=(
            RecipeStep(
                kind="filter",
                params={"filters": [{"col": "b", "op": "equals", "value": "x"}]},
                label="Filter x",
                enabled=True,
            ),
            RecipeStep(
                kind="delete_filtered_rows",
                params={"keep_instead_of_delete": False},
                label="Delete filtered",
                enabled=False,
            ),
            RecipeStep(
                kind="drop_column",
                params={"cols": ["b"]},
                label="Drop b",
                enabled=False,
            ),
        ),
        export_config={
            "delimiter": ";",
            "encoding": "utf-8",
            "line_terminator": "\n",
            "only_visible": False,
        },
    )

    RecipeRunner.run(recipe, csv_in, csv_out, temp_root=tmp_path / "temp")
    assert csv_out.read_text(encoding="utf-8") == "a;b\n1;x\n2;y\n3;x\n4;y\n"


def test_legacy_recipe_without_version_metadata_loads_and_new_recipes_embed_versions() -> None:
    """Older recipes lacking engine_version/polars_version load cleanly with None defaults."""
    legacy_json = json.dumps(
        {
            "version": 1,
            "name": "Legacy",
            "created_at": "2025-01-01T12:00:00",
            "import_config": {"delimiter": ";"},
            "steps": [],
            "export_config": {"delimiter": ";"},
        }
    )
    loaded = Recipe.from_json(legacy_json)
    assert loaded.engine_version is None
    assert loaded.polars_version is None
    loaded.validate()

    fresh = Recipe(name="Fresh")
    assert fresh.engine_version == csv_editor.__version__
    assert fresh.polars_version == pl.__version__
    roundtrip = Recipe.from_json(fresh.to_json())
    assert roundtrip.engine_version == csv_editor.__version__
    assert roundtrip.polars_version == pl.__version__


def test_gui_engine_vs_recipe_runner_vs_cli_byte_parity(tmp_path: Path) -> None:
    """GUI engine export, RecipeRunner.run(), and headless CLI produce byte-identical output."""
    csv_in = tmp_path / "input.csv"
    csv_in.write_text(
        "name;amount;tag\n"
        "  Beta ;20;keep\n"
        "  Alpha ;50;skip\n"
        "  Gamma ;10;keep\n"
        "  Delta ;30;keep\n",
        encoding="utf-8",
    )
    out_gui = tmp_path / "out_gui.csv"
    out_runner = tmp_path / "out_runner.csv"
    out_cli = tmp_path / "out_cli.csv"
    recipe_path = tmp_path / "pipeline.csvrecipe.json"

    with CsvEngine(temp_root=tmp_path / "temp_gui") as engine:
        snap = engine.load_csv(
            CsvImportConfig(path=csv_in, delimiter=";", encoding="utf-8", all_as_text=True)
        )
        c_name, c_amount, c_tag = (c.col_id for c in snap.columns)
        engine.transform_text([c_name], mode="trim")
        engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_tag, op="equals", value="keep")],
            [SortSpec(col_id=c_amount, descending=True)],
        )
        engine.export_csv(
            CsvExportConfig(
                path=out_gui,
                encoding="utf-8",
                delimiter=";",
                quote_char='"',
                line_terminator="\n",
                include_header=True,
            ),
            only_visible=True,
        )
        recipe = engine.get_active_recipe(name="parity")
        recipe.save(recipe_path)

    RecipeRunner.run(recipe, csv_in, out_runner, temp_root=tmp_path / "temp_runner")
    rc = _run_headless_cli([str(recipe_path), "--input", str(csv_in), "--output", str(out_cli)])
    assert rc == 0

    gui_bytes = out_gui.read_bytes()
    assert out_runner.read_bytes() == gui_bytes
    assert out_cli.read_bytes() == gui_bytes


# ---------------------------------------------------------------------------
# 5. Windows CLI Quoting, GUI Save Error Dialog & CLI SIGINT Exit Code 130
# ---------------------------------------------------------------------------


def test_windows_cli_command_uses_cmd_and_powershell_safe_quoting(
    qtbot: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On Windows, `_build_cli_command()` must not emit single-quoted PowerShell-only syntax."""
    recipe = Recipe(name="My Report 2026")
    dlg = RecipePanelDialog(recipe)
    qtbot.addWidget(dlg)

    monkeypatch.setattr(recipe_panel_mod.os, "name", "nt")
    cmd = dlg._build_cli_command(recipe)
    assert "'" not in cmd
    assert "My_Report_2026.csvrecipe.json" in cmd

    # Also verify a filename containing spaces uses double quotes via subprocess.list2cmdline
    monkeypatch.setattr(
        recipe_panel_mod,
        "sanitize_recipe_filename",
        lambda _name, fallback="recipe": "My Report",
    )
    cmd_spaces = dlg._build_cli_command(recipe)
    assert "'" not in cmd_spaces
    assert '"My Report.csvrecipe.json"' in cmd_spaces
    dlg.close()


def test_save_template_permission_error_shows_warning_dialog(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_on_save_template()` catches PermissionError and shows QMessageBox.warning instead."""
    recipe = Recipe(name="BlockedSave")
    dlg = RecipePanelDialog(recipe)
    qtbot.addWidget(dlg)

    target = tmp_path / "readonly.csvrecipe.json"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (str(target), "Recipe (*.csvrecipe.json)"),
    )

    def _raise_perm(self: Recipe, _path: Path) -> None:
        raise PermissionError("Read-only directory")

    monkeypatch.setattr(Recipe, "save", _raise_perm)

    warnings: list[tuple[str, str]] = []
    infos: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, msg, *a, **kw: (
            warnings.append((str(title), str(msg))) or QMessageBox.StandardButton.Ok
        ),
    )
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, title, msg, *a, **kw: (
            infos.append((str(title), str(msg))) or QMessageBox.StandardButton.Ok
        ),
    )

    dlg._on_save_template()
    assert len(warnings) == 1
    assert len(infos) == 0
    assert "Read-only directory" in warnings[0][1]
    dlg.close()


def test_cli_sigint_triggers_cancel_token_and_returns_exit_code_130(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI installs SIGINT handler wired to CancelToken and returns exit code 130 on cancel."""
    csv_in = tmp_path / "in.csv"
    csv_in.write_text("a;b\n1;2\n", encoding="utf-8")
    csv_out = tmp_path / "out.csv"
    recipe_path = tmp_path / "r.csvrecipe.json"
    Recipe(name="CancelTest", import_config={"delimiter": ";"}).save(recipe_path)

    prev_handler = signal.getsignal(signal.SIGINT)
    observed_cancel_tokens: list[CancelToken | None] = []

    def _fake_run(**kwargs: Any) -> Path:
        tok: CancelToken | None = kwargs.get("cancel_token")
        observed_cancel_tokens.append(tok)
        assert tok is not None
        assert not tok.is_cancelled
        # Trigger the installed SIGINT handler as if user pressed Ctrl+C
        cur_handler = signal.getsignal(signal.SIGINT)
        assert callable(cur_handler)
        cur_handler(signal.SIGINT, None)
        assert tok.is_cancelled
        tok.raise_if_cancelled()
        return Path(kwargs["output_path"])

    monkeypatch.setattr(RecipeRunner, "run", staticmethod(_fake_run))

    rc = _run_headless_cli([str(recipe_path), "--input", str(csv_in), "--output", str(csv_out)])
    assert rc == 130
    assert len(observed_cancel_tokens) == 1
    assert signal.getsignal(signal.SIGINT) is prev_handler
    captured = capsys.readouterr()
    assert captured.err.strip() != ""


def test_cli_keyboard_interrupt_returns_exit_code_130(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI catches raw KeyboardInterrupt cleanly and returns exit code 130."""
    csv_in = tmp_path / "in.csv"
    csv_in.write_text("a;b\n1;2\n", encoding="utf-8")
    recipe_path = tmp_path / "r.csvrecipe.json"
    Recipe(name="KbIntTest", import_config={"delimiter": ";"}).save(recipe_path)

    def _raise_kb(**_kwargs: Any) -> Path:
        raise KeyboardInterrupt

    monkeypatch.setattr(RecipeRunner, "run", staticmethod(_raise_kb))

    rc = _run_headless_cli([str(recipe_path), "--input", str(csv_in)])
    assert rc == 130
    assert capsys.readouterr().err.strip() != ""


def test_cli_operation_cancelled_error_returns_exit_code_130(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI catches OperationCancelledError directly and returns exit code 130."""
    csv_in = tmp_path / "in.csv"
    csv_in.write_text("a;b\n1;2\n", encoding="utf-8")
    recipe_path = tmp_path / "r.csvrecipe.json"
    Recipe(name="CancelErrTest", import_config={"delimiter": ";"}).save(recipe_path)

    def _raise_cancel(**_kwargs: Any) -> Path:
        raise OperationCancelledError("cancelled")

    monkeypatch.setattr(RecipeRunner, "run", staticmethod(_raise_cancel))
    assert _run_headless_cli([str(recipe_path), "--input", str(csv_in)]) == 130


def test_insert_into_view_row_ids_with_base_idx_shift_across_multiple_batches(
    tmp_path: Path,
) -> None:
    """Direct regression test: `shift_following_base_by` shifts trailing batches accurately."""
    from csv_editor.engine._arrow_utils import (
        insert_into_view_row_ids_with_base_idx,
        write_view_row_id_chunks_with_base_idx,
    )
    from csv_editor.engine.temp_store import TempStore

    with TempStore(temp_root=tmp_path / "ts", memory_mode="eco") as store:
        # 2 full batches + tail (small test: 20 rows split via writer, then insert at pos 5)
        ids = np.arange(0, 20, dtype=np.uint32) * np.uint32(2)
        base_idx = np.arange(0, 20, dtype=np.uint32) * np.uint32(2)
        src_path, written = write_view_row_id_chunks_with_base_idx([(ids, base_idx)], store)
        assert written == 20

        new_ids = np.array([1000, 1001, 1002], dtype=np.uint32)
        new_base = np.array([10, 11, 12], dtype=np.uint32)
        out_path = insert_into_view_row_ids_with_base_idx(
            src_path,
            20,
            5,
            new_ids,
            new_base,
            store,
            shift_following_base_by=3,
        )
        got_ids: list[int] = []
        got_base: list[int] = []
        for ic, bc in iter_view_row_id_and_base_idx_chunks(out_path, store):
            got_ids.extend(int(x) for x in ic.tolist())
            got_base.extend(int(x) for x in bc.tolist())

        assert got_ids == [0, 2, 4, 6, 8, 1000, 1001, 1002, *range(10, 40, 2)]
        assert got_base == [0, 2, 4, 6, 8, 10, 11, 12, *[b + 3 for b in range(10, 40, 2)]]
