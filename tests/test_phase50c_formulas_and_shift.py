"""Phase 50c regression tests: Formula Recalc, Auto-Fill (>10k), & Cell-Shift integrity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pytest

from csv_editor.engine import _cell_shift
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.dates import DateConversionConfig
from csv_editor.engine.mojibake import CHARSET_PRESETS, MojibakeRepairConfig
from csv_editor.engine.numbers import ColumnTypeConversionConfig
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    ColumnRef,
    CsvExportConfig,
    CsvImportConfig,
    FilterCondition,
    SortSpec,
    TableSnapshot,
)


def _load(
    tmp_path: Path, csv_text: str, *, name: str = "data.csv", all_as_text: bool = False
) -> CsvEngine:
    csv_path = tmp_path / name
    csv_path.write_text(csv_text, encoding="utf-8")
    eng = CsvEngine(temp_root=tmp_path / f"tmp_{csv_path.stem}")
    eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=all_as_text))
    return eng


def _cell(engine: CsvEngine, row: int, col_id: str) -> Any:
    return engine.fetch_page(row, 1, [col_id])[col_id][0]


# ---------------------------------------------------------------------------
# 1. Large auto_fill (> 10,000 rows) preserves external formulas & recalculates
# ---------------------------------------------------------------------------


def test_large_autofill_over_10k_preserves_external_formulas_and_recalculates(
    tmp_path: Path,
) -> None:
    """Sidecar auto_fill (>10k rows) keeps source & outside formulas and recalculates dependents."""
    n_rows = 10_020
    lines = ["A;B;C"] + [f"{i};0;0" for i in range(1, n_rows + 1)]
    with _load(tmp_path, "\n".join(lines) + "\n", name="big_af.csv") as eng:
        # Source formula at B[0], unrelated formula outside target_rows at B[10019],
        # and dependent formula at C[0] referencing B[1] and B[10014] (Excel rows 2 and 10015).
        eng.set_cells(
            [
                (0, "c1", "=A1*2"),
                (n_rows - 1, "c1", "=A10020+99"),
                (0, "c2", "=B2+B10015"),
            ]
        )
        assert _cell(eng, 0, "c1") == 2
        assert _cell(eng, n_rows - 1, "c1") == n_rows + 99
        assert _cell(eng, 0, "c2") == 0

        # Auto-fill rows 1..10014 (10,014 > 10,000 -> sidecar formula streaming path)
        eng.auto_fill(
            source_rows=slice(0, 1),
            target_rows=slice(1, 10_015),
            col_ids=["c1"],
        )

        # Source formula (row 0) and external formula (row 10019) MUST remain intact!
        assert eng.get_cell_formula(0, "c1") == "=A1*2"
        assert eng.get_cell_formula(n_rows - 1, "c1") == "=A10020+99"
        # Filled target values are accurate
        assert _cell(eng, 1, "c1") == 4
        assert _cell(eng, 10_014, "c1") == 10_015 * 2
        # Dependent formula in C[0] automatically recalculated!
        assert _cell(eng, 0, "c2") == 4 + 10_015 * 2


def test_sidecar_value_autofill_preserves_external_formulas_and_recalculates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sidecar value-series auto_fill only clears formulas inside target_rows & triggers recalc."""
    from csv_editor.engine import _autofill

    monkeypatch.setattr(_autofill, "OVERLAY_PROMOTION_THRESHOLD", 5)

    lines = ["A;B"] + ["0;0" for _ in range(12)]
    with _load(tmp_path, "\n".join(lines) + "\n", name="val_af.csv") as eng:
        eng.set_cells(
            [
                (0, "c0", 10),
                (1, "c0", 20),
                (11, "c0", "=B12+1"),  # formula outside target_rows (2..10)
                (0, "c1", "=SUM(A1:A10)"),  # dependent formula
            ]
        )
        assert eng.get_cell_formula(11, "c0") == "=B12+1"

        eng.auto_fill(
            source_rows=slice(0, 2),
            target_rows=slice(2, 10),
            col_ids=["c0"],
        )
        # External formula at row 11 preserved!
        assert eng.get_cell_formula(11, "c0") == "=B12+1"
        # Series values 10, 20, 30, ..., 100 -> sum = 550 recalculated into B[0]!
        assert _cell(eng, 9, "c0") == 100
        assert _cell(eng, 0, "c1") == 550


# ---------------------------------------------------------------------------
# 2. Filter/Sort order: evaluate stale formulas BEFORE filtering & sorting
# ---------------------------------------------------------------------------


def test_filter_on_formula_column_evaluates_stale_hidden_formula_first(tmp_path: Path) -> None:
    """Changing filter to predicate on formula column uses fresh values, not stale cache."""
    with _load(tmp_path, "A;B\n10;0\n20;0\n30;0\n", name="stale_flt.csv") as eng:
        # Row 0: B1 = =A2*2 (40); Row 1: B2 = =A2 (20); Row 2: B3 = =A3 (30)
        eng.set_cells([(0, "c1", "=A2*2"), (1, "c1", "=A2"), (2, "c1", "=A3")])
        assert _cell(eng, 0, "c1") == 40

        # Filter A >= 20 hides Row 0
        eng.apply_filters_and_sort([FilterCondition(col_id="c0", op="gte", value="20")], [])
        assert eng.current_snapshot.visible_rows == 2

        # Edit visible A2 (20 -> 100) while Row 0 is hidden (B1 cache is still 40, true value 200)
        eng.set_cells([(0, "c0", 100)])

        # Now filter by B >= 150 -> Row 0 MUST be recalculated to 200 BEFORE filtering!
        eng.apply_filters_and_sort([FilterCondition(col_id="c1", op="gte", value="150")], [])
        assert eng.current_snapshot.visible_rows == 1
        assert _cell(eng, 0, "c0") == 10
        assert _cell(eng, 0, "c1") == 200


def test_sort_on_formula_column_evaluates_stale_bulk_edit_first(tmp_path: Path) -> None:
    """Sorting by formula column after bulk replace_all sorts on fresh formula values."""
    with _load(tmp_path, "A;B\n10;0\n20;0\n30;0\n", name="stale_sort.csv") as eng:
        eng.set_cells([(0, "c1", "=A1*10"), (1, "c1", "=A2*10"), (2, "c1", "=A3*10")])
        assert [_cell(eng, r, "c1") for r in range(3)] == [100, 200, 300]

        # Bulk replace_all changes A[0]: 10 -> 50 (true B[0] is now 500)
        eng.replace_all("10", "50", col_ids=["c0"])

        # Sort ascending by B -> must evaluate B[0]=500 BEFORE sorting -> [200, 300, 500]
        eng.apply_filters_and_sort([], [SortSpec(col_id="c1", descending=False)])
        assert [_cell(eng, r, "c1") for r in range(3)] == [200, 300, 500]


# ---------------------------------------------------------------------------
# 3. Bulk & structural operations: stale tracking + recalc before export / filter
# ---------------------------------------------------------------------------


def test_bulk_ops_recalculate_stale_formulas_before_export(tmp_path: Path) -> None:
    """Bulk ops (replace_all, transform_text, type/date conv, mojibake, shift) refresh on export."""
    # 1) replace_all + export
    with _load(tmp_path, "A;B\n10;0\n20;0\n", name="bulk_rep.csv") as eng:
        eng.set_cells([(0, "c1", "=A1*3")])
        assert _cell(eng, 0, "c1") == 30
        eng.replace_all("10", "40", col_ids=["c0"])
        out1 = tmp_path / "out_rep.csv"
        eng.export_csv(CsvExportConfig(path=out1, delimiter=";", line_terminator="\n"))
        assert out1.read_text(encoding="utf-8").splitlines() == ["A;B", "40;120", "20;0"]

    # 2) transform_text + export
    with _load(tmp_path, "name;out\nabc;0\n", name="bulk_txt.csv", all_as_text=True) as eng:
        eng.set_cells([(0, "c1", '=CONCAT(A1;"!")')])
        assert _cell(eng, 0, "c1") == "abc!"
        eng.transform_text(["c0"], "upper")
        out2 = tmp_path / "out_txt.csv"
        eng.export_csv(CsvExportConfig(path=out2, delimiter=";", line_terminator="\n"))
        assert out2.read_text(encoding="utf-8").splitlines() == ["name;out", "ABC;ABC!"]

    # 3) convert_column_type + export
    with _load(tmp_path, "num;dbl\n12,5;0\n", name="bulk_num.csv", all_as_text=True) as eng:
        eng.set_cells([(0, "c1", "=A1*2")])
        eng.convert_column_type(
            ColumnTypeConversionConfig(
                col_ids=["c0"], target_type="float", decimal_separator="comma"
            )
        )
        out3 = tmp_path / "out_num.csv"
        eng.export_csv(CsvExportConfig(path=out3, delimiter=";", line_terminator="\n"))
        assert out3.read_text(encoding="utf-8").splitlines() == ["num;dbl", "12.5;25"]

    # 4) convert_date_format + export
    with _load(tmp_path, "dt;yr\n01.02.24;0\n", name="bulk_dt.csv", all_as_text=True) as eng:
        eng.set_cells([(0, "c1", "=LEN(A1)")])
        assert _cell(eng, 0, "c1") == 8
        eng.convert_date_format(
            DateConversionConfig(
                col_ids=["c0"], source_mode="auto_dmy", target_format="JJJJ-MM-TT", in_place=True
            )
        )
        out4 = tmp_path / "out_dt.csv"
        eng.export_csv(CsvExportConfig(path=out4, delimiter=";", line_terminator="\n"))
        assert out4.read_text(encoding="utf-8").splitlines() == ["dt;yr", "2024-02-01;10"]

    # 5) apply_mojibake_repair + export
    broken = "Müller".encode().decode("cp1252")
    with _load(tmp_path, f"txt;n\n{broken};0\n", name="bulk_moji.csv", all_as_text=True) as eng:
        eng.set_cells([(0, "c1", "=LEN(A1)")])
        assert _cell(eng, 0, "c1") == len(broken)
        eng.apply_mojibake_repair(
            MojibakeRepairConfig(
                col_ids=["c0"],
                encode_as="cp1252",
                decode_as="utf-8",
                passes=1,
                only_suspicious=True,
                target_chars=CHARSET_PRESETS["de"],
                in_place=True,
            )
        )
        out5 = tmp_path / "out_moji.csv"
        eng.export_csv(CsvExportConfig(path=out5, delimiter=";", line_terminator="\n"))
        assert out5.read_text(encoding="utf-8").splitlines() == ["txt;n", "Müller;6"]

    # 6) delete_cells_shift + export
    with _load(tmp_path, "A;B\n10;0\n50;0\n", name="bulk_shift.csv") as eng:
        eng.set_cells([(0, "c1", "=A1*2")])
        assert _cell(eng, 0, "c1") == 20
        eng.delete_cells_shift(slice(0, 1), ["c0"], "up")
        out6 = tmp_path / "out_shift.csv"
        eng.export_csv(CsvExportConfig(path=out6, delimiter=";", line_terminator="\n"))
        assert out6.read_text(encoding="utf-8").splitlines() == ["A;B", "50;100", ";0"]


def test_structural_ops_mark_stale_and_refresh_on_export_or_sort(tmp_path: Path) -> None:
    """Structural ops (insert/delete rows/cols, reorder, promote/demote) refresh formulas."""
    # insert_rows & delete_visual_rows
    with _load(tmp_path, "A;B\n10;0\n20;0\n", name="struct_rows.csv") as eng:
        eng.set_cells([(0, "c1", "=SUM(A:A)")])
        assert _cell(eng, 0, "c1") == 30
        eng.delete_visual_rows([slice(1, 2)])
        out1 = tmp_path / "out_delrow.csv"
        eng.export_csv(CsvExportConfig(path=out1, delimiter=";", line_terminator="\n"))
        assert out1.read_text(encoding="utf-8").splitlines() == ["A;B", "10;10"]

        eng.insert_rows(0, 1)
        out2 = tmp_path / "out_insrow.csv"
        eng.export_csv(CsvExportConfig(path=out2, delimiter=";", line_terminator="\n"))
        assert out2.read_text(encoding="utf-8").splitlines() == ["A;B", ";", "10;10"]

    # insert_column, reorder_columns, delete_columns
    with _load(tmp_path, "A;B;C\n10;20;0\n", name="struct_cols.csv") as eng:
        eng.set_cells([(0, "c2", "=A1+1")])
        assert _cell(eng, 0, "c2") == 11
        eng.reorder_columns(["c1", "c0", "c2"])  # Col A is now B (20) -> =A1+1 == 21
        out3 = tmp_path / "out_reord.csv"
        eng.export_csv(CsvExportConfig(path=out3, delimiter=";", line_terminator="\n"))
        assert out3.read_text(encoding="utf-8").splitlines() == ["B;A;C", "20;10;21"]

        eng.insert_column(0, "Z")  # Col A is now empty Z -> =A1+1 == 1
        out4 = tmp_path / "out_inscol.csv"
        eng.export_csv(CsvExportConfig(path=out4, delimiter=";", line_terminator="\n"))
        assert out4.read_text(encoding="utf-8").splitlines() == ["Z;B;A;C", ";20;10;1"]

        eng.delete_columns([eng.current_snapshot.columns[0].col_id])  # Col A back to B (20) -> 21
        out5 = tmp_path / "out_delcol.csv"
        eng.export_csv(CsvExportConfig(path=out5, delimiter=";", line_terminator="\n"))
        assert out5.read_text(encoding="utf-8").splitlines() == ["B;A;C", "20;10;21"]

    # promote_row_to_header & demote_header_to_row
    with _load(tmp_path, "A;B\n10;0\n20;0\n", name="struct_hdr.csv") as eng:
        eng.set_cells([(1, "c1", "=SUM(A:A)")])
        assert _cell(eng, 1, "c1") == 30
        eng.promote_row_to_header(0)
        out6 = tmp_path / "out_prom.csv"
        eng.export_csv(CsvExportConfig(path=out6, delimiter=";", line_terminator="\n"))
        assert out6.read_text(encoding="utf-8").splitlines() == ["10;0", "20;20"]

        eng.demote_header_to_row()
        out7 = tmp_path / "out_dem.csv"
        eng.export_csv(CsvExportConfig(path=out7, delimiter=";", line_terminator="\n"))
        assert out7.read_text(encoding="utf-8").splitlines()[-1] == "20;30"


# ---------------------------------------------------------------------------
# 4. Horizontal delete_cells_shift preserves hidden intermediate columns
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("force_streaming", [False, True])
def test_horizontal_delete_cells_shift_leaves_hidden_intermediate_col_untouched(
    tmp_path: Path, force_streaming: bool
) -> None:
    """Horizontal left/right shift only operates on passed col_ids, skipping hidden gap cols."""
    csv_text = "A;B_hid;C;D;E\n10;999;30;40;50\n11;888;31;41;51\n"
    with _load(tmp_path, csv_text, name=f"hshift_{force_streaming}.csv") as eng:
        # Put a formula in hidden intermediate column B_hid (c1) to confirm it is untouched too
        eng.set_cells([(1, "c1", "=888")])
        snap = eng.current_snapshot
        ov = eng._get_overlay_for(snap)  # noqa: SLF001
        cur_f = eng._get_formulas_for(snap)  # noqa: SLF001

        promo_thresh = 1 if force_streaming else 100_000
        # Shift LEFT selecting A (c0) and C (c2), skipping hidden intermediate B_hid (c1)
        res_left = _cell_shift.delete_cells_shift_op(
            snap,
            ov,
            cur_f,
            slice(0, 2),
            ["c0", "c2"],
            "left",
            eng._temp_store,  # noqa: SLF001
            overlay_promotion_threshold=promo_thresh,
        )
        assert res_left is not None
        new_cols, new_ov, new_f, _desc = res_left
        # Hidden column B_hid formula at row 1 MUST still exist!
        assert new_f.get("c1", {}).get(1) == "=888"

        eng._commit_with_overlay(  # noqa: SLF001
            snap, source_snapshot=snap, columns=new_cols, overlay=new_ov, formulas=new_f
        )
        page = eng.fetch_page(0, 2, ["c0", "c1", "c2", "c3", "c4"])
        # A <- D, B_hid untouched, C <- E, D <- None, E <- None
        assert [page[c][0] for c in ("c0", "c1", "c2", "c3", "c4")] == [40, 999, 50, None, None]
        assert [page[c][1] for c in ("c0", "c1", "c2", "c3", "c4")] == [41, 888, 51, None, None]

        # Undo and test Shift RIGHT selecting C (c2) and E (c4), skipping hidden D (c3)
        eng.undo()
        snap2 = eng.current_snapshot
        ov2 = eng._get_overlay_for(snap2)  # noqa: SLF001
        cur_f2 = eng._get_formulas_for(snap2)  # noqa: SLF001
        res_right = _cell_shift.delete_cells_shift_op(
            snap2,
            ov2,
            cur_f2,
            slice(0, 2),
            ["c2", "c4"],
            "right",
            eng._temp_store,  # noqa: SLF001
            overlay_promotion_threshold=promo_thresh,
        )
        assert res_right is not None
        new_cols2, new_ov2, new_f2, _desc2 = res_right
        eng._commit_with_overlay(  # noqa: SLF001
            snap2, source_snapshot=snap2, columns=new_cols2, overlay=new_ov2, formulas=new_f2
        )
        page2 = eng.fetch_page(0, 2, ["c0", "c1", "c2", "c3", "c4"])
        # A <- None, B_hid <- None, C <- A (10), D untouched (40), E <- B_hid (999)
        assert [page2[c][0] for c in ("c0", "c1", "c2", "c3", "c4")] == [None, None, 10, 40, 999]
        assert [page2[c][1] for c in ("c0", "c1", "c2", "c3", "c4")] == [None, None, 11, 41, 888]


# ---------------------------------------------------------------------------
# 5. Vertical identity streaming shift preserves > 2^53 integers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("direction", ["up", "down"])
def test_vertical_identity_streaming_shift_preserves_over_53bit_integers(
    tmp_path: Path, direction: str
) -> None:
    """Int64 column with >2^53 IDs + float overlay edit promotes to String, never Float64."""
    big_pos = 9007199254740993  # 2**53 + 1
    big_neg = -9007199254740993
    vals = [100, big_pos, 200, big_neg, 300, 400]

    with TempStore(temp_root=tmp_path / f"tmp_{direction}", memory_mode="auto") as store:
        ipc = store.next_path("ids")
        schema = pa.schema([pa.field("c0", pa.int64())])
        with store.create_writer(ipc, schema) as w:
            w.write_batch(
                pa.RecordBatch.from_arrays([pa.array(vals, type=pa.int64())], schema=schema)
            )

        col = ColumnRef("c0", "id", ipc, "c0", pl.Int64())
        snap = TableSnapshot(
            description="t",
            physical_row_count=len(vals),
            columns=(col,),
            base_row_ids_path=None,
            total_rows=len(vals),
            view_row_ids_path=None,
            visible_rows=len(vals),
        )
        # Overlay has a float edit at row 4 -> would coerce Int64 -> Float64 without >2^53 guard!
        ov = EditOverlay({"c0": {4: 1.5}})

        # overlay_promotion_threshold=2 forces _shift_vertical_identity_streaming on 6 rows
        res = _cell_shift.delete_cells_shift_op(
            snap,
            ov,
            {},
            slice(2, 3),
            ["c0"],
            direction,  # type: ignore[arg-type]
            store,
            overlay_promotion_threshold=2,
        )
        assert res is not None
        new_cols, new_ov, _new_f, _desc = res
        assert new_cols[0].dtype == pl.String

        from csv_editor.engine.exporter import read_columns_for_physical_ids

        out = read_columns_for_physical_ids(new_cols, range(len(vals)), store, overlay=new_ov)[
            "c0"
        ]
        assert "9007199254740993" in out
        assert "-9007199254740993" in out
        assert "9007199254740992.0" not in out
        if direction == "up":
            assert out == ["100", "9007199254740993", "-9007199254740993", "1.5", "400", None]
        else:
            assert out == [None, "100", "9007199254740993", "-9007199254740993", "1.5", "400"]


@pytest.mark.parametrize("direction", ["up", "down"])
def test_vertical_filtered_streaming_shift_preserves_over_53bit_integers(
    tmp_path: Path, direction: str
) -> None:
    """Filtered/sorted streaming vertical shift must also guard >2^53 Int64 IDs."""
    big_pos = 9007199254740993
    csv_path = tmp_path / f"filt_shift_{direction}.csv"
    lines = ["id;keep", f"{big_pos};1"] + [f"{i};1" for i in range(1, 200)] + ["999;0"]
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / f"tmp_f_{direction}") as eng:
        snap = eng.load_csv(
            CsvImportConfig(path=csv_path, encoding="utf-8", delimiter=";", all_as_text=False)
        )
        c_id, c_keep = snap.columns[0].col_id, snap.columns[1].col_id
        snap = eng.apply_filters_and_sort(
            [FilterCondition(col_id=c_keep, op="equals", value="1")], []
        )
        snap = eng.set_cells([(1, c_id, "1.5")])
        ov = eng._get_overlay_for(snap)  # noqa: SLF001
        cur_f = eng._get_formulas_for(snap)  # noqa: SLF001

        # For 'up', affected_rows = 200 - 2 = 198 > 50; for 'down', affected_rows = 151 > 50.
        row_slice = slice(2, 3) if direction == "up" else slice(150, 151)
        res = _cell_shift.delete_cells_shift_op(
            snap,
            ov,
            cur_f,
            row_slice,
            [c_id],
            direction,  # type: ignore[arg-type]
            eng._temp_store,  # noqa: SLF001
            overlay_promotion_threshold=50,
        )
        assert res is not None
        new_cols, new_ov, _new_f, _desc = res
        assert new_cols[0].dtype == pl.String

        from csv_editor.engine.exporter import read_columns_for_physical_ids

        out = read_columns_for_physical_ids(
            [new_cols[0]], [0, 1, 2], eng._temp_store, overlay=new_ov  # noqa: SLF001
        )[c_id]
        assert str(big_pos) in out
        assert "9007199254740992.0" not in out


def test_autofill_multi_column_sidecar_formula_reads_updated_neighbor_column(
    tmp_path: Path,
) -> None:
    """Multi-column sidecar auto_fill must evaluate col B formula against updated col A sidecar."""
    from csv_editor.engine.types import OVERLAY_PROMOTION_THRESHOLD

    n_rows = OVERLAY_PROMOTION_THRESHOLD + 20
    csv_path = tmp_path / "autofill_2col_sidecar.csv"
    csv_path.write_text(
        "a;b\n" + "".join(f"{i};\n" for i in range(1, n_rows + 5)),
        encoding="utf-8",
    )
    with CsvEngine(temp_root=tmp_path / "tmp_af2") as eng:
        snap = eng.load_csv(
            CsvImportConfig(path=csv_path, encoding="utf-8", delimiter=";", all_as_text=False)
        )
        ca, cb = snap.columns[0].col_id, snap.columns[1].col_id
        eng.set_cells([(0, ca, "100"), (0, cb, "=A1*2")])
        eng.auto_fill(slice(0, 1), slice(1, n_rows + 1), [ca, cb], copy_only=True)
        page = eng.fetch_page(0, 5)
        assert page[ca] == [100, 100, 100, 100, 100]
        assert page[cb] == [200, 200, 200, 200, 200]
        tail = eng.fetch_page(n_rows - 2, 3)
        assert tail[ca] == [100, 100, 100]
        assert tail[cb] == [200, 200, 200]


def test_filtered_sort_without_filter_change_preserves_filtered_sum_formula(
    tmp_path: Path,
) -> None:
    """Sorting a filtered sheet after an edit must keep =SUM(A:A) scoped to the active filter."""
    csv_path = tmp_path / "filter_sort_sum.csv"
    csv_path.write_text("val;cat;total\n10;x;\n20;x;\n100;y;\n200;y;\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "tmp_fs") as eng:
        snap = eng.load_csv(
            CsvImportConfig(path=csv_path, encoding="utf-8", delimiter=";", all_as_text=False)
        )
        c_val, c_cat, c_tot = (c.col_id for c in snap.columns)
        eng.set_cells([(0, c_tot, "=SUM(A:A)")])
        assert eng.fetch_page(0, 1)[c_tot][0] == 330

        flt = [FilterCondition(col_id=c_cat, op="equals", value="x")]
        eng.apply_filters_and_sort(flt, [])
        eng.set_cells([(0, c_val, "15")])
        assert eng.fetch_page(0, 2)[c_tot] == [35, None]

        # Sort while keeping the exact same active filter
        eng.apply_filters_and_sort(flt, [SortSpec(col_id=c_val, descending=True)])
        page = eng.fetch_page(0, 2)
        assert page[c_val] == [20, 15]
        # Row with val=15 carries =SUM(A:A) and MUST remain 35 (filtered), NOT 335 (unfiltered)!
        assert page[c_tot] == [None, 35]
