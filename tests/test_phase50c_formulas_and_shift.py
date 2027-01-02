"""Phase 50c regression tests: Cell-Shift integrity & >53-bit precision."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pyarrow as pa
import pytest

from csv_editor.engine import _cell_shift
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.exporter import read_columns_for_physical_ids
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    ColumnRef,
    CsvImportConfig,
    FilterCondition,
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


# ---------------------------------------------------------------------------
# 1. Horizontal delete_cells_shift preserves hidden intermediate columns
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("force_streaming", [False, True])
def test_horizontal_delete_cells_shift_leaves_hidden_intermediate_col_untouched(
    tmp_path: Path, force_streaming: bool
) -> None:
    """Horizontal left/right shift only operates on passed col_ids, skipping hidden gap cols."""
    csv_text = "A;B_hid;C;D;E\n10;999;30;40;50\n11;888;31;41;51\n"
    with _load(tmp_path, csv_text, name=f"hshift_{force_streaming}.csv") as eng:
        snap = eng.current_snapshot
        ov = eng._get_overlay_for(snap)  # noqa: SLF001

        promo_thresh = 1 if force_streaming else 100_000
        # Shift LEFT selecting A (c0) and C (c2), skipping hidden intermediate B_hid (c1)
        res_left = _cell_shift.delete_cells_shift_op(
            snap,
            ov,
            slice(0, 2),
            ["c0", "c2"],
            "left",
            eng._temp_store,  # noqa: SLF001
            overlay_promotion_threshold=promo_thresh,
        )
        assert res_left is not None
        new_cols, new_ov, _desc = res_left

        eng._commit_with_overlay(  # noqa: SLF001
            snap, source_snapshot=snap, columns=new_cols, overlay=new_ov
        )
        page = eng.fetch_page(0, 2, ["c0", "c1", "c2", "c3", "c4"])
        # A <- D, B_hid untouched, C <- E, D <- None, E <- None
        assert [page[c][0] for c in ("c0", "c1", "c2", "c3", "c4")] == [40, 999, 50, None, None]
        assert [page[c][1] for c in ("c0", "c1", "c2", "c3", "c4")] == [41, 888, 51, None, None]

        # Undo and test Shift RIGHT selecting C (c2) and E (c4), skipping hidden D (c3)
        eng.undo()
        snap2 = eng.current_snapshot
        ov2 = eng._get_overlay_for(snap2)  # noqa: SLF001
        res_right = _cell_shift.delete_cells_shift_op(
            snap2,
            ov2,
            slice(0, 2),
            ["c2", "c4"],
            "right",
            eng._temp_store,  # noqa: SLF001
            overlay_promotion_threshold=promo_thresh,
        )
        assert res_right is not None
        new_cols2, new_ov2, _desc2 = res_right
        eng._commit_with_overlay(  # noqa: SLF001
            snap2, source_snapshot=snap2, columns=new_cols2, overlay=new_ov2
        )
        page2 = eng.fetch_page(0, 2, ["c0", "c1", "c2", "c3", "c4"])
        # A <- None, B_hid <- None, C <- A (10), D untouched (40), E <- B_hid (999)
        assert [page2[c][0] for c in ("c0", "c1", "c2", "c3", "c4")] == [None, None, 10, 40, 999]
        assert [page2[c][1] for c in ("c0", "c1", "c2", "c3", "c4")] == [None, None, 11, 41, 888]


# ---------------------------------------------------------------------------
# 2. Vertical identity streaming shift preserves > 2^53 integers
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
            slice(2, 3),
            ["c0"],
            direction,  # type: ignore[arg-type]
            store,
            overlay_promotion_threshold=2,
        )
        assert res is not None
        new_cols, new_ov, _desc = res
        assert new_cols[0].dtype == pl.String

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

        # For 'up', affected_rows = 200 - 2 = 198 > 50; for 'down', affected_rows = 151 > 50.
        row_slice = slice(2, 3) if direction == "up" else slice(150, 151)
        res = _cell_shift.delete_cells_shift_op(
            snap,
            ov,
            row_slice,
            [c_id],
            direction,  # type: ignore[arg-type]
            eng._temp_store,  # noqa: SLF001
            overlay_promotion_threshold=50,
        )
        assert res is not None
        new_cols, new_ov, _desc = res
        assert new_cols[0].dtype == pl.String

        out = read_columns_for_physical_ids(
            [new_cols[0]], [0, 1, 2], eng._temp_store, overlay=new_ov  # noqa: SLF001
        )[c_id]
        assert str(big_pos) in out
        assert "9007199254740992.0" not in out
