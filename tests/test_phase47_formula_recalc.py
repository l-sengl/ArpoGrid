"""Phase 47 tests: reactive cell-formula recalculation, cycle detection & F9 recalc."""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Any

import pytest

from csv_editor.engine import _editing, _formula_recalc
from csv_editor.engine.calc_parser import ERR_CIRC, extract_calc_references
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import (
    CancelToken,
    CsvImportConfig,
    FilterCondition,
    OperationCancelledError,
    SortSpec,
)
from csv_editor.i18n import set_language


def _load_csv_engine(tmp_path: Path, text: str) -> CsvEngine:
    csv_path = tmp_path / "data.csv"
    csv_path.write_text(text, encoding="utf-8")
    engine = CsvEngine(temp_root=tmp_path / "temp")
    engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
    return engine


def _cell(engine: CsvEngine, row: int, col_id: str) -> Any:
    return engine.fetch_page(row, 1, [col_id])[col_id][0]


# ---------------------------------------------------------------------------
# 1. AST Reference Extraction
# ---------------------------------------------------------------------------


def test_extract_calc_references_cells_ranges_and_whole_cols() -> None:
    refs = extract_calc_references("=SUMME(A1:A5; $B$2; C:C) + D10")
    assert (1, 1) in refs.cells  # $B$2
    assert (3, 9) in refs.cells  # D10
    assert (0, 0, 0, 4) in refs.ranges  # A1:A5
    assert 2 in refs.whole_cols  # C:C


def test_extract_calc_references_syntax_error_returns_empty() -> None:
    refs = extract_calc_references("=SUM(A1:")
    assert refs.cells == ()
    assert refs.ranges == ()
    assert refs.whole_cols == frozenset()


# ---------------------------------------------------------------------------
# 2. Reactive Chain, Diamond DAG & Atomic Undo / Redo
# ---------------------------------------------------------------------------


def test_reactive_chain_and_atomic_undo_redo(tmp_path: Path) -> None:
    """A1 -> B1 (=A1*2) -> C1 (=B1+5) updates atomically; single Undo restores all."""
    with _load_csv_engine(tmp_path, "A;B;C\n10;0;0\n") as engine:
        engine.set_cells([(0, "c1", "=A1*2")])
        engine.set_cells([(0, "c2", "=B1+5")])
        assert _cell(engine, 0, "c1") == 20
        assert _cell(engine, 0, "c2") == 25

        # Edit A1 from 10 to 20 -> B1=40, C1=45 in one atomic Undo step
        engine.set_cells([(0, "c0", 20)])
        assert _cell(engine, 0, "c0") == 20
        assert _cell(engine, 0, "c1") == 40
        assert _cell(engine, 0, "c2") == 45

        # Single Undo restores A1=10, B1=20, C1=25
        engine.undo()
        assert _cell(engine, 0, "c0") == 10
        assert _cell(engine, 0, "c1") == 20
        assert _cell(engine, 0, "c2") == 25

        # Single Redo restores A1=20, B1=40, C1=45
        engine.redo()
        assert _cell(engine, 0, "c0") == 20
        assert _cell(engine, 0, "c1") == 40
        assert _cell(engine, 0, "c2") == 45


def test_diamond_dependency_topological_order(tmp_path: Path) -> None:
    """A1 -> B1, A1 -> C1, B1+C1 -> D1 evaluates in strict topological order."""
    with _load_csv_engine(tmp_path, "A;B;C;D\n3;0;0;0\n") as engine:
        engine.set_cells([(0, "c1", "=A1*10"), (0, "c2", "=A1+7"), (0, "c3", "=B1+C1")])
        assert _cell(engine, 0, "c1") == 30
        assert _cell(engine, 0, "c2") == 10
        assert _cell(engine, 0, "c3") == 40

        engine.set_cells([(0, "c0", 5)])
        assert _cell(engine, 0, "c1") == 50
        assert _cell(engine, 0, "c2") == 12
        assert _cell(engine, 0, "c3") == 62


# ---------------------------------------------------------------------------
# 3. Range Formulas, Clear, Paste TSV & Phantom Materialization
# ---------------------------------------------------------------------------


def test_range_formula_recalc_on_edit_clear_and_paste(tmp_path: Path) -> None:
    """=SUMME(A1:A5) and =SUM(A:A) react to edit, clear (fill ''), and paste_tsv_block."""
    with _load_csv_engine(tmp_path, "A;B;C\n1;0;0\n2;0;0\n3;0;0\n4;0;0\n5;0;0\n") as engine:
        engine.set_cells([(0, "c1", "=SUMME(A1:A5)"), (0, "c2", "=SUM(A:A)")])
        assert _cell(engine, 0, "c1") == 15
        assert _cell(engine, 0, "c2") == 15

        # Change A3 (row index 2) from 3 to 13 -> sum becomes 25
        engine.set_cells([(2, "c0", 13)])
        assert _cell(engine, 0, "c1") == 25
        assert _cell(engine, 0, "c2") == 25

        # Clear A3 via fill_selection(..., "") -> sum becomes 12
        engine.fill_selection(slice(2, 3), ["c0"], "")
        assert _cell(engine, 0, "c1") == 12
        assert _cell(engine, 0, "c2") == 12

        # Undo clear restores A3=13 and sum=25
        engine.undo()
        assert _cell(engine, 2, "c0") == 13
        assert _cell(engine, 0, "c1") == 25

        # Paste TSV into A1:A2 -> A1=100, A2=200 => 100+200+13+4+5 = 322
        engine.paste_tsv_block(0, 0, "100\n200")
        assert _cell(engine, 0, "c1") == 322
        assert _cell(engine, 0, "c2") == 322

        # Undo paste restores A1=1, A2=2 and sum=25 atomically
        engine.undo()
        assert _cell(engine, 0, "c0") == 1
        assert _cell(engine, 1, "c0") == 2
        assert _cell(engine, 0, "c1") == 25


def test_materialize_and_set_cells_triggers_recalc(tmp_path: Path) -> None:
    """Editing an existing or materialized cell via materialize_and_set_cells recalculates."""
    with _load_csv_engine(tmp_path, "A;B\n4;0\n") as engine:
        engine.set_cells([(0, "c1", "=SUM(A:A)")])
        assert _cell(engine, 0, "c1") == 4

        # Materialize row 2 (index 1) with A2=6 -> SUM(A:A) becomes 10
        engine.materialize_and_set_cells([(1, 0, 6)])
        assert _cell(engine, 1, "c0") == 6
        assert _cell(engine, 0, "c1") == 10

        engine.undo()
        assert _cell(engine, 0, "c1") == 4


# ---------------------------------------------------------------------------
# 4. Direct, Range, and Indirect Cycles + Downstream IFERROR + Recovery
# ---------------------------------------------------------------------------


def test_direct_and_range_self_cycles_return_circ_error(tmp_path: Path) -> None:
    with _load_csv_engine(tmp_path, "A;B\n10;0\n20;0\n") as engine:
        # Direct self-cycle: A1 = =A1+1
        engine.set_cells([(0, "c0", "=A1+1")])
        assert _cell(engine, 0, "c0") == ERR_CIRC
        err = engine.get_cell_formula_error(0, "c0")
        assert err is not None and "#CIRC!" in err

        # Range self-cycle: A2 = =SUM(A1:A2)
        engine.set_cells([(1, "c0", "=SUM(A1:A2)")])
        assert _cell(engine, 1, "c0") == ERR_CIRC

        # Whole-column self-cycle: B1 = =SUM(B:B)
        engine.set_cells([(0, "c1", "=SUM(B:B)")])
        assert _cell(engine, 0, "c1") == ERR_CIRC


def test_indirect_cycle_downstream_iferror_and_recovery(tmp_path: Path) -> None:
    """A1 <-> B1 marks both #CIRC!, C1=A1+5 propagates #CIRC!, D1=IFERROR catches it."""
    with _load_csv_engine(tmp_path, "A;B;C;D\n0;5;0;0\n") as engine:
        engine.set_cells([(0, "c0", "=B1")])
        engine.set_cells([(0, "c2", "=A1+5")])
        engine.set_cells([(0, "c3", "=IFERROR(A1; 99)")])
        assert _cell(engine, 0, "c0") == 5
        assert _cell(engine, 0, "c2") == 10
        assert _cell(engine, 0, "c3") == 5

        # Close indirect cycle: B1 = =A1
        engine.set_cells([(0, "c1", "=A1")])
        assert _cell(engine, 0, "c0") == ERR_CIRC
        assert _cell(engine, 0, "c1") == ERR_CIRC
        assert _cell(engine, 0, "c2") == ERR_CIRC
        assert _cell(engine, 0, "c3") == 99
        assert engine.get_cell_formula_error(0, "c0") is not None
        assert engine.get_cell_formula_error(0, "c1") is not None

        # Break cycle by setting B1 = 42 -> A1, C1, D1 all recover cleanly
        engine.set_cells([(0, "c1", 42)])
        assert _cell(engine, 0, "c0") == 42
        assert _cell(engine, 0, "c2") == 47
        assert _cell(engine, 0, "c3") == 42
        assert engine.get_cell_formula_error(0, "c0") is None


def test_three_node_cycle_detected_deterministically(tmp_path: Path) -> None:
    with _load_csv_engine(tmp_path, "A;B;C\n1;2;3\n") as engine:
        engine.set_cells([(0, "c0", "=B1"), (0, "c1", "=C1"), (0, "c2", "=A1")])
        assert _cell(engine, 0, "c0") == ERR_CIRC
        assert _cell(engine, 0, "c1") == ERR_CIRC
        assert _cell(engine, 0, "c2") == ERR_CIRC


# ---------------------------------------------------------------------------
# 5. Sorted / Filtered Views + F9 Full Recalc + CancelToken
# ---------------------------------------------------------------------------


def test_sort_and_filter_recalc_and_f9_undo(tmp_path: Path) -> None:
    """Reactive recalc and F9 work cleanly on sorted and filtered views with Undo."""
    with _load_csv_engine(tmp_path, "A;B\n10;0\n20;0\n30;0\n") as engine:
        # Row 0 (A=10): B = =A1*2 -> 20; Row 2 (A=30): B = =A3*2 -> 60
        engine.set_cells([(0, "c1", "=A1*2"), (2, "c1", "=A3*2")])
        assert _cell(engine, 0, "c1") == 20
        assert _cell(engine, 2, "c1") == 60

        # Sort descending by A: visual rows are now [30, 20, 10]
        # Visual row 0 now holds formula =A3*2 (cached 60); visual row 2 holds =A1*2 (cached 20)
        engine.apply_filters_and_sort([], [SortSpec(col_id="c0", descending=True)])
        assert _cell(engine, 0, "c0") == 30
        assert _cell(engine, 2, "c0") == 10

        # F9 recalculates all visible formulas against current visual order:
        # Visual row 0 (=A3*2) sees A3=10 -> 20; Visual row 2 (=A1*2) sees A1=30 -> 60
        engine.recalculate_formulas()
        assert _cell(engine, 0, "c1") == 20
        assert _cell(engine, 2, "c1") == 60

        # Undo F9 restores pre-F9 cached values
        engine.undo()
        assert _cell(engine, 0, "c1") == 60
        assert _cell(engine, 2, "c1") == 20

        # Reactive edit on sorted view: change visual A1 (currently 30) to 50
        # Visual row 2 holds =A1*2 -> immediately updates to 100!
        engine.set_cells([(0, "c0", 50)])
        assert _cell(engine, 2, "c1") == 100

        # Filter to A >= 20 -> visual rows: [50 (pid 2), 20 (pid 1)]
        engine.apply_filters_and_sort(
            [FilterCondition(col_id="c0", op="gte", value="20")],
            [SortSpec(col_id="c0", descending=True)],
        )
        # Add formula on visible row 1 referencing visible A1
        engine.set_cells([(1, "c1", "=A1+1")])
        assert _cell(engine, 1, "c1") == 51
        engine.set_cells([(0, "c0", 70)])
        assert _cell(engine, 1, "c1") == 71


def test_recalculate_formulas_cancel_token_and_volatile(tmp_path: Path) -> None:
    with _load_csv_engine(tmp_path, "A;B\n1;0\n") as engine:
        engine.set_cells([(0, "c1", "=HEUTE()")])
        val = _cell(engine, 0, "c1")
        assert isinstance(val, str) and len(val) == 10 and val[4] == "-"

        # Pre-cancelled token aborts cleanly
        tok = CancelToken()
        tok.cancel()
        with pytest.raises(OperationCancelledError):
            engine.recalculate_formulas(cancel=tok)

        # Progress callback reaches 100%
        pcts: list[int] = []
        engine.recalculate_formulas(progress=lambda p, _m: pcts.append(p))
        assert pcts and pcts[-1] == 100


# ---------------------------------------------------------------------------
# 6. Auto-Recalc Guard Limit & F9 Fallback
# ---------------------------------------------------------------------------


def test_auto_recalc_cell_limit_defers_to_f9(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When affected formulas exceed AUTO_RECALC_CELL_LIMIT, edit does not block; F9 finishes."""
    rows = "\n".join(f"{i};0" for i in range(1, 11))
    with _load_csv_engine(tmp_path, f"A;B\n{rows}\n") as engine:
        # 8 cells in column B depend on A1
        engine.set_cells([(r, "c1", "=A1*2") for r in range(8)])
        for r in range(8):
            assert _cell(engine, r, "c1") == 2

        monkeypatch.setattr(_formula_recalc, "AUTO_RECALC_CELL_LIMIT", 5)
        # Re-bind default parameter via wrapper or patch inside recalculate_dependent_formulas:
        orig_fn = _formula_recalc.recalculate_dependent_formulas

        def _limited(*args: Any, **kwargs: Any) -> _formula_recalc.RecalcResult:
            kwargs["auto_limit"] = 5
            return orig_fn(*args, **kwargs)

        monkeypatch.setattr(_editing, "recalculate_dependent_formulas", _limited)

        # Edit A1 from 1 to 10 -> 8 > 5 => cascade skipped, limit_exceeded=True
        engine.set_cells([(0, "c0", 10)])
        assert _cell(engine, 0, "c0") == 10
        assert _cell(engine, 0, "c1") == 2  # still old cached value
        _rc, _chg, _cyc, limit_exceeded = engine.get_last_recalc_summary()
        assert limit_exceeded is True

        # F9 recalculates all 8 formulas unconditionally
        engine.recalculate_formulas()
        for r in range(8):
            assert _cell(engine, r, "c1") == 20


# ---------------------------------------------------------------------------
# 7. Zero-Overhead Guarantee When Table Has No Cell Formulas
# ---------------------------------------------------------------------------


def test_zero_overhead_no_recalc_called_without_formulas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With cur_formulas == {}, reactive recalc is never invoked on edits/clear/paste."""
    calls = 0

    def _spy(*args: Any, **kwargs: Any) -> _formula_recalc.RecalcResult:
        nonlocal calls
        calls += 1
        return _formula_recalc.recalculate_dependent_formulas(*args, **kwargs)

    monkeypatch.setattr(_editing, "recalculate_dependent_formulas", _spy)

    with _load_csv_engine(tmp_path, "A;B\n1;2\n3;4\n") as engine:
        assert engine.has_cell_formulas() is False
        engine.set_cells([(0, "c0", 100)])
        engine.materialize_and_set_cells([(2, 0, 200)])
        engine.fill_selection(slice(0, 1), ["c0"], "")
        engine.paste_tsv_block(0, 0, "7\t8\n9\t10")
        assert calls == 0
        assert engine.has_cell_formulas() is False


# ---------------------------------------------------------------------------
# 8. Independent LibreOffice Calc Reference Values (DE / EN / Mixed Syntax)
# ---------------------------------------------------------------------------


def test_libreoffice_calc_reference_cases_reactive(tmp_path: Path) -> None:
    """Verify LibreOffice Calc reference outputs (=RUNDEN(1,25;1), =SUMME(1;2;3), mixed DE/EN)."""
    with _load_csv_engine(tmp_path, "A;B;C;D\n1,25;0;0;0\n") as engine:
        engine.set_cells(
            [
                (0, "c1", "=RUNDEN(1,25;1)"),
                (0, "c2", "=SUMME(1;2;3)"),
                (0, "c3", "=WENN(A1>10; RUNDEN(A1*1,19; 2); SUM(A1, 5))"),
            ]
        )
        assert _cell(engine, 0, "c1") == pytest.approx(1.3)
        assert _cell(engine, 0, "c2") == 6
        assert _cell(engine, 0, "c3") == pytest.approx(6.25)

        # Reactive update with German decimal input -> switches IF branch
        engine.set_cells([(0, "c0", "20")])
        assert _cell(engine, 0, "c3") == pytest.approx(23.8)


# ---------------------------------------------------------------------------
# 9. UI Integration: VirtualCsvTableModel Cache Patching & MainWindow F9
# ---------------------------------------------------------------------------


def test_ui_table_model_and_main_window_f9(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from csv_editor.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    assert app is not None

    csv_path = tmp_path / "ui_recalc.csv"
    csv_path.write_text("A;B;C\n10;0;0\n20;0;0\n", encoding="utf-8")

    set_language("de")
    win = MainWindow()
    try:
        snap = win._engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        win._model.set_snapshot(snap)
        # Prime page 0 into VirtualCsvTableModel's cache synchronously via direct bundle
        page_data, page_f, _rn = win._engine.fetch_page_bundle(0, 2)
        win._model._store_page(0, page_data, page_f)

        assert win.action_recalculate_formulas.shortcut().toString() == "F9"

        # Enter formulas via model.setData
        assert win._model.setData(win._model.index(0, 1), "=A1*2", Qt.ItemDataRole.EditRole)
        assert win._model.setData(win._model.index(0, 2), "=B1+5", Qt.ItemDataRole.EditRole)
        assert win._model.data(win._model.index(0, 1), Qt.ItemDataRole.DisplayRole) == "20"
        assert win._model.data(win._model.index(0, 2), Qt.ItemDataRole.DisplayRole) == "25"

        # Edit A1 via model.setData -> B1 & C1 update immediately in cached model!
        assert win._model.setData(win._model.index(0, 0), "30", Qt.ItemDataRole.EditRole)
        assert win._model.data(win._model.index(0, 1), Qt.ItemDataRole.DisplayRole) == "60"
        assert win._model.data(win._model.index(0, 2), Qt.ItemDataRole.DisplayRole) == "65"

        # Trigger F9 recalc action cleanly
        win.recalculate_formulas()
        assert "2" in win.statusBar().currentMessage()
    finally:
        win.close()
        win._engine.close()


# ---------------------------------------------------------------------------
# 10. Phase 48e: Filtered-Out Formulas, Multi-Cycle Tarjan & Scale Tests
# ---------------------------------------------------------------------------


def test_filtered_hidden_formula_recalculates_on_filter_removal_with_undo_and_f9(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Filter on -> edit referenced cell -> filter off updates hidden formulas (+ Undo & F9)."""
    with _load_csv_engine(tmp_path, "A;B;C\n10;0;0\n20;0;0\n30;0;0\n") as engine:
        # Row 0 (pid 0) holds B1 = =A2*2 (40) and downstream C1 = =B1+5 (45).
        # Row 2 (pid 2) holds B3 = =SUM(A1:A3) (60).
        engine.set_cells([(0, "c1", "=A2*2"), (0, "c2", "=B1+5"), (2, "c1", "=SUM(A1:A3)")])
        assert _cell(engine, 0, "c1") == 40
        assert _cell(engine, 0, "c2") == 45
        assert _cell(engine, 2, "c1") == 60

        # Filter A >= 20 -> Row 0 (B1, C1) is hidden; visual rows are [20 (pid 1), 30 (pid 2)]
        engine.apply_filters_and_sort(
            [FilterCondition(col_id="c0", op="gte", value="20")], []
        )
        assert engine.current_snapshot.visible_rows == 2

        # Edit visible row 0 (pid 1: A=20 -> 50) while Row 0 is hidden
        engine.set_cells([(0, "c0", 50)])
        assert _cell(engine, 0, "c0") == 50

        # Remove filter -> Row 0 becomes visible again and must reflect A2=50 automatically!
        engine.apply_filters_and_sort([], [])
        assert engine.current_snapshot.visible_rows == 3
        assert _cell(engine, 0, "c1") == 100
        assert _cell(engine, 0, "c2") == 105
        assert _cell(engine, 2, "c1") == 90

        # Single Undo restores filtered state atomically (including pre-recalc values)
        engine.undo()
        assert engine.current_snapshot.visible_rows == 2
        assert bool(engine.current_snapshot.active_filters)

        # Redo restores unfiltered view + recalculated values
        engine.redo()
        assert engine.current_snapshot.visible_rows == 3
        assert _cell(engine, 0, "c1") == 100
        assert _cell(engine, 0, "c2") == 105

        # Undo back to filtered state, tighten AUTO_RECALC_CELL_LIMIT to 1 ->
        # filter removal defers to F9 without blocking, then F9 finishes cleanly!
        engine.undo()
        monkeypatch.setattr(_formula_recalc, "AUTO_RECALC_CELL_LIMIT", 1)
        engine.apply_filters_and_sort([], [])
        assert engine.current_snapshot.visible_rows == 3
        assert _cell(engine, 0, "c1") == 40  # deferred due to limit
        _rc, _chg, _cyc, limit_exceeded = engine.get_last_recalc_summary()
        assert limit_exceeded is True

        engine.recalculate_formulas()
        assert _cell(engine, 0, "c1") == 100
        assert _cell(engine, 0, "c2") == 105
        assert _cell(engine, 2, "c1") == 90


def test_filtered_partial_relaxation_and_structural_delete_recalc(tmp_path: Path) -> None:
    """Partial filter change keeps stale state for hidden rows; row delete sets all_dirty."""
    with _load_csv_engine(tmp_path, "A;B\n10;0\n20;0\n30;0\n") as engine:
        # Row 0 (A=10): =SUM(A:A) -> 60; Row 1 (A=20): =SUM(A:A) -> 60
        engine.set_cells([(0, "c1", "=SUM(A:A)"), (1, "c1", "=SUM(A:A)")])
        assert _cell(engine, 0, "c1") == 60
        assert _cell(engine, 1, "c1") == 60

        # Filter A >= 30 -> hides both Row 0 and Row 1
        engine.apply_filters_and_sort(
            [FilterCondition(col_id="c0", op="gte", value="30")], []
        )
        engine.set_cells([(0, "c0", 100)])  # Row 2: 30 -> 100

        # Relax to A >= 20 -> Row 1 becomes visible (100+20=120), Row 0 still hidden
        engine.apply_filters_and_sort(
            [FilterCondition(col_id="c0", op="gte", value="20")], []
        )
        assert _cell(engine, 0, "c1") == 120

        # Remove filter completely -> Row 0 becomes visible too (10+20+100=130), Row 1 = 130
        engine.apply_filters_and_sort([], [])
        assert _cell(engine, 0, "c1") == 130
        assert _cell(engine, 1, "c1") == 130

        # Structural mutation while filtered: hide Row 0, delete Row 2 (A=100), unfilter -> 30
        engine.apply_filters_and_sort(
            [FilterCondition(col_id="c0", op="gte", value="20")], []
        )
        engine.delete_visual_rows([slice(1, 2)])  # deletes A=100
        engine.apply_filters_and_sort([], [])
        assert engine.current_snapshot.visible_rows == 2
        assert _cell(engine, 0, "c1") == 30
        assert _cell(engine, 1, "c1") == 30


def test_zero_overhead_filter_removal_without_formulas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When cur_formulas is empty, filtered edits + filter removal never call stale recalc."""
    calls = 0

    def _spy(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return _formula_recalc.recalculate_stale_after_filter_change(*args, **kwargs)

    monkeypatch.setattr(_formula_recalc, "recalculate_stale_after_filter_change", _spy)

    with _load_csv_engine(tmp_path, "A;B\n10;1\n20;2\n30;3\n") as engine:
        engine.apply_filters_and_sort(
            [FilterCondition(col_id="c0", op="gte", value="20")], []
        )
        engine.set_cells([(0, "c0", 25)])
        engine.apply_filters_and_sort([], [])
        assert calls == 0
        assert _cell(engine, 1, "c0") == 25


def test_multiple_independent_cycles_bulk_edit_and_range_cycle(tmp_path: Path) -> None:
    """Multiple simultaneous cycles (bulk edit) and range/column cycles mark #CIRC! cleanly."""
    with _load_csv_engine(
        tmp_path, "A;B;C;D\n1;2;3;4\n5;6;7;8\n9;10;11;12\n"
    ) as engine:
        # Create two independent cycles (2-node on row 0, 3-node on row 1) + valid formula +
        # downstream IFERROR in a single bulk set_cells call.
        engine.set_cells(
            [
                (0, "c0", "=B1+1"),
                (0, "c1", "=A1+1"),
                (1, "c0", "=B2"),
                (1, "c1", "=C2"),
                (1, "c2", "=A2"),
                (0, "c3", "=5*7"),
                (1, "c3", "=IFERROR(A1; 123)"),
            ]
        )
        assert _cell(engine, 0, "c0") == ERR_CIRC
        assert _cell(engine, 0, "c1") == ERR_CIRC
        assert _cell(engine, 1, "c0") == ERR_CIRC
        assert _cell(engine, 1, "c1") == ERR_CIRC
        assert _cell(engine, 1, "c2") == ERR_CIRC
        assert _cell(engine, 0, "c3") == 35
        assert _cell(engine, 1, "c3") == 123
        _rc, _chg, cyc_count, _lim = engine.get_last_recalc_summary()
        assert cyc_count == 5

    # Range cycle: A1 = =SUM(B1:B3) & B2 = =A1+1, plus whole-column cycle C1 = =SUM(D:D) & D2 = =C1
    with _load_csv_engine(
        tmp_path, "A;B;C;D\n0;10;0;1\n0;20;0;2\n0;30;0;3\n"
    ) as engine:
        engine.set_cells([(0, "c0", "=SUM(B1:B3)"), (0, "c2", "=SUM(D:D)")])
        assert _cell(engine, 0, "c0") == 60
        assert _cell(engine, 0, "c2") == 6

        engine.set_cells([(1, "c1", "=A1+1"), (1, "c3", "=C1+1")])
        assert _cell(engine, 0, "c0") == ERR_CIRC
        assert _cell(engine, 1, "c1") == ERR_CIRC
        assert _cell(engine, 0, "c2") == ERR_CIRC
        assert _cell(engine, 1, "c3") == ERR_CIRC
        assert engine.get_cell_formula_error(0, "c0") is not None
        assert engine.get_cell_formula_error(1, "c1") is not None

        # Break range cycle -> A1 recovers cleanly
        engine.set_cells([(1, "c1", 25)])
        assert _cell(engine, 0, "c0") == 65
        assert engine.get_cell_formula_error(0, "c0") is None


def test_long_dependency_chain_no_recursion_error(tmp_path: Path) -> None:
    """Iterative Tarjan + reactive recalc handle >= 1,000-node chains without RecursionError."""
    n = 1_100
    # 1. Direct iterative Tarjan check on a 3,000-node chain (>> sys.getrecursionlimit())
    chain_nodes = [(0, r) for r in range(3_000)]
    chain_deps = {(0, r): [(0, r - 1)] for r in range(1, 3_000)}
    chain_deps[(0, 0)] = []
    sccs = _formula_recalc._tarjan_scc_eval_order(chain_nodes, chain_deps)
    assert len(sccs) == 3_000
    assert sccs[0] == [(0, 0)]
    assert sccs[-1] == [(0, 2_999)]

    # 2. End-to-end CsvEngine chain of 1,100 formulas: B1 = =A1+1, B{r+1} = =B{r}+1
    rows = "\n".join("1;0" if r == 0 else "0;0" for r in range(n))
    with _load_csv_engine(tmp_path, f"A;B\n{rows}\n") as engine:
        edits: list[tuple[int, str, Any]] = [(0, "c1", "=A1+1")]
        edits.extend((r, "c1", f"=B{r}+1") for r in range(1, n))
        engine.set_cells(edits)
        assert _cell(engine, 0, "c1") == 2
        assert _cell(engine, n - 1, "c1") == n + 1

        # Trigger reactive recalculation across all 1,100 nodes via A1 edit
        engine.set_cells([(0, "c0", 10)])
        assert _cell(engine, 0, "c1") == 11
        assert _cell(engine, n - 1, "c1") == n + 10


def test_f9_scale_10k_formulas_caps_updated_cells(tmp_path: Path) -> None:
    """F9 over 10,000 formulas recalculates all values while capping `updated_cells` RAM."""
    n = 10_000
    rows = "\n".join(f"{r};0" for r in range(n))
    with _load_csv_engine(tmp_path, f"A;B\n{rows}\n") as engine:
        # Populate 10,000 formulas referencing $A$1 (=$A$1*2) via fill_selection
        engine.fill_selection(slice(0, n), ["c1"], "=$A$1*2")
        assert engine.active_formula_count() == n

        # Edit A1 -> exceeds AUTO_RECALC_CELL_LIMIT (2,000), so F9 performs full recalc
        engine.set_cells([(0, "c0", 7)])
        _rc, _chg, _cyc, limit_exceeded = engine.get_last_recalc_summary()
        assert limit_exceeded is True

        snap = engine.recalculate_formulas()
        rc_count, chg_count, cyc_count, f9_limit = engine.get_last_recalc_summary()
        assert rc_count == n
        assert chg_count == n
        assert cyc_count == 0
        assert f9_limit is False
        assert _cell(engine, 0, "c1") == 14
        assert _cell(engine, n - 1, "c1") == 14

        updates = engine.get_recalc_updates_for_snapshot(snap)
        assert len(updates) == _formula_recalc.MAX_RECALC_UPDATED_CELLS
        assert len(updates) < n


# ---------------------------------------------------------------------------
# 11. Headless Architecture Guard (No PySide6 in engine/_formula_recalc.py)
# ---------------------------------------------------------------------------


def test_formula_recalc_module_has_no_pyside6_import() -> None:
    mod_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "csv_editor"
        / "engine"
        / "_formula_recalc.py"
    )
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("PySide6", "PyQt"))
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("PySide6", "PyQt"))
