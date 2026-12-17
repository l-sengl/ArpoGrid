"""Regression tests for Phase 34f: Formula fixes, NUL fast-import diagnostics & page_failed."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from PySide6.QtWidgets import QMessageBox

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.formulas import (
    FormulaCompiler,
    eval_batch_polars_expr,
    evaluate_calc_formula,
)
from csv_editor.engine.importer import import_csv_to_ipc
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD,
    CsvImportConfig,
    ImportDiagnostics,
)
from csv_editor.i18n import get_language, set_language
from csv_editor.ui.main_window import MainWindow
from csv_editor.ui.table_model import VirtualCsvTableModel
from csv_editor.ui.workers import DebouncedPageFetcher


def test_countif_dynamic_criteria_past_row_512(tmp_path: Path) -> None:
    """=COUNTIF($A:$A; B513) with B513='>100' must evaluate accurately past row 512."""
    csv_path = tmp_path / "dyn_crit.csv"
    lines = ["num;crit"]
    # 600 rows: values 1..600 -> exactly 500 values > 100
    for i in range(1, 601):
        crit = ">100" if i == 513 else ("<=10" if i == 550 else str(i))
        lines.append(f"{i};{crit}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        ov = engine._get_overlay_for(snap)
        ts = engine._temp_store

        # Scalar check on row 513 (0-based visual row 512)
        assert evaluate_calc_formula("=COUNTIF($A:$A; B513)", snap, ov, ts) == 500

        # Column-wide expression must NOT silently mis-hash row 513 as literal text ">100"
        snap2 = engine.apply_expression_column(
            target_col_name="cnt",
            overwrite_col_id=None,
            expr_text="=COUNTIF($A:$A; B1)",
            mode="calc",
            only_visible=False,
        )
        cnt_cid = snap2.columns[-1].col_id
        assert engine.fetch_page(512, 1)[cnt_cid] == [500]
        assert engine.fetch_page(549, 1)[cnt_cid] == [10]
        assert engine.fetch_page(0, 1)[cnt_cid] == [1]


def test_roundup_rounddown_boundary_values_exact_scalar_vector_parity(tmp_path: Path) -> None:
    """ROUNDUP/ROUNDDOWN match exact Decimal scalar semantics on tight boundary floats."""
    csv_path = tmp_path / "bounds.csv"
    vals = [
        "1.0000000000001",
        "0.9999999999999",
        "-1.0000000000001",
        "-0.9999999999999",
        "1.1400000000001",
        "1.1499999999999",
        "1.15",
        "1.14",
        "120.000000000001",
        "129.999999999999",
        "0",
    ]
    csv_path.write_text("x\n" + "\n".join(vals) + "\n", encoding="utf-8")

    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        ov = engine._get_overlay_for(snap)
        compiler = FormulaCompiler(snap, ov, engine._temp_store)
        col_map = {c.col_id: c for c in snap.columns}
        pids = list(range(snap.visible_rows))

        formulas = [
            "=ROUNDUP(A1; 0)",
            "=ROUNDDOWN(A1; 0)",
            "=ROUNDUP(A1; 2)",
            "=ROUNDDOWN(A1; 2)",
            "=ROUNDUP(A1; -1)",
            "=ROUNDDOWN(A1; -1)",
        ]
        results: dict[str, list[object]] = {}
        for f in formulas:
            compiled = compiler.try_compile(f, source_row=0)
            assert compiled is not None
            ref_cols = tuple(col_map[cid] for cid in compiled.referenced_col_ids)
            vec = eval_batch_polars_expr(
                compiled.expr,
                ref_cols,
                pids,
                ov,
                engine._temp_store,
                err_expr=compiled.err_expr,
                normalize_int=compiled.normalize_int,
            )
            scalar = [
                evaluate_calc_formula(f, snap, ov, engine._temp_store, row_shift=r)
                for r in range(snap.visible_rows)
            ]
            assert vec == scalar, f"Mismatch for {f}: vec={vec} != scalar={scalar}"
            results[f] = vec

        # Explicit acceptance criteria assertions
        assert results["=ROUNDUP(A1; 0)"][0] == 2
        assert results["=ROUNDDOWN(A1; 0)"][1] == 0
        assert results["=ROUNDUP(A1; 0)"][2] == -2
        assert results["=ROUNDDOWN(A1; 0)"][3] == 0
        assert results["=ROUNDUP(A1; 2)"][4] == 1.15
        assert results["=ROUNDDOWN(A1; 2)"][5] == 1.14
        assert results["=ROUNDUP(A1; 2)"][6] == 1.15
        assert results["=ROUNDDOWN(A1; 2)"][6] == 1.15
        assert results["=ROUNDUP(A1; -1)"][8] == 130
        assert results["=ROUNDDOWN(A1; -1)"][9] == 120


def test_weeknum_vs_isoweeknum_scalar_and_vectorized(tmp_path: Path) -> None:
    """WEEKNUM/KALENDERWOCHE (with mode) is distinct from ISOWEEKNUM/ISOKALENDERWOCHE."""
    csv_path = tmp_path / "weeks.csv"
    csv_path.write_text(
        "d\n2022-01-01\n2022-01-02\n2022-01-03\n2024-01-01\n",
        encoding="utf-8",
    )

    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        ov = engine._get_overlay_for(snap)
        compiler = FormulaCompiler(snap, ov, engine._temp_store)
        col_map = {c.col_id: c for c in snap.columns}
        pids = list(range(snap.visible_rows))

        formulas = [
            "=KALENDERWOCHE(A1)",
            "=WEEKNUM(A1)",
            "=KALENDERWOCHE(A1; 2)",
            "=KALENDERWOCHE(A1; 21)",
            "=ISOKALENDERWOCHE(A1)",
            "=ISOWEEKNUM(A1)",
        ]
        results: dict[str, list[object]] = {}
        for f in formulas:
            compiled = compiler.try_compile(f, source_row=0)
            assert compiled is not None
            ref_cols = tuple(col_map[cid] for cid in compiled.referenced_col_ids)
            vec = eval_batch_polars_expr(
                compiled.expr,
                ref_cols,
                pids,
                ov,
                engine._temp_store,
                err_expr=compiled.err_expr,
                normalize_int=compiled.normalize_int,
            )
            scalar = [
                evaluate_calc_formula(f, snap, ov, engine._temp_store, row_shift=r)
                for r in range(snap.visible_rows)
            ]
            assert vec == scalar, f"Mismatch for {f}: vec={vec} != scalar={scalar}"
            results[f] = vec

        # 2022-01-01 (Sat): WEEKNUM=1, WEEKNUM(2)=1, WEEKNUM(21)=52, ISOWEEKNUM=52
        # 2022-01-02 (Sun): WEEKNUM(1)=2, WEEKNUM(2)=1, WEEKNUM(21)=52
        # 2022-01-03 (Mon): WEEKNUM(1)=2, WEEKNUM(2)=2, WEEKNUM(21)=1
        assert results["=KALENDERWOCHE(A1)"] == [1, 2, 2, 1]
        assert results["=WEEKNUM(A1)"] == [1, 2, 2, 1]
        assert results["=KALENDERWOCHE(A1; 2)"] == [1, 1, 2, 1]
        assert results["=KALENDERWOCHE(A1; 21)"] == [52, 52, 1, 1]
        assert results["=ISOKALENDERWOCHE(A1)"] == [52, 52, 1, 1]
        assert results["=ISOWEEKNUM(A1)"] == [52, 52, 1, 1]

        # Acceptance criteria literal expressions
        ts = engine._temp_store
        assert evaluate_calc_formula("=KALENDERWOCHE(DATUM(2022;1;1))", snap, ov, ts) == 1
        assert evaluate_calc_formula("=KALENDERWOCHE(DATUM(2022;1;1); 21)", snap, ov, ts) == 52
        assert evaluate_calc_formula("=ISOKALENDERWOCHE(DATUM(2022;1;1))", snap, ov, ts) == 52
        assert evaluate_calc_formula("=WEEKNUM(A1; 99)", snap, ov, ts) == "#NUM!"


@pytest.mark.parametrize("memory_mode", ["auto", "eco"])
def test_fast_import_detects_and_replaces_nul_bytes_after_64kb(
    tmp_path: Path, memory_mode: str
) -> None:
    """Valid UTF-8 CSV with NUL bytes past 64 KB replaces NULs and counts nul_byte_count."""
    csv_path = tmp_path / f"late_nul_{memory_mode}.csv"
    with open(csv_path, "wb") as fh:
        fh.write(b"id;text\n")
        # > 70 KB of clean ASCII so Gang-1 fast import is selected
        for i in range(2500):
            fh.write(f"{i};clean_ascii_payload_padding_0123456789\n".encode("ascii"))
        fh.write(b"2500;has_\x00_two_\x00_nuls\n")
        fh.write(b"2501;one_\x00_more\n")

    with CsvEngine(memory_mode=memory_mode) as engine:  # type: ignore[arg-type]
        snap = engine.load_csv(CsvImportConfig(path=csv_path, encoding="utf-8", delimiter=";"))
        diag = engine.last_import_diagnostics
        assert diag.nul_byte_count == 3
        assert diag.has_nul_bytes is True
        assert diag.has_integrity_warnings is True
        assert diag.decoding_error_count == 0
        c1 = snap.columns[1].col_id
        assert engine.fetch_page(2500, 2)[c1] == [
            "has_\ufffd_two_\ufffd_nuls",
            "one_\ufffd_more",
        ]


def test_main_window_shows_standalone_nul_byte_warning(qtbot, tmp_path: Path) -> None:
    """A valid UTF-8 CSV containing only NUL bytes triggers the UI integrity warning on its own."""
    nul_csv = tmp_path / "only_nuls.csv"
    nul_csv.write_bytes(b"a;b\n1;he\x00llo\n")

    orig_lang = get_language()
    try:
        set_language("de")
        win = MainWindow()
        qtbot.addWidget(win)

        shown_texts: list[str] = []

        def _fake_exec(self_box: QMessageBox) -> int:
            shown_texts.append(self_box.text())
            return int(QMessageBox.StandardButton.Ok)

        with patch.object(QMessageBox, "exec", _fake_exec):
            win.load_csv_config(CsvImportConfig(path=nul_csv, encoding="utf-8", delimiter=";"))
            qtbot.waitUntil(lambda: len(shown_texts) == 1, timeout=5000)

        assert "NUL-Bytes" in shown_texts[0]
    finally:
        set_language(orig_lang)


def test_fast_import_detects_suspicious_multiline_past_64kb(tmp_path: Path) -> None:
    """Gang-1 fast import detects >100-newline cells occurring after the 64 KB prefix."""
    csv_path = tmp_path / "late_multiline.csv"
    big_cell = "\n".join(f"L{i}" for i in range(SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD + 10))
    with open(csv_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("id;text\n")
        for i in range(2500):
            fh.write(f"{i};clean_ascii_payload_padding_0123456789\n")
        fh.write(f'2500;"{big_cell}"\n')

    with CsvEngine(memory_mode="auto") as engine:
        engine.load_csv(CsvImportConfig(path=csv_path, encoding="utf-8", delimiter=";"))
        assert engine.last_import_diagnostics.suspicious_multiline_cell_count == 1
        assert engine.last_import_diagnostics.has_quote_anomalies is True


def test_page_fetch_failure_signals_active_generation_and_ignores_stale(
    qtbot, tmp_path: Path
) -> None:
    """Real I/O errors on active generation emit page_failed; stale generations stay silent."""
    csv_path = tmp_path / "small.csv"
    csv_path.write_text("a;b\n1;2\n3;4\n", encoding="utf-8")

    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))

        # 1. Active generation emits page_failed on fetcher AND page_fetch_failed on model
        model = VirtualCsvTableModel(engine, page_size=16, debounce_ms=0)
        model_errors: list[tuple[int, str]] = []
        model.page_fetch_failed.connect(lambda p, err: model_errors.append((p, err)))

        with patch.object(
            engine, "fetch_page_with_formulas", side_effect=OSError("disk read failed")
        ):
            model.set_snapshot(snap)
            qtbot.waitUntil(lambda: len(model_errors) == 1, timeout=3000)

        assert model_errors[0][0] == 0
        assert "disk read failed" in model_errors[0][1]

        # 2. Stale generation error is silently ignored
        fetcher = DebouncedPageFetcher(engine, page_size=16, debounce_ms=0)
        fetcher.set_generation(10)
        stale_errors: list[tuple[int, int, str]] = []
        fetcher.page_failed.connect(lambda g, p, e: stale_errors.append((g, p, e)))
        fetcher._on_failed(generation=9, page_idx=0, error="old snapshot closed")
        assert stale_errors == []

        # 3. MainWindow wires page_fetch_failed to statusBar
        win = MainWindow()
        qtbot.addWidget(win)
        win._model.page_fetch_failed.emit(2, "storage corrupted")
        assert "storage corrupted" in win.statusBar().currentMessage()


@pytest.mark.parametrize("col_type", ["number", "integer", "float"])
def test_fast_import_numeric_override_sanitizes_and_counts_nul_bytes(
    tmp_path: Path, col_type: str
) -> None:
    """Gang-1 numeric override columns must sanitize and count NUL bytes in unparsable overlays."""
    csv_path = tmp_path / f"num_override_nul_{col_type}.csv"
    with open(csv_path, "wb") as fh:
        fh.write(b"label;amount\n")
        # > 70 KB of clean ASCII so Gang-1 fast import is selected
        for i in range(2500):
            fh.write(f"row_padding_01234567890123456789_{i};{i}\n".encode("ascii"))
        fh.write(b"bad_row_1;12\x003\n")
        fh.write(b"bad_row_2;\x00\n")

    with CsvEngine(memory_mode="auto") as engine:
        snap = engine.load_csv(
            CsvImportConfig(
                path=csv_path,
                encoding="utf-8",
                delimiter=";",
                column_types={1: col_type},  # type: ignore[dict-item]
            )
        )
        diag = engine.last_import_diagnostics
        assert diag.nul_byte_count == 2
        assert diag.has_nul_bytes is True
        assert diag.has_integrity_warnings is True
        c1 = snap.columns[1].col_id
        vals = engine.fetch_page(2500, 2)[c1]
        assert vals == ["12\ufffd3", "\ufffd"]
        assert all("\x00" not in str(v) for v in vals)


def test_fast_import_numeric_override_widening_does_not_double_count_nuls(
    tmp_path: Path,
) -> None:
    """Widening a numeric-override column to text must count each NUL byte exactly once."""
    csv_path = tmp_path / "num_override_widen_nul.csv"
    with open(csv_path, "wb") as fh:
        fh.write(b"label;amount\n")
        for i in range(2500):
            fh.write(f"row_padding_01234567890123456789_{i};{i}\n".encode("ascii"))
        # Batch 1 triggers widening (limit=1) with 2 NULs; subsequent batch adds 1 more NUL
        fh.write(b"bad_1;a\x00b\n")
        fh.write(b"bad_2;c\x00d\n")
        for i in range(600):
            fh.write(f"more_rows_{i};{i}\n".encode("ascii"))
        fh.write(b"bad_3;e\x00f\n")

    cfg = CsvImportConfig(
        path=csv_path,
        encoding="utf-8",
        delimiter=";",
        column_types={1: "number"},
    )
    diags: list[ImportDiagnostics] = []
    with TempStore(memory_mode="auto") as ts:
        snap = import_csv_to_ipc(
            cfg,
            ts,
            batch_size=2502,
            unparsable_overlay_limit=1,
            diagnostics_out=diags,
        )
        assert len(diags) == 1
        assert diags[0].nul_byte_count == 3
        assert snap.total_rows == 3103


def test_fast_import_sanitizes_and_counts_header_and_skipped_row_nuls_past_64kb(
    tmp_path: Path,
) -> None:
    """NUL bytes in skipped rows or headers past 64 KB are sanitized and counted cleanly."""
    csv_path = tmp_path / "header_nul_past_64kb.csv"
    with open(csv_path, "wb") as fh:
        # 2000 skipped metadata lines (> 70 KB clean ASCII), last skipped line has 1 NUL
        for i in range(1999):
            fh.write(f"# metadata_comment_padding_0123456789012345_{i}\n".encode("ascii"))
        fh.write(b"# skipped_with_\x00_nul\n")
        # Header line has 1 NUL
        fh.write(b"id;val_\x00_col\n")
        # Clean data rows
        fh.write(b"1;alpha\n")
        fh.write(b"2;beta\n")

    with CsvEngine(memory_mode="auto") as engine:
        snap = engine.load_csv(
            CsvImportConfig(
                path=csv_path,
                encoding="utf-8",
                delimiter=";",
                has_header=True,
                skip_rows=2000,
            )
        )
        diag = engine.last_import_diagnostics
        assert snap.columns[1].name == "val_\ufffd_col"
        assert "\x00" not in snap.columns[1].name
        assert diag.nul_byte_count == 2
        assert diag.has_nul_bytes is True
        assert diag.has_integrity_warnings is True
        assert snap.total_rows == 2


def test_fast_import_no_header_with_skip_rows_does_not_double_count_first_data_row_nuls(
    tmp_path: Path,
) -> None:
    """When has_header=False and skip_rows>0, NULs in data row 0 are counted exactly once."""
    csv_path = tmp_path / "no_header_skip_nul.csv"
    with open(csv_path, "wb") as fh:
        for i in range(2000):
            fh.write(f"# metadata_comment_padding_0123456789012345_{i}\n".encode("ascii"))
        fh.write(b"1;first_\x00_data_row\n")
        fh.write(b"2;second_row\n")

    with CsvEngine(memory_mode="auto") as engine:
        snap = engine.load_csv(
            CsvImportConfig(
                path=csv_path,
                encoding="utf-8",
                delimiter=";",
                has_header=False,
                skip_rows=2000,
            )
        )
        diag = engine.last_import_diagnostics
        assert diag.nul_byte_count == 1
        c1 = snap.columns[1].col_id
        assert engine.fetch_page(0, 2)[c1] == ["first_\ufffd_data_row", "second_row"]
