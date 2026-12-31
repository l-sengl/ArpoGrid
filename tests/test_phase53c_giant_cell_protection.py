"""Phase 53c tests: Options A (display truncation + async full-value UI), C (diagnostics),
D (C-byte parity pre-scan, Gang-2 streaming guard, Sort/Export pre-flight), and E (opt-in
truncation + Undo + warning/recovery dialog).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtWidgets import QApplication, QLineEdit

from csv_editor.engine import _giant_cell_guards, importer
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import (
    DISPLAY_TRUNCATION_CHARS,
    OVERSIZED_CELL_DIAGNOSTIC_CHARS,
    CancelToken,
    CsvExportConfig,
    CsvImportConfig,
    ImportDiagnostics,
    InsufficientMemoryError,
    RowMemoryLimitError,
    SortSpec,
)
from csv_editor.ui._text_safety import MAX_EDITOR_TEXT_LENGTH
from csv_editor.ui.main_window import MainWindow


def _write_csv(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Option C: Oversized-Cell Diagnostics (> 65,535 chars) in Gang 1 & Gang 2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("encoding", ["utf-8", "ascii"])
@pytest.mark.parametrize("memory_mode", ["eco", "auto"])
def test_option_c_oversized_cell_diagnostics_boundary(
    tmp_path: Path, encoding: str, memory_mode: Any
) -> None:
    """Exactly 65,535 chars -> not oversized; 65,536 chars -> counted in ImportDiagnostics."""
    exact_limit = "A" * OVERSIZED_CELL_DIAGNOSTIC_CHARS
    over_limit = "B" * (OVERSIZED_CELL_DIAGNOSTIC_CHARS + 1)
    csv_path = _write_csv(
        tmp_path / f"diag_{encoding}_{memory_mode}.csv",
        [
            "id;txt",
            f"1;{exact_limit}",
            f"2;{over_limit}",
            "3;short",
        ],
    )
    with CsvEngine(
        temp_root=tmp_path / f"tmp_{encoding}_{memory_mode}", memory_mode=memory_mode
    ) as eng:
        snap = eng.load_csv(
            CsvImportConfig(path=csv_path, delimiter=";", encoding=encoding, all_as_text=True)
        )
        assert snap.total_rows == 3
        diag = eng.last_import_diagnostics
        assert diag.has_oversized_cells is True
        assert diag.oversized_cell_count == 1
        assert diag.max_cell_chars == OVERSIZED_CELL_DIAGNOSTIC_CHARS + 1
        assert diag.max_row_bytes >= OVERSIZED_CELL_DIAGNOSTIC_CHARS + 1
        assert diag.truncated_cell_count == 0


def test_option_c_no_false_positive_at_exact_65535(tmp_path: Path) -> None:
    exact_limit = "X" * OVERSIZED_CELL_DIAGNOSTIC_CHARS
    csv_path = _write_csv(tmp_path / "exact.csv", ["id;txt", f"1;{exact_limit}"])
    with CsvEngine(temp_root=tmp_path / "tmp", memory_mode="auto") as eng:
        eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        diag = eng.last_import_diagnostics
        assert diag.has_oversized_cells is False
        assert diag.oversized_cell_count == 0
        assert diag.max_cell_chars == OVERSIZED_CELL_DIAGNOSTIC_CHARS


# ---------------------------------------------------------------------------
# Option D: C-Byte Quote Parity Pre-Scan, Gang-2 Guard, Sort/Export Pre-Flight
# ---------------------------------------------------------------------------


def test_option_d_prescan_zero_false_positives_on_valid_quoted_csv(tmp_path: Path) -> None:
    """Valid RFC-4180 CSV spanning multiple 4-MiB chunks with quoted cells passes pre-scan."""
    p = tmp_path / "valid_quoted_10mb.csv"
    row_line = b'"123456";"Kunde ""Alpha"" GmbH";"Beschreibung mit ; Semikolon und Text"\n'
    target_bytes = 9 * 1024 * 1024
    with open(p, "wb") as fh:
        fh.write(b'"id";"kunde";"text"\n')
        written = 0
        block = row_line * 1024
        while written < target_bytes:
            fh.write(block)
            written += len(block)

    safe, reason = _giant_cell_guards.prescan_utf8_quote_safety(
        p, '"', p.stat().st_size, min_file_bytes=0
    )
    assert safe is True
    assert reason is None


def test_option_d_prescan_detects_odd_quote_and_open_span_and_giant_line(tmp_path: Path) -> None:
    # 1. Odd quote count deep inside file (> 4 MiB)
    p_odd = tmp_path / "odd_quote.csv"
    normal = (b"1;Kunde_A;OK;Standard\n") * 200_000  # ~4.4 MiB
    with open(p_odd, "wb") as fh:
        fh.write(b"id;kunde;status;note\n")
        fh.write(normal)
        fh.write(b'2;"UNCLOSED_QUOTE;OK;tail\n')
        fh.write(normal[:100_000])
    safe, reason = _giant_cell_guards.prescan_utf8_quote_safety(
        p_odd, '"', p_odd.stat().st_size, min_file_bytes=0
    )
    assert safe is False
    assert reason in ("odd_quote_count", "open_quote_span_4mb")

    # 2. Even quote count (two broken quotes > 5 MiB apart over unquoted rows) -> open span
    p_span = tmp_path / "two_broken_quotes.csv"
    with open(p_span, "wb") as fh:
        fh.write(b"id;kunde;status;note\n")
        fh.write(b'1;"OPEN_START;OK;a\n')
        fh.write(b"2;plain_row_without_quotes;OK;b\n" * 200_000)  # ~6.4 MiB without any '"'
        fh.write(b'3;"SECOND_BROKEN;OK;c\n')
    safe2, reason2 = _giant_cell_guards.prescan_utf8_quote_safety(
        p_span, '"', p_span.stat().st_size, min_file_bytes=0
    )
    assert safe2 is False
    assert reason2 == "open_quote_span_4mb"

    # 3. Single > 4 MiB line with no newlines -> giant_line_4mb
    p_line = tmp_path / "giant_line.csv"
    with open(p_line, "wb") as fh:
        fh.write(b"id;payload\n1;")
        fh.write(b"Z" * (5 * 1024 * 1024))
        fh.write(b"\n")
    safe3, reason3 = _giant_cell_guards.prescan_utf8_quote_safety(
        p_line, '"', p_line.stat().st_size, min_file_bytes=0
    )
    assert safe3 is False
    assert reason3 == "giant_line_4mb"


def test_option_d_gang2_streaming_byte_guard_aborts_unclosed_quote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gang-2 streaming byte guard stops unclosed-quote accumulation via RowMemoryLimitError."""
    csv_path = tmp_path / "unclosed_guard.csv"
    with open(csv_path, "wb") as fh:
        fh.write(b"id;text\n")
        fh.write(b'1;"UNCLOSED_QUOTE_START\n')
        for i in range(2, 5000):
            fh.write(f"{i};{'X' * 500}\n".encode("ascii"))

    # Lower dynamic Gang-2 record limit to 256 KiB for a fast deterministic unit test
    monkeypatch.setattr(importer, "compute_gang2_record_char_limit", lambda: 256 * 1024)

    with CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco") as eng:
        with pytest.raises(RowMemoryLimitError) as exc_info:
            eng.load_csv(
                CsvImportConfig(
                    path=csv_path, delimiter=";", encoding="ascii", all_as_text=True
                )
            )
    assert exc_info.value.suspected_unclosed_quote is True
    assert exc_info.value.accumulated_bytes > 256 * 1024


def test_option_d_sort_and_export_preflight_ram_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sort & Export Pre-Flight checks raise InsufficientMemoryError when headroom is tight."""
    # Direct unit test of pre-flight thresholds
    with pytest.raises(InsufficientMemoryError) as sort_err:
        _giant_cell_guards.check_operation_memory_preflight(
            "sort", 300 * 1024 * 1024, available_bytes=1024 * 1024 * 1024
        )
    assert sort_err.value.operation == "sort"

    with pytest.raises(InsufficientMemoryError) as exp_err:
        _giant_cell_guards.check_operation_memory_preflight(
            "export", 300 * 1024 * 1024, available_bytes=1024 * 1024 * 1024
        )
    assert exp_err.value.operation == "export"

    # End-to-end check: TempStore tracks max_batch_bytes and triggers pre-flight on Sort & Export
    csv_path = _write_csv(tmp_path / "small.csv", ["id;txt", f"1;{'A' * 200_000}", "2;B"])
    with CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        ipc_paths = [c.ipc_path for c in snap.columns if c.ipc_path is not None]
        tracked_max = eng._temp_store.max_batch_bytes_for_paths(ipc_paths)
        assert tracked_max >= 200_000

        # Simulate tight threshold so pre-flight triggers on this small batch
        monkeypatch.setattr(_giant_cell_guards, "PREFLIGHT_MIN_BATCH_BYTES", 100_000)
        monkeypatch.setattr(
            _giant_cell_guards,
            "available_ram_headroom_bytes",
            lambda _avail=None: 100_000,
        )
        with pytest.raises(InsufficientMemoryError):
            eng.apply_filters_and_sort(
                filters=[], sorts=[SortSpec(col_id=snap.columns[1].col_id)]
            )
        with pytest.raises(InsufficientMemoryError):
            eng.export_csv(CsvExportConfig(path=tmp_path / "out.csv", delimiter=";"))


# ---------------------------------------------------------------------------
# Option E: Opt-in Truncation (max_cell_chars on Import & Bulk Truncate + Undo)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("encoding", ["utf-8", "ascii"])
def test_option_e_import_max_cell_chars_opt_in(tmp_path: Path, encoding: str) -> None:
    """Default import is lossless; explicit max_cell_chars truncates and records count."""
    big = "S" * 100_000 + "_END"
    csv_path = _write_csv(tmp_path / f"trunc_{encoding}.csv", ["id;txt", f"1;{big}", "2;ok"])

    # 1. Default lossless
    with CsvEngine(temp_root=tmp_path / f"tmp_lossless_{encoding}", memory_mode="auto") as eng:
        snap = eng.load_csv(
            CsvImportConfig(path=csv_path, delimiter=";", encoding=encoding, all_as_text=True)
        )
        val = eng.get_cell_value(0, snap.columns[1].col_id)
        assert val == big
        assert eng.last_import_diagnostics.truncated_cell_count == 0
        assert eng.last_import_diagnostics.oversized_cell_count == 1

    # 2. Explicit opt-in max_cell_chars=65_535
    with CsvEngine(temp_root=tmp_path / f"tmp_trunc_{encoding}", memory_mode="auto") as eng:
        snap2 = eng.load_csv(
            CsvImportConfig(
                path=csv_path,
                delimiter=";",
                encoding=encoding,
                all_as_text=True,
                max_cell_chars=OVERSIZED_CELL_DIAGNOSTIC_CHARS,
            )
        )
        val2 = eng.get_cell_value(0, snap2.columns[1].col_id)
        assert val2 == big[:OVERSIZED_CELL_DIAGNOSTIC_CHARS]
        assert eng.last_import_diagnostics.truncated_cell_count == 1
        assert eng.last_import_diagnostics.oversized_cell_count == 0


def test_option_e_engine_truncate_oversized_cells_with_undo_redo(tmp_path: Path) -> None:
    """truncate_oversized_cells truncates base + overlay cells and supports full Undo/Redo."""
    big = "M" * 90_000 + "_TAIL"
    csv_path = _write_csv(
        tmp_path / "bulk_trunc.csv",
        ["id;untouched;payload", f"1;short;{big}", "2;ok;tiny"],
    )
    with CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco") as eng:
        snap0 = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        cid_untouched = snap0.columns[1].col_id
        cid_payload = snap0.columns[2].col_id
        orig_untouched_path = snap0.columns[1].ipc_path

        # Also add a dirty overlay edit exceeding the limit on row 1
        eng.set_cells([(1, cid_payload, "O" * 80_000)])

        snap1, count = eng.truncate_oversized_cells(OVERSIZED_CELL_DIAGNOSTIC_CHARS)
        assert count == 2
        assert snap1.columns[1].ipc_path == orig_untouched_path  # untouched col not rewritten
        assert len(eng.get_cell_value(0, cid_payload)) == OVERSIZED_CELL_DIAGNOSTIC_CHARS
        assert len(eng.get_cell_value(1, cid_payload)) == OVERSIZED_CELL_DIAGNOSTIC_CHARS
        assert eng.get_cell_value(0, cid_untouched) == "short"

        # Undo restores full original values
        eng.undo()
        assert eng.get_cell_value(0, cid_payload) == big
        assert len(eng.get_cell_value(1, cid_payload)) == 80_000

        # Redo re-applies truncation
        eng.redo()
        assert len(eng.get_cell_value(0, cid_payload)) == OVERSIZED_CELL_DIAGNOSTIC_CHARS
        assert len(eng.get_cell_value(1, cid_payload)) == OVERSIZED_CELL_DIAGNOSTIC_CHARS


# ---------------------------------------------------------------------------
# Option A: Display Truncation (4,096 + "…") + Async FormulaBar/Editor/Ctrl+C
# ---------------------------------------------------------------------------


def test_option_a_ui_display_truncation_fast_repaint_and_async_full_value(
    qtbot: Any, tmp_path: Path
) -> None:
    """16-MiB cell renders in < 250 ms with 4,096+'…' preview; Editor/FormulaBar/Ctrl+C async."""
    # Row 0: 50,000 chars (> 4,096 preview, <= 65,536 editable via async load)
    # Row 1: 16 MiB (> 65,536 -> read-only preview in editor/formula bar, full lossless Ctrl+C)
    med_val = "M" * 50_000 + "_MED"
    giant_bytes = 16 * 1024 * 1024
    csv_path = tmp_path / "ui_option_a.csv"
    with open(csv_path, "wb") as fh:
        fh.write(b"id;payload\n")
        fh.write(f"0;{med_val}\n".encode("ascii"))
        fh.write(b"1;GIANT_START:")
        chunk = b"G" * (1024 * 1024)
        rem = giant_bytes - len(b"GIANT_START:") - len(b":GIANT_END")
        while rem >= len(chunk):
            fh.write(chunk)
            rem -= len(chunk)
        if rem > 0:
            fh.write(chunk[:rem])
        fh.write(b":GIANT_END\n")

    with CsvEngine(temp_root=tmp_path / "tmp_ui", memory_mode="eco") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        win = MainWindow(engine=eng, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.resize(1024, 600)
        win.table_model.set_snapshot(snap)
        win.show()
        qtbot.waitUntil(lambda: 0 in win.table_model.cached_page_indices, timeout=10_000)
        QApplication.processEvents()

        model = win.table_model
        view = win.table_view
        idx_med = model.index(0, 1)
        idx_giant = model.index(1, 1)

        # 1. DisplayRole returns 4,096 + "…" (no extra async banner text)
        disp_giant = model.data(idx_giant, Qt.ItemDataRole.DisplayRole)
        assert isinstance(disp_giant, str)
        assert len(disp_giant) == DISPLAY_TRUNCATION_CHARS + 1
        assert disp_giant.startswith("GIANT_START:")
        assert disp_giant.endswith("…")
        assert model.is_cell_truncated(1, 1) is True
        assert model.is_cell_truncated(0, 1) is True
        assert model.is_cell_truncated(0, 0) is False

        # PageCache stayed tiny (no 16-MiB string materialized in UI cache!)
        assert model._cached_bytes < 512 * 1024

        # 2. Viewport repaint of a 16-MiB cell is fast (previously ~24,000 ms!)
        t0 = time.perf_counter()
        view.viewport().repaint()
        QApplication.processEvents()
        paint_ms = (time.perf_counter() - t0) * 1000.0
        assert paint_ms < 500.0, f"Repaint still slow with Option A: {paint_ms:.1f} ms"

        # 3. FormulaBar async full-value load for 50,004-char cell -> becomes editable
        view.setCurrentIndex(idx_med)
        win._on_current_cell_changed(0, 1)
        qtbot.waitUntil(
            lambda: len(win.formula_bar.input_edit.text()) == len(med_val),
            timeout=5000,
        )
        assert win.formula_bar.input_edit.isReadOnly() is False
        assert win.formula_bar.input_edit.text().endswith("_MED")

        # 4. FormulaBar async load for 16-MiB cell -> read-only 65,536-char preview with "…"
        view.setCurrentIndex(idx_giant)
        win._on_current_cell_changed(1, 1)
        qtbot.waitUntil(
            lambda: len(win.formula_bar.input_edit.text()) == MAX_EDITOR_TEXT_LENGTH,
            timeout=5000,
        )
        assert win.formula_bar.input_edit.isReadOnly() is True
        assert win.formula_bar.input_edit.text().endswith("…")

        # 5. Inline Editor async full-value load on 50,004-char cell
        view.setCurrentIndex(idx_med)
        view.edit(idx_med)
        ed = view._delegate.active_editor
        assert isinstance(ed, QLineEdit)
        qtbot.waitUntil(lambda: len(ed.text()) == len(med_val), timeout=5000)
        assert ed.isReadOnly() is False
        view.commit_active_editor()

        # 6. Ctrl+C on 16-MiB cell copies full lossless content asynchronously
        view.setCurrentIndex(idx_giant)
        clipboard = QApplication.clipboard()
        assert clipboard is not None
        clipboard.clear()
        assert view.copy_selection() is True
        qtbot.waitUntil(lambda: len(clipboard.text()) >= giant_bytes, timeout=15_000)
        clip_txt = clipboard.text()
        assert clip_txt.startswith("GIANT_START:")
        assert clip_txt.endswith(":GIANT_END\n")
        assert len(clip_txt) == giant_bytes + 1
        del clip_txt
        clipboard.clear()

        win.close()
        QThreadPool.globalInstance().waitForDone(5000)


def test_option_e_oversized_warning_dialog_actions(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _show_oversized_cells_warning routes 'repair' button cleanly."""
    from PySide6.QtWidgets import QMessageBox

    csv_path = _write_csv(tmp_path / "warn.csv", ["id;txt", "1;ok"])
    cfg = CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
    diag = ImportDiagnostics(
        header_col_count=2,
        max_col_count=2,
        oversized_cell_count=3,
        max_cell_chars=120_000,
    )

    repair_calls: list[Path] = []
    with CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco") as eng:
        win = MainWindow(engine=eng, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        monkeypatch.setattr(
            win,
            "open_jagged_repair_dialog",
            lambda c, open_mode="normal": repair_calls.append(Path(c.path)),
        )

        # Simulate user clicking the "Reparatur öffnen..." button (matched by text, not role order)
        from csv_editor.i18n import t as _t

        repair_label = _t("dialogs.oversized_cells_warning.repair_btn")
        monkeypatch.setattr(QMessageBox, "exec", lambda _self: 0)
        monkeypatch.setattr(
            QMessageBox,
            "clickedButton",
            lambda self_box: next(b for b in self_box.buttons() if b.text() == repair_label),
        )
        win._show_oversized_cells_warning(cfg, diag, open_mode="normal")
        assert repair_calls == [csv_path]

        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


# ---------------------------------------------------------------------------
# Phase 53d Regression Tests (Post-Diff-Audit Bugfix Package)
# ---------------------------------------------------------------------------


def test_53d_leading_equals_text_cell_async_full_load(qtbot: Any, tmp_path: Path) -> None:
    """Critical 53d.1: Long plain text starting with '=' must load full value, never truncate."""
    from PySide6.QtCore import Qt, QThreadPool
    from PySide6.QtWidgets import QLineEdit

    eq_text = "==== BEGIN " + ("X" * 9_980) + " END ===="
    assert len(eq_text) == 10_000
    csv_path = _write_csv(
        tmp_path / "eq_text.csv",
        [
            "id;payload",
            f"1;{eq_text}",
            "2;normal",
        ],
    )
    cfg = CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)

    with CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco") as eng:
        snap = eng.load_csv(cfg)
        # Put a real active cell formula in row 1 whose display output exceeds 4,096 chars
        snap = eng.set_cells([(1, snap.columns[1].col_id, '=REPT("Z", 5000)')])
        win = MainWindow(engine=eng, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.resize(900, 400)
        win.show()

        model = win._model
        view = win._table_view
        model.set_snapshot(snap)
        idx_eq = model.index(0, 1)
        idx_formula = model.index(1, 1)
        qtbot.waitUntil(
            lambda: str(model.data(idx_eq, Qt.ItemDataRole.DisplayRole) or "").endswith("…"),
            timeout=5000,
        )

        # Row 0 is plain text starting with '=' -> NOT an active formula!
        assert model.is_cell_truncated(0, 1) is True
        assert model.has_formula_at(0, 1) is False
        # Row 1 IS an active formula!
        assert model.has_formula_at(1, 1) is True

        # FormulaBar must async-load the FULL 10,000-char text (not stay at 4,097 chars)
        view.setCurrentIndex(idx_eq)
        win._on_current_cell_changed(0, 1)
        qtbot.waitUntil(
            lambda: len(win.formula_bar.input_edit.text()) == len(eq_text),
            timeout=5000,
        )
        assert win.formula_bar.input_edit.text() == eq_text
        assert win.formula_bar.input_edit.isReadOnly() is False

        # Inline editor must also async-load the FULL 10,000-char text
        view.setCurrentIndex(idx_eq)
        view.edit(idx_eq)
        ed = view._delegate.active_editor
        assert isinstance(ed, QLineEdit)
        qtbot.waitUntil(lambda: len(ed.text()) == len(eq_text), timeout=5000)
        assert ed.text() == eq_text
        assert ed.isReadOnly() is False
        # Prefixing & committing proves full 10,000-char text (not 4,096 + "…") was preserved
        ed.setText("UPDATED_" + ed.text())
        view.commit_active_editor()
        assert eng.get_cell_value(0, snap.columns[1].col_id) == "UPDATED_" + eq_text

        # Real formula cell keeps its formula string in FormulaBar without async overwrite
        view.setCurrentIndex(idx_formula)
        win._on_current_cell_changed(1, 1)
        assert win.formula_bar.input_edit.text() == '=REPT("Z", 5000)'

        win.close()
        QThreadPool.globalInstance().waitForDone(5000)


def test_53d_streaming_truncation_recovers_from_row_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """High 53d.2: Re-import with `max_cell_chars` succeeds on stream level after row limit."""
    import csv_editor.engine.importer as imp_mod

    monkeypatch.setattr(imp_mod, "compute_gang2_record_char_limit", lambda: 2_048)

    giant_unquoted = "U" * 10_000
    giant_quoted = "Q" * 5_000 + "\n" + "R" * 5_000
    csv_path = tmp_path / "recover_trunc.csv"
    csv_path.write_text(
        f'id;val\n1;{giant_unquoted}\n2;"{giant_quoted}"\n3;"unclosed_' + ("Z" * 8_000),
        encoding="ascii",
    )

    cfg_fail = CsvImportConfig(
        path=csv_path, delimiter=";", encoding="ascii", all_as_text=True
    )
    with CsvEngine(temp_root=tmp_path / "tmp_fail", memory_mode="eco") as eng:
        with pytest.raises(RowMemoryLimitError):
            eng.load_csv(cfg_fail)

    cfg_recover = CsvImportConfig(
        path=csv_path,
        delimiter=";",
        encoding="ascii",
        all_as_text=True,
        max_cell_chars=500,
    )
    with CsvEngine(temp_root=tmp_path / "tmp_ok", memory_mode="eco") as eng:
        snap = eng.load_csv(cfg_recover)
        assert snap.total_rows == 3
        diag = eng.last_import_diagnostics
        assert diag.truncated_cell_count == 3
        assert diag.unclosed_quote_at_eof is True
        c_val = snap.columns[1].col_id
        assert eng.get_cell_value(0, c_val) == "U" * 500
        assert eng.get_cell_value(1, c_val) == "Q" * 500
        assert eng.get_cell_value(2, c_val) == ("unclosed_" + "Z" * 491)


def test_53d_read_csv_preview_headers_bounded_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """High 53d.3: `read_csv_preview_headers` survives header unclosed quote & giant line."""
    import csv_editor.engine.importer as imp_mod
    from csv_editor.engine.jagged_repair import read_csv_preview_headers

    monkeypatch.setattr(imp_mod, "compute_gang2_record_char_limit", lambda: 1_024)

    # Case 1: unclosed quote in header row swallowing 10,000 chars across lines
    p1 = tmp_path / "bad_header_quote.csv"
    p1.write_text('id;"broken_hdr\n' + ("1;abc\n" * 500), encoding="utf-8")
    cfg1 = CsvImportConfig(path=p1, delimiter=";", encoding="utf-8", all_as_text=True)
    hdrs1 = read_csv_preview_headers(cfg1)
    assert len(hdrs1) == 2
    assert hdrs1[0] == "id"
    assert "broken_hdr" in hdrs1[1]

    # Case 2: single newline-free giant header line
    p2 = tmp_path / "giant_header.csv"
    p2.write_text("col_a;" + ("H" * 12_000), encoding="utf-8")
    cfg2 = CsvImportConfig(path=p2, delimiter=";", encoding="utf-8", all_as_text=True)
    hdrs2 = read_csv_preview_headers(cfg2)
    assert len(hdrs2) == 2
    assert hdrs2[0] == "col_a"
    assert len(hdrs2[1]) <= 4_096


def test_53d_gang2_guard_bounded_readline_and_explicit_eol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """High 53d.4: Bounded readline on newline-free row & record guard on explicit EOL."""
    import csv_editor.engine.importer as imp_mod

    monkeypatch.setattr(imp_mod, "compute_gang2_record_char_limit", lambda: 2_048)

    # 4a: Single newline-free giant line must abort via bounded readline (not full-line read)
    p_no_nl = tmp_path / "no_newline.csv"
    p_no_nl.write_text("a;" + ("X" * 30_000), encoding="ascii")
    read_sizes: list[int] = []
    orig_iter = imp_mod._iter_sanitized_lines

    def _spy_iter(
        text_stream: Any,
        strip_leading_bom: bool,
        cancel: Any,
        stream_stats: Any = None,
        pending_record_state: Any = None,
        record_char_limit: int | None = None,
    ) -> Any:
        orig_rl = text_stream.readline

        class _Proxy:
            def __getattr__(self, name: str) -> Any:
                return getattr(text_stream, name)

            def readline(self, size: int = -1) -> str:
                read_sizes.append(size)
                return orig_rl(size)

        return orig_iter(
            _Proxy(),
            strip_leading_bom,
            cancel,
            stream_stats=stream_stats,
            pending_record_state=pending_record_state,
            record_char_limit=record_char_limit,
        )

    monkeypatch.setattr(imp_mod, "_iter_sanitized_lines", _spy_iter)
    cfg_no_nl = CsvImportConfig(path=p_no_nl, delimiter=";", encoding="ascii", all_as_text=True)
    with CsvEngine(temp_root=tmp_path / "tmp_4a", memory_mode="eco") as eng:
        with pytest.raises(RowMemoryLimitError) as exc_4a:
            eng.load_csv(cfg_no_nl)
        assert exc_4a.value.suspected_unclosed_quote is False
    assert read_sizes and all(0 < sz <= 2_049 for sz in read_sizes)

    # 4b: Explicit EOL (`\r`) enforces record_char_limit on giant line & unclosed quote
    p_cr_line = tmp_path / "cr_giant.csv"
    p_cr_line.write_bytes(("id;val\r1;" + ("A" * 10_000) + "\r").encode("utf-8"))
    cfg_cr = CsvImportConfig(
        path=p_cr_line, delimiter=";", encoding="utf-8", line_terminator="\r", all_as_text=True
    )
    with CsvEngine(temp_root=tmp_path / "tmp_4b1", memory_mode="eco") as eng:
        with pytest.raises(RowMemoryLimitError) as exc_cr1:
            eng.load_csv(cfg_cr)
        assert exc_cr1.value.suspected_unclosed_quote is False

    p_cr_quote = tmp_path / "cr_unclosed.csv"
    p_cr_quote.write_bytes(
        ('id;val\r1;"open' + ("\r2;line_payload_1234567890" * 200)).encode("utf-8")
    )
    cfg_cr_q = CsvImportConfig(
        path=p_cr_quote, delimiter=";", encoding="utf-8", line_terminator="\r", all_as_text=True
    )
    with CsvEngine(temp_root=tmp_path / "tmp_4b2", memory_mode="eco") as eng:
        with pytest.raises(RowMemoryLimitError) as exc_cr2:
            eng.load_csv(cfg_cr_q)
        assert exc_cr2.value.suspected_unclosed_quote is True


def test_53d_formula_bar_and_editor_race_guards_shutdown_and_typing(
    qtbot: Any, tmp_path: Path
) -> None:
    """High 53d.5 + Low 53d.8b: Stale async callbacks, header focus, shutdown, failed, typing."""
    from PySide6.QtCore import QEvent, QModelIndex, Qt, QThreadPool
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QAbstractItemView, QLineEdit

    med_val = "M" * 10_000
    huge_val = "H" * (MAX_EDITOR_TEXT_LENGTH + 5_000)
    csv_path = _write_csv(
        tmp_path / "races.csv",
        ["id;txt", f"1;{med_val}", f"2;{huge_val}", "3;short"],
    )
    cfg = CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)

    with CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco") as eng:
        snap = eng.load_csv(cfg)
        win = MainWindow(engine=eng, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.resize(900, 400)
        win.show()

        model = win._model
        view = win._table_view
        model.set_snapshot(snap)
        idx_med = model.index(0, 1)
        idx_huge = model.index(1, 1)
        qtbot.waitUntil(
            lambda: model.is_cell_truncated(0, 1) and model.is_cell_truncated(1, 1),
            timeout=5000,
        )

        # 5a: Stale FormulaBar callback must NOT write when currentIndex is invalid
        col_id = snap.columns[1].col_id
        view.setCurrentIndex(QModelIndex())
        win._formula_bar.set_cell_context(-1, -1, "")
        win._formula_bar_fetch_seq += 1
        win._formula_bar_fetch_target = (
            0, 1, col_id, 1, None, "", snap, snap.overlay_version, win._ui_doc_generation
        )
        win._on_formula_bar_full_value_loaded(win._formula_bar_fetch_seq, 0, col_id, "STALE")
        assert win.formula_bar.input_edit.text() == ""

        # 5b: Header focus rejects stale callback & _on_header_cell_changed cancels fetch
        view.setCurrentIndex(idx_med)
        win._on_current_cell_changed(0, 1)
        tok_before = win._formula_bar_fetch_cancel
        assert tok_before is not None
        view.focus_header_cell(1)
        win._on_header_cell_changed(1)
        assert tok_before.is_cancelled is True
        # Even a manually re-armed stale callback is ignored while header is focused
        win._formula_bar_fetch_seq += 1
        win._formula_bar_fetch_target = (
            0, 1, col_id, 1, None, "", snap, snap.overlay_version, win._ui_doc_generation
        )
        win._on_formula_bar_full_value_loaded(win._formula_bar_fetch_seq, 0, col_id, "STALE_HDR")
        assert win.formula_bar.input_edit.text() == "txt"
        view.clear_header_focus()

        # 5c: Stale doc generation is rejected
        view.setCurrentIndex(idx_med)
        win._formula_bar.set_cell_context(0, 1, "CURRENT")
        win._formula_bar_fetch_seq += 1
        win._formula_bar_fetch_target = (
            0, 1, col_id, 1, None, "", snap, snap.overlay_version, win._ui_doc_generation - 1
        )
        win._on_formula_bar_full_value_loaded(win._formula_bar_fetch_seq, 0, col_id, "OLD_DOC")
        assert win.formula_bar.input_edit.text() == "CURRENT"

        # 8b: Failed signal reports to status bar (FormulaBar) and keeps editor read-only
        win._formula_bar_fetch_seq += 1
        win._formula_bar_fetch_target = (
            0, 1, col_id, 1, None, "", snap, snap.overlay_version, win._ui_doc_generation
        )
        win._on_formula_bar_full_value_failed(win._formula_bar_fetch_seq, 0, col_id, "boom_fb")
        assert "boom_fb" in win.statusBar().currentMessage()

        # 8b: Direct typing (AnyKeyPressed) on 10,000-char cell preserves typed char
        view.setCurrentIndex(idx_med)
        key_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_X, Qt.KeyboardModifier.NoModifier, "x")
        assert view.edit(idx_med, QAbstractItemView.EditTrigger.AnyKeyPressed, key_ev) is True
        ed = view._delegate.active_editor
        assert isinstance(ed, QLineEdit)
        qtbot.waitUntil(lambda: not ed.isReadOnly(), timeout=5000)
        assert ed.text() == "x"
        view.commit_active_editor()
        assert eng.get_cell_value(0, col_id) == "x"

        # 8b: Direct typing on >MAX_EDITOR_TEXT_LENGTH cell stays read-only (no data loss!)
        view.setCurrentIndex(idx_huge)
        key_ev2 = QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Y, Qt.KeyboardModifier.NoModifier, "y"
        )
        assert view.edit(idx_huge, QAbstractItemView.EditTrigger.AnyKeyPressed, key_ev2) is True
        ed2 = view._delegate.active_editor
        assert isinstance(ed2, QLineEdit)
        qtbot.waitUntil(lambda: len(ed2.text()) == MAX_EDITOR_TEXT_LENGTH, timeout=5000)
        assert ed2.isReadOnly() is True
        assert ed2.text().endswith("…")
        view.commit_active_editor()
        assert eng.get_cell_value(1, col_id) == huge_val

        # 5d: Shutdown cancels both formula bar and editor fetch tokens
        win._formula_bar_fetch_cancel = CancelToken()
        fb_tok = win._formula_bar_fetch_cancel
        view._delegate._editor_fetch_cancel = CancelToken()
        ed_tok = view._delegate._editor_fetch_cancel
        win._shutdown_background_work()
        assert fb_tok.is_cancelled is True
        assert ed_tok.is_cancelled is True

        win.close()
        QThreadPool.globalInstance().waitForDone(5000)


def test_53d_preflight_sum_wide_table_and_recalc_cache_truncation(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Medium 53d.6: Sum-based pre-flight for wide multi-IPC tables & recalc cache truncation."""
    from PySide6.QtCore import Qt, QThreadPool

    import csv_editor.engine._giant_cell_guards as guards_mod

    # 6a: 40 string columns -> spans multiple column-group IPC files; verify sum triggers preflight
    headers = ";".join(f"c{i}" for i in range(40))
    row = ";".join(["A" * 50] * 40)
    csv_path = _write_csv(tmp_path / "wide.csv", [headers, row])
    cfg = CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)

    with CsvEngine(temp_root=tmp_path / "tmp_wide", memory_mode="eco") as eng:
        snap = eng.load_csv(cfg)
        ipc_paths = [c.ipc_path for c in snap.columns if c.ipc_path is not None]
        unique_paths = set(ipc_paths)
        assert len(unique_paths) >= 2
        # Simulate each IPC file having 50 MiB max_batch_bytes -> max() is 50 MiB (< 64 MiB),
        # while sum() across 2 unique files is 100 MiB (>= 64 MiB) -> triggers pre-flight error.
        for p in unique_paths:
            eng._temp_store._record_file_max_batch_bytes(p.resolve(), 50 * 1024 * 1024)
        assert eng._temp_store.max_batch_bytes_for_paths(ipc_paths) == 50 * 1024 * 1024
        assert eng._temp_store.sum_max_batch_bytes_for_paths(ipc_paths) == (
            len(unique_paths) * 50 * 1024 * 1024
        )

        monkeypatch.setattr(
            guards_mod, "available_ram_headroom_bytes", lambda _avail=None: 200 * 1024 * 1024
        )
        with pytest.raises(InsufficientMemoryError) as exc_exp:
            eng.export_csv(
                CsvExportConfig(path=tmp_path / "out.csv", delimiter=";"), only_visible=False
            )
        assert exc_exp.value.operation == "export"

        # Multi-column sort spanning two different IPC files also sums their batch sizes
        col_first = snap.columns[0].col_id
        col_last = snap.columns[-1].col_id
        assert snap.columns[0].ipc_path != snap.columns[-1].ipc_path
        with pytest.raises(InsufficientMemoryError) as exc_sort:
            eng.apply_filters_and_sort(
                filters=[],
                sorts=[SortSpec(col_id=col_first), SortSpec(col_id=col_last)],
            )
        assert exc_sort.value.operation == "sort"

    # 6b: Reactive formula recalculation truncates >4,096-char result in PageCache
    csv_f = _write_csv(tmp_path / "recalc_trunc.csv", ["src;dst", f"{'a' * 3000};"])
    with CsvEngine(temp_root=tmp_path / "tmp_f", memory_mode="eco") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_f, delimiter=";", all_as_text=True))
        snap = eng.set_cells([(0, snap.columns[1].col_id, "=CONCAT(A1, A1)")])
        win = MainWindow(engine=eng, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.show()
        model = win._model
        model.set_snapshot(snap)
        idx_src = model.index(0, 0)
        idx_dst = model.index(0, 1)
        qtbot.waitUntil(
            lambda: str(model.data(idx_dst, Qt.ItemDataRole.DisplayRole) or "").startswith("aaaa"),
            timeout=5000,
        )
        # Edit A1 -> triggers reactive recalc of B1 -> _apply_recalc_updates_to_cache()
        assert model.setData(idx_src, "b" * 3000, Qt.ItemDataRole.EditRole) is True
        disp = str(model.data(idx_dst, Qt.ItemDataRole.DisplayRole))
        assert len(disp) == DISPLAY_TRUNCATION_CHARS + 1
        assert disp.startswith("bbbb") and disp.endswith("…")
        assert model.is_cell_truncated(0, 1) is True

        win.close()
        QThreadPool.globalInstance().waitForDone(5000)


def test_53d_utf8_char_stats_overhang_row_bytes_and_truncate_edge_cases(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Medium 53d.7: Exact Unicode char stats, overhang max_row_bytes, truncate formulas/deletes."""
    from PySide6.QtCore import QThreadPool
    from PySide6.QtWidgets import QMessageBox

    # 7a-1: Pure multibyte below threshold -> max_cell_chars is Unicode chars, not UTF-8 bytes
    euro_100 = "€" * 100  # 100 chars, 300 UTF-8 bytes
    p_euro = _write_csv(tmp_path / "euro.csv", ["id;txt", f"1;{euro_100}"])
    for enc in ("utf-8", "utf-8-sig"):
        with CsvEngine(temp_root=tmp_path / f"tmp_e_{enc}", memory_mode="auto") as eng:
            eng.load_csv(
                CsvImportConfig(path=p_euro, delimiter=";", encoding=enc, all_as_text=True)
            )
            assert eng.last_import_diagnostics.max_cell_chars == 100
            assert eng.last_import_diagnostics.oversized_cell_count == 0

    # 7a-2: Mixed multibyte (80,000 bytes / 20,000 chars vs 50,000 bytes / 50,000 ASCII chars)
    # Must report max_cell_chars == 50,000 (not 20,000!) and oversized_cell_count == 0
    emoji_20k = "😀" * 20_000
    ascii_50k = "a" * 50_000
    p_mix = _write_csv(tmp_path / "mix_utf8.csv", ["id;txt", f"1;{emoji_20k}", f"2;{ascii_50k}"])
    with CsvEngine(temp_root=tmp_path / "tmp_mix_g1", memory_mode="auto") as eng:
        eng.load_csv(CsvImportConfig(path=p_mix, delimiter=";", encoding="utf-8", all_as_text=True))
        assert eng.last_import_diagnostics.oversized_cell_count == 0
        assert eng.last_import_diagnostics.max_cell_chars == 50_000
    # Also force Gang 2 (via line_terminator="\r")
    p_mix_cr = tmp_path / "mix_utf8_cr.csv"
    p_mix_cr.write_bytes(f"id;txt\r1;{emoji_20k}\r2;{ascii_50k}\r".encode())
    with CsvEngine(temp_root=tmp_path / "tmp_mix_g2", memory_mode="eco") as eng:
        eng.load_csv(
            CsvImportConfig(
                path=p_mix_cr,
                delimiter=";",
                encoding="utf-8",
                line_terminator="\r",
                all_as_text=True,
            )
        )
        assert eng.last_import_diagnostics.oversized_cell_count == 0
        assert eng.last_import_diagnostics.max_cell_chars == 50_000

    # 7a-3: Batch-1 overhang column bytes merge with base row in max_row_bytes
    from csv_editor.engine.importer import import_row_iterator_to_ipc
    from csv_editor.engine.temp_store import TempStore

    diags_oh: list[ImportDiagnostics] = []
    with TempStore(temp_root=tmp_path / "tmp_oh", memory_mode="eco") as ts:
        rows = [
            ["a", "b"],
            ["x" * 10, "y" * 10],
            ["x" * 100, "y" * 100, "z" * 150],  # Batch 1 overhang col!
        ]
        import_row_iterator_to_ipc(
            iter(rows),
            CsvImportConfig(path=tmp_path / "oh.csv", delimiter=";", all_as_text=True),
            ts,
            batch_size=1,
            diagnostics_out=diags_oh,
        )
    assert diags_oh and diags_oh[0].max_row_bytes >= 350

    # 7b: truncate_oversized_cells() recalculates dependent formulas, ignores deleted rows,
    # and skips rewriting columns whose oversized base cells are already overridden short.
    p_tr = _write_csv(
        tmp_path / "tr_edge.csv",
        [
            "txt;len_col;other",
            f"{'A' * 200};;{'B' * 200}",
            f"{'C' * 200};;short",
        ],
    )
    with CsvEngine(temp_root=tmp_path / "tmp_tr", memory_mode="eco") as eng:
        snap = eng.load_csv(CsvImportConfig(path=p_tr, delimiter=";", all_as_text=True))
        c_txt, c_len, c_other = [c.col_id for c in snap.columns]
        # Formula depending on c_txt
        snap = eng.set_cells([(0, c_len, "=LEN(A1)")])
        assert eng.get_cell_value(0, c_len) == 200
        # Override c_other row 0 with short string -> c_other has NO live oversized cells now
        snap = eng.set_cells([(0, c_other, "tiny")])
        other_ipc_before = snap.columns[2].ipc_path
        # Delete row 1 (which has 'C' * 200) -> creates base_row_ids_path
        snap = eng.delete_visual_rows([slice(1, 2)])
        assert snap.base_row_ids_path is not None

        snap2, count = eng.truncate_oversized_cells(50)
        # Only row 0 c_txt was live & oversized (deleted row 1 & overridden c_other excluded)
        assert count == 1
        assert eng.get_cell_value(0, c_txt) == "A" * 50
        # Dependent formula recalculated immediately!
        assert eng.get_cell_value(0, c_len) == 50
        # c_other IPC file was NOT needlessly rewritten!
        assert snap2.columns[2].ipc_path == other_ipc_before

    # 7c: _show_oversized_cells_warning returns True on Repair/Truncate and False on Keep
    from csv_editor.i18n import t as _t

    diag_warn = ImportDiagnostics(
        header_col_count=2, max_col_count=2, oversized_cell_count=2, max_cell_chars=90_000
    )
    with CsvEngine(temp_root=tmp_path / "tmp_dlg", memory_mode="eco") as eng:
        win = MainWindow(engine=eng, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        monkeypatch.setattr(win, "open_jagged_repair_dialog", lambda *_a, **_kw: True)
        monkeypatch.setattr(QMessageBox, "exec", lambda _self: 0)

        keep_lbl = _t("dialogs.oversized_cells_warning.keep_btn")
        monkeypatch.setattr(
            QMessageBox,
            "clickedButton",
            lambda sb: next(b for b in sb.buttons() if b.text() == keep_lbl),
        )
        assert (
            win._show_oversized_cells_warning(
                CsvImportConfig(path=p_euro, delimiter=";"), diag_warn
            )
            is False
        )

        repair_lbl = _t("dialogs.oversized_cells_warning.repair_btn")
        monkeypatch.setattr(
            QMessageBox,
            "clickedButton",
            lambda sb: next(b for b in sb.buttons() if b.text() == repair_lbl),
        )
        assert (
            win._show_oversized_cells_warning(
                CsvImportConfig(path=p_euro, delimiter=";"), diag_warn
            )
            is True
        )
        win.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_53d_copy_selection_no_stale_diagnostics_async(qtbot: Any, tmp_path: Path) -> None:
    """Low 53d.8a: Copying a short cached cell must not trigger async progress dialog."""
    from PySide6.QtCore import QThreadPool
    from PySide6.QtWidgets import QApplication

    csv_path = _write_csv(
        tmp_path / "copy_diag.csv",
        ["id;txt", "1;short", f"2;{'G' * 10_000}"],
    )
    with CsvEngine(temp_root=tmp_path / "tmp_cp", memory_mode="eco") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        assert eng.last_import_diagnostics.max_cell_chars == 10_000

        win = MainWindow(engine=eng, confirm_unsaved_on_close=False)
        qtbot.addWidget(win)
        win.show()
        model = win._model
        view = win._table_view
        model.set_snapshot(snap)
        qtbot.waitUntil(lambda: model.is_cell_truncated(1, 1), timeout=5000)

        async_calls: list[str] = []
        orig_runner = view._task_runner

        def _spy_runner(title: str, *args: Any, **kwargs: Any) -> Any:
            async_calls.append(title)
            assert orig_runner is not None
            return orig_runner(title, *args, **kwargs)

        view.set_task_runner(_spy_runner)
        clipboard = QApplication.clipboard()
        assert clipboard is not None

        # Copy single short cell in row 0 -> must stay synchronous (0 async_calls)
        view.setCurrentIndex(model.index(0, 1))
        assert view.copy_selection() is True
        assert async_calls == []
        assert clipboard.text() == "short\n"

        # Copy giant cell in row 1 -> DOES use async runner
        view.setCurrentIndex(model.index(1, 1))
        assert view.copy_selection() is True
        assert len(async_calls) == 1
        qtbot.waitUntil(lambda: len(clipboard.text()) == 10_001, timeout=5000)

        # After truncating all oversized cells down to 50 chars, copying row 1 is synchronous!
        snap2, cnt = eng.truncate_oversized_cells(50)
        assert cnt == 1
        model.set_snapshot(snap2)
        qtbot.waitUntil(
            lambda: model.is_range_fully_cached([(1, 1, 1, 1)]),
            timeout=5000,
        )
        async_calls.clear()
        view.setCurrentIndex(model.index(1, 1))
        assert view.copy_selection() is True
        assert async_calls == []
        assert clipboard.text() == ("G" * 50) + "\n"

        win.close()
        QThreadPool.globalInstance().waitForDone(5000)


# ---------------------------------------------------------------------------
# Phase 53 Post-Push Audit Fixes: Low-RAM Limit, UTF-8 Byte Guard, 63 MiB Pre-Flight
# ---------------------------------------------------------------------------


def test_53_low_ram_gang2_record_limit_never_overshoots_ram() -> None:
    """Audit #1: `compute_gang2_record_byte_limit` scales down at 128/256/512/768 MiB RAM."""
    mib = 1024 * 1024
    factor = _giant_cell_guards.GANG2_IMPORT_COPY_FACTOR

    limits: list[int] = []
    for avail_mib in (128, 256, 512, 600, 768, 1024, 4096):
        avail_b = avail_mib * mib
        lim = _giant_cell_guards.compute_gang2_record_byte_limit(available_bytes=avail_b)
        assert lim == _giant_cell_guards.compute_gang2_record_char_limit(available_bytes=avail_b)
        limits.append(lim)

        est_peak = lim * factor
        headroom = _giant_cell_guards.available_ram_headroom_bytes(avail_b)
        if avail_mib >= 768:
            # At 768 MiB (256 MiB headroom): ~39.4 MiB limit -> peak <= 256 MiB headroom
            assert est_peak <= headroom + factor
        else:
            # Under severe RAM pressure (128..512 MiB): peak stays <= 15% of available RAM
            assert lim < 64 * mib
            assert est_peak <= avail_b * 0.15 + factor

    # Strictly monotonically non-decreasing across increasing available RAM
    assert limits == sorted(limits)
    assert limits[4] < 40 * mib  # 768 MiB -> ~39.4 MiB (never forced up to 64 MiB!)


@pytest.mark.parametrize(
    ("label", "unit_char", "over_count", "ok_count"),
    [
        ("emoji_4b", "😀", 600, 400),  # 600 chars = 2,400 B (> 2,048); 400 chars = 1,600 B
        ("cjk_3b", "漢", 800, 600),  # 800 chars = 2,400 B (> 2,048); 600 chars = 1,800 B
    ],
)
def test_53_gang2_ram_guard_measures_utf8_bytes_for_multibyte(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    unit_char: str,
    over_count: int,
    ok_count: int,
) -> None:
    """Audit #2: All 3 Gang-2 streaming parsers enforce UTF-8 byte limits on Emoji & CJK."""
    import csv_editor.engine.importer as imp_mod

    limit_bytes = 2_048
    monkeypatch.setattr(imp_mod, "compute_gang2_record_char_limit", lambda: limit_bytes)

    # 1. Standard Gang-2 (`_iter_sanitized_lines` via `open_raw_csv_rows`)
    p_std_over = tmp_path / f"{label}_std_over.csv"
    p_std_over.write_text(f"id;txt\n1;{unit_char * over_count}\n", encoding="utf-8")
    cfg_std_over = CsvImportConfig(path=p_std_over, delimiter=";", encoding="utf-8")
    with pytest.raises(RowMemoryLimitError) as exc_std:
        with imp_mod.open_raw_csv_rows(cfg_std_over, report_progress=False) as rows:
            list(rows)
    assert exc_std.value.accumulated_bytes > limit_bytes
    assert exc_std.value.limit_bytes == limit_bytes

    p_std_ok = tmp_path / f"{label}_std_ok.csv"
    p_std_ok.write_text(f"id;txt\n1;{unit_char * ok_count}\n", encoding="utf-8")
    cfg_std_ok = CsvImportConfig(path=p_std_ok, delimiter=";", encoding="utf-8")
    with imp_mod.open_raw_csv_rows(cfg_std_ok, report_progress=False) as rows:
        parsed = list(rows)
    assert len(parsed) == 2 and parsed[1][1] == unit_char * ok_count

    # 2. Explicit-EOL Gang-2 (`iter_csv_rows_explicit_eol` with `\r`)
    p_cr_over = tmp_path / f"{label}_cr_over.csv"
    p_cr_over.write_bytes(f"id;txt\r1;{unit_char * over_count}\r".encode())
    cfg_cr_over = CsvImportConfig(
        path=p_cr_over, delimiter=";", encoding="utf-8", line_terminator="\r"
    )
    with pytest.raises(RowMemoryLimitError) as exc_cr:
        with imp_mod.open_raw_csv_rows(cfg_cr_over, report_progress=False) as rows:
            list(rows)
    assert exc_cr.value.accumulated_bytes > limit_bytes

    p_cr_ok = tmp_path / f"{label}_cr_ok.csv"
    p_cr_ok.write_bytes(f"id;txt\r1;{unit_char * ok_count}\r".encode())
    cfg_cr_ok = CsvImportConfig(
        path=p_cr_ok, delimiter=";", encoding="utf-8", line_terminator="\r"
    )
    with imp_mod.open_raw_csv_rows(cfg_cr_ok, report_progress=False) as rows:
        parsed_cr = list(rows)
    assert len(parsed_cr) == 2 and parsed_cr[1][1] == unit_char * ok_count

    # 3. Streaming-truncated Gang-2 (`iter_csv_rows_streaming_truncated` retained row bytes)
    # 12 columns * 60 multibyte chars = 720 chars (< 2,048), but 2,160-2,880 UTF-8 bytes (> 2,048)
    wide_row_over = ";".join([unit_char * 60] * 12) + "\n"
    p_tr_over = tmp_path / f"{label}_trunc_over.csv"
    p_tr_over.write_text(wide_row_over, encoding="utf-8")
    cfg_tr_over = CsvImportConfig(
        path=p_tr_over, delimiter=";", encoding="utf-8", max_cell_chars=60
    )
    with pytest.raises(RowMemoryLimitError) as exc_tr:
        with imp_mod.open_raw_csv_rows(cfg_tr_over, report_progress=False) as rows:
            list(rows)
    assert exc_tr.value.accumulated_bytes > limit_bytes

    # 4. Verify bounded readline step prevents 4x Emoji overshoot on newline-free line
    p_no_nl = tmp_path / f"{label}_no_nl.csv"
    p_no_nl.write_text(unit_char * 10_000, encoding="utf-8")
    read_sizes: list[int] = []
    orig_iter = imp_mod._iter_sanitized_lines

    def _spy_iter(
        text_stream: Any,
        strip_leading_bom: bool,
        cancel: Any,
        stream_stats: Any = None,
        pending_record_state: Any = None,
        record_char_limit: int | None = None,
    ) -> Any:
        orig_rl = text_stream.readline

        class _Proxy:
            def __getattr__(self, name: str) -> Any:
                return getattr(text_stream, name)

            def readline(self, size: int = -1) -> str:
                read_sizes.append(size)
                return orig_rl(size)

        return orig_iter(
            _Proxy(),
            strip_leading_bom,
            cancel,
            stream_stats=stream_stats,
            pending_record_state=pending_record_state,
            record_char_limit=record_char_limit,
        )

    monkeypatch.setattr(imp_mod, "_iter_sanitized_lines", _spy_iter)
    cfg_no_nl = CsvImportConfig(path=p_no_nl, delimiter=";", encoding="utf-8")
    with pytest.raises(RowMemoryLimitError):
        with imp_mod.open_raw_csv_rows(cfg_no_nl, report_progress=False) as rows:
            list(rows)
    assert read_sizes and all(0 < sz <= (limit_bytes // 4) + 1 for sz in read_sizes)


def test_53_preflight_catches_63mib_and_64mib_batches_at_768mib_ram() -> None:
    """Audit #3: Pre-flight catches dangerous 63 MiB & 64 MiB batches (no 64 MiB blind spot)."""
    mib = 1024 * 1024
    avail_768 = 768 * mib  # 256 MiB headroom -> 217.6 MiB safe limit (85%)

    # 63 MiB: sort peak = 220.5 MiB (> 217.6 MiB), export peak = 283.5 MiB (> 217.6 MiB)
    with pytest.raises(InsufficientMemoryError) as exc_sort_63:
        _giant_cell_guards.check_operation_memory_preflight(
            "sort", 63 * mib, available_bytes=avail_768
        )
    assert exc_sort_63.value.operation == "sort"

    with pytest.raises(InsufficientMemoryError) as exc_exp_63:
        _giant_cell_guards.check_operation_memory_preflight(
            "export", 63 * mib, available_bytes=avail_768
        )
    assert exc_exp_63.value.operation == "export"

    # 64 MiB: both sort (224 MiB) and export (288 MiB) must also raise
    with pytest.raises(InsufficientMemoryError):
        _giant_cell_guards.check_operation_memory_preflight(
            "sort", 64 * mib, available_bytes=avail_768
        )
    with pytest.raises(InsufficientMemoryError):
        _giant_cell_guards.check_operation_memory_preflight(
            "export", 64 * mib, available_bytes=avail_768
        )

    # Boundary check: 62 MiB sort (217.0 MiB <= 217.6 MiB) passes; export (279 MiB) raises
    _giant_cell_guards.check_operation_memory_preflight(
        "sort", 62 * mib, available_bytes=avail_768
    )
    with pytest.raises(InsufficientMemoryError):
        _giant_cell_guards.check_operation_memory_preflight(
            "export", 62 * mib, available_bytes=avail_768
        )

    # 48 MiB export (216.0 MiB <= 217.6 MiB) passes; tiny 500 KiB batch passes even at 512 MiB RAM
    _giant_cell_guards.check_operation_memory_preflight(
        "export", 48 * mib, available_bytes=avail_768
    )
    _giant_cell_guards.check_operation_memory_preflight(
        "export", 500 * 1024, available_bytes=512 * mib
    )
