"""Tests for Phase 34d: Strict CSV export, completeness check & import integrity diagnostics."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox

from csv_editor.engine import exporter
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.exporter import ExportEncodingError
from csv_editor.engine.types import (
    SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD,
    CsvExportConfig,
    CsvImportConfig,
    FilterCondition,
)
from csv_editor.i18n import get_language, set_language
from csv_editor.ui.main_window import MainWindow


def test_strict_export_blocks_unencodable_char_and_preserves_original_file(
    tmp_path: Path,
) -> None:
    """Exporting '€' to ascii or latin-1 fails cleanly by default without touching target."""
    src = tmp_path / "euro.csv"
    src.write_text("item;price\nCoffee;4,50 €\n", encoding="utf-8")

    target = tmp_path / "target.csv"
    sentinel = b"ORIGINAL_TARGET_CONTENT_MUST_SURVIVE\n"
    target.write_bytes(sentinel)

    with CsvEngine() as engine:
        engine.load_csv(CsvImportConfig(path=src, delimiter=";"))

        for bad_enc in ("ascii", "latin-1"):
            with pytest.raises(ExportEncodingError) as exc_info:
                engine.export_csv(
                    CsvExportConfig(
                        path=target, encoding=bad_enc, delimiter=";", line_terminator="\n"
                    )
                )
            assert isinstance(exc_info.value, UnicodeEncodeError)
            assert "UTF-8" in str(exc_info.value)
            assert "U+20AC" in str(exc_info.value)
            assert target.read_bytes() == sentinel
            # No stray .part temp files left behind
            assert list(tmp_path.glob("*.part")) == []

        # Explicit opt-out strict_encoding=False still works when requested
        engine.export_csv(
            CsvExportConfig(
                path=target,
                encoding="latin-1",
                delimiter=";",
                line_terminator="\n",
                strict_encoding=False,
            )
        )
        assert b"4,50 ?" in target.read_bytes()


def test_strict_export_blocks_unencodable_header(tmp_path: Path) -> None:
    """Strict encoding also protects unencodable characters in column headers."""
    src = tmp_path / "hdr.csv"
    src.write_text("Preis (€);Name\n10;Test\n", encoding="utf-8")
    target = tmp_path / "out.csv"
    target.write_bytes(b"KEEP_ME")

    with CsvEngine() as engine:
        engine.load_csv(CsvImportConfig(path=src, delimiter=";"))
        with pytest.raises(ExportEncodingError):
            engine.export_csv(
                CsvExportConfig(
                    path=target, encoding="latin-1", delimiter=";", line_terminator="\n"
                )
            )
        assert target.read_bytes() == b"KEEP_ME"
        assert list(tmp_path.glob("*.part")) == []


def test_export_aborts_on_row_id_chunk_mismatch_without_overwriting_target(
    tmp_path: Path,
) -> None:
    """If read_row_ids_slice returns fewer rows than expected, export raises and keeps target."""
    src = tmp_path / "rows.csv"
    src.write_text(
        "id;val\n" + "".join(f"{i};v{i}\n" for i in range(20)),
        encoding="utf-8",
    )
    target = tmp_path / "out.csv"
    sentinel = b"EXISTING_GOOD_EXPORT\n"
    target.write_bytes(sentinel)

    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=src, delimiter=";"))
        # Filter so view_row_ids_path is active (10 visible rows)
        engine.apply_filters_and_sort(
            filters=[FilterCondition(col_id=snap.columns[0].col_id, op="gte", value=10)],
            sorts=[],
        )

        # Simulate truncated row_ids slice returning only 4 of 10 rows
        with (
            patch.object(exporter, "read_row_ids_slice", return_value=[10, 11, 12, 13]),
            patch.object(
                exporter,
                "read_row_ids_slice_numpy",
                return_value=np.array([10, 11, 12, 13], dtype=np.uint32),
            ),
            pytest.raises(RuntimeError),
        ):
            engine.export_csv(
                CsvExportConfig(path=target, delimiter=";", line_terminator="\n"),
                only_visible=True,
            )
        assert target.read_bytes() == sentinel
        assert list(tmp_path.glob("*.part")) == []

        # Simulate empty row_ids slice returning 0 rows
        with (
            patch.object(exporter, "read_row_ids_slice", return_value=[]),
            patch.object(
                exporter,
                "read_row_ids_slice_numpy",
                return_value=np.empty(0, dtype=np.uint32),
            ),
            pytest.raises(RuntimeError),
        ):
            engine.export_csv(
                CsvExportConfig(path=target, delimiter=";", line_terminator="\n"),
                only_visible=True,
            )
        assert target.read_bytes() == sentinel
        assert list(tmp_path.glob("*.part")) == []


@pytest.mark.parametrize("memory_mode", ["auto", "eco"])
def test_import_counts_decoding_errors_beyond_100k_rows_and_preserves_fault_tolerance(
    tmp_path: Path,
    memory_mode: str,
) -> None:
    """Invalid UTF-8 bytes after row 100,000 do not crash import and are counted accurately."""
    csv_path = tmp_path / f"late_bad_utf8_{memory_mode}.csv"
    with open(csv_path, "wb") as fh:
        fh.write(b"id;text\n")
        # Write 100,050 rows so invalid bytes sit well past 64 KB prefix AND 2 MB PyArrow block 0
        chunk = b"".join(
            f"{i};clean_ascii_payload_text_12345\n".encode("ascii") for i in range(1000)
        )
        for _ in range(100):
            fh.write(chunk)
        # 3 distinct invalid UTF-8 bytes across 3 late rows
        fh.write(b"100001;bad_one_\xff_end\n")
        fh.write(b"100002;bad_two_\xfe_end\n")
        fh.write(b"100003;bad_three_\x80_end\n")

    with CsvEngine(memory_mode=memory_mode) as engine:  # type: ignore[arg-type]
        snap = engine.load_csv(
            CsvImportConfig(path=csv_path, encoding="utf-8", delimiter=";", all_as_text=True)
        )
        assert snap.total_rows == 100_003
        diag = engine.last_import_diagnostics
        assert diag.decoding_error_count == 3
        assert diag.has_decoding_errors is True
        assert diag.nul_byte_count == 0
        page = engine.fetch_page(100_000, 3)
        c1 = snap.columns[1].col_id
        assert page[c1] == [
            "bad_one_\ufffd_end",
            "bad_two_\ufffd_end",
            "bad_three_\ufffd_end",
        ]


def test_legitimate_replacement_char_is_not_counted_as_decoding_error(tmp_path: Path) -> None:
    """Valid UTF-8 U+FFFD (EF BF BD) in source must NOT increment decoding_error_count."""
    # Case 1: Only legitimate U+FFFD (forced through Gang-2 via CR line terminator)
    p_clean = tmp_path / "legit_fffd.csv"
    p_clean.write_bytes("a;b\r1;ok_\ufffd_ok\r2;\ufffd\ufffd\r".encode("utf-8"))

    with CsvEngine() as engine:
        snap = engine.load_csv(
            CsvImportConfig(
                path=p_clean, encoding="utf-8", delimiter=";", line_terminator="\r"
            )
        )
        assert snap.total_rows == 2
        diag = engine.last_import_diagnostics
        assert diag.decoding_error_count == 0
        assert diag.has_decoding_errors is False
        assert engine.fetch_page(0, 2)[snap.columns[1].col_id] == ["ok_\ufffd_ok", "\ufffd\ufffd"]

    # Case 2: Mix of 3 legitimate U+FFFD and 2 invalid bytes -> count must be exactly 2
    p_mixed = tmp_path / "mixed_fffd.csv"
    p_mixed.write_bytes(
        "a;b\n1;legit_\ufffd_\ufffd_\ufffd\n".encode("utf-8") + b"2;err_\xff_\xfe\n"
    )
    with CsvEngine() as engine:
        engine.load_csv(CsvImportConfig(path=p_mixed, encoding="utf-8", delimiter=";"))
        diag = engine.last_import_diagnostics
        assert diag.decoding_error_count == 2


def test_import_counts_nul_bytes_separately(tmp_path: Path) -> None:
    """Embedded NUL bytes are replaced with U+FFFD and counted in nul_byte_count."""
    p = tmp_path / "nul.csv"
    p.write_bytes(b"a;b\n1;he\x00llo\x00\n2;w\x00or\x00ld\n")

    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=p, encoding="utf-8", delimiter=";"))
        diag = engine.last_import_diagnostics
        assert diag.nul_byte_count == 4
        assert diag.decoding_error_count == 0
        assert engine.fetch_page(0, 2)[snap.columns[1].col_id] == [
            "he\ufffdllo\ufffd",
            "w\ufffdor\ufffdld",
        ]


def test_quote_anomaly_detection_conservative_and_accurate(tmp_path: Path) -> None:
    """Quote anomaly diagnostics avoid false alarms and flag unclosed EOF / >100-newline cells."""
    # 1. Normal CSV with mid-field unescaped quote + normal 5-line quoted cell -> NO anomalies
    p_normal = tmp_path / "normal.csv"
    p_normal.write_text(
        'id;desc\n1;24" Monitor\n2;"Line1\nLine2\nLine3\nLine4\nLine5"\n',
        encoding="utf-8",
    )
    with CsvEngine() as engine:
        engine.load_csv(CsvImportConfig(path=p_normal, delimiter=";"))
        diag = engine.last_import_diagnostics
        assert diag.unclosed_quote_at_eof is False
        assert diag.suspicious_multiline_cell_count == 0
        assert diag.has_quote_anomalies is False

    # 2. Exactly threshold (100 newlines) -> NOT suspicious (strictly > 100)
    p_border = tmp_path / "border100.csv"
    body_100 = "\n".join(f"L{i}" for i in range(SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD + 1))
    p_border.write_text(f'id;desc\n1;"{body_100}"\n', encoding="utf-8")
    with CsvEngine() as engine:
        engine.load_csv(CsvImportConfig(path=p_border, delimiter=";"))
        assert engine.last_import_diagnostics.suspicious_multiline_cell_count == 0

    # 3. 105 newlines in one cell -> flagged as suspicious
    p_big = tmp_path / "big105.csv"
    body_105 = "\n".join(f"L{i}" for i in range(SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD + 6))
    p_big.write_text(f'id;desc\n1;"{body_105}"\n2;ok\n', encoding="utf-8")
    with CsvEngine() as engine:
        engine.load_csv(CsvImportConfig(path=p_big, delimiter=";"))
        diag = engine.last_import_diagnostics
        assert diag.suspicious_multiline_cell_count == 1
        assert diag.unclosed_quote_at_eof is False
        assert diag.has_quote_anomalies is True

    # 4. Unclosed quote at EOF on auto (C csv.reader) AND explicit CR (explicit-EOL parser)
    p_eof_auto = tmp_path / "unclosed_auto.csv"
    p_eof_auto.write_text('id;desc\n1;"unclosed\n2;swallowed', encoding="utf-8")
    with CsvEngine() as engine:
        engine.load_csv(CsvImportConfig(path=p_eof_auto, delimiter=";", line_terminator="auto"))
        diag = engine.last_import_diagnostics
        assert diag.unclosed_quote_at_eof is True
        assert diag.has_quote_anomalies is True

    p_eof_cr = tmp_path / "unclosed_cr.csv"
    p_eof_cr.write_bytes(b'id;desc\r1;"unclosed\r2;swallowed')
    with CsvEngine() as engine:
        engine.load_csv(CsvImportConfig(path=p_eof_cr, delimiter=";", line_terminator="\r"))
        diag = engine.last_import_diagnostics
        assert diag.unclosed_quote_at_eof is True
        assert diag.has_quote_anomalies is True


def test_main_window_shows_integrity_warning_on_decoding_errors(qtbot, tmp_path: Path) -> None:
    """MainWindow warns the user after loading a CSV with decoding replacements."""
    bad_csv = tmp_path / "bad_enc.csv"
    bad_csv.write_bytes(b"a;b\n1;bad_\xff_byte\n")

    clean_csv = tmp_path / "clean.csv"
    clean_csv.write_text("a;b\n1;hello\n", encoding="utf-8")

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
            win.load_csv_config(CsvImportConfig(path=bad_csv, encoding="utf-8", delimiter=";"))
            qtbot.waitUntil(lambda: len(shown_texts) == 1, timeout=5000)

        assert "Dekodierfehler" in shown_texts[0]
        assert "Import-Assistent" in shown_texts[0]
        assert "Daten → Zeichenfehler reparieren" in shown_texts[0]
        assert "Anti-Mojibaker" not in shown_texts[0]
        assert "Werkzeuge" not in shown_texts[0]

        # Clean CSV must NOT show an integrity warning
        shown_texts.clear()
        with patch.object(QMessageBox, "exec", _fake_exec):
            win.load_csv_config(CsvImportConfig(path=clean_csv, encoding="utf-8", delimiter=";"))
            qtbot.waitUntil(lambda: win._current_file == clean_csv, timeout=5000)
        assert shown_texts == []
    finally:
        set_language(orig_lang)
