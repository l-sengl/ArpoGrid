"""Comprehensive tests for Phase 1: TempStore, CSV Sniffer, and Streaming IPC Importer."""

from __future__ import annotations

import codecs
import sys
import time
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pytest

from csv_editor.engine.importer import import_csv_to_ipc
from csv_editor.engine.sniffer import SNIFF_SAMPLE_BYTES, sniff_csv
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    CancelToken,
    CsvImportConfig,
    OperationCancelledError,
)

# Make tools/generate_torture_csv.py importable for tests
TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from generate_torture_csv import generate_torture_csv  # noqa: E402

# ---------------------------------------------------------------------------
# TempStore tests
# ---------------------------------------------------------------------------


def test_temp_store_naming_readers_and_gc(tmp_path: Path) -> None:
    store = TempStore(temp_root=tmp_path)
    try:
        assert store.session_dir.exists()
        assert store.session_dir.name.startswith("csv_editor_")

        p0 = store.next_path("base")
        p1 = store.next_path("sidecar")
        p2 = store.next_path("rows")
        assert p0.name == "base_0000.arrow"
        assert p1.name == "sidecar_0001.arrow"
        assert p2.name == "rows_0002.arrow"

        schema = pa.schema([pa.field("c0", pa.int64())])
        batch = pa.RecordBatch.from_arrays([pa.array([1, 2, 3], type=pa.int64())], schema=schema)
        for path in (p0, p1, p2):
            with pa.OSFile(str(path), "wb") as sink:
                with pa_ipc.new_file(
                    sink, schema, options=pa_ipc.IpcWriteOptions(compression=None)
                ) as writer:
                    writer.write_batch(batch)

        r0 = store.open_reader(p0)
        r1 = store.open_reader(p1)
        assert store.open_reader(p0) is r0
        assert r0.num_record_batches == 1
        assert r1.get_batch(0).column(0).to_pylist() == [1, 2, 3]
        assert store.open_reader_count == 2

        removed = store.release_unreferenced({p1})
        assert p0 in removed
        assert p2 in removed
        assert not p0.exists()
        assert not p2.exists()
        assert p1.exists()
        assert store.open_reader_count == 1
        # Referenced reader remains usable
        assert store.open_reader(p1).get_batch(0).num_rows == 3
    finally:
        session_dir = store.session_dir
        store.close_all()
        assert store.open_reader_count == 0
        assert not session_dir.exists()


# ---------------------------------------------------------------------------
# Sniffer tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("delim", [";", ",", "\t", "|"])
def test_sniffer_detects_delimiters(tmp_csv_dir: Path, delim: str) -> None:
    p = tmp_csv_dir / f"delim_{ord(delim)}.csv"
    lines = [delim.join(["id", "name", "price"])]
    for i in range(1, 30):
        lines.append(delim.join([str(i), f"Item_{i}", f"{i}.50"]))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res = sniff_csv(p)
    assert res.detected_config.delimiter == delim
    assert res.detected_config.encoding == "utf-8"
    assert res.preview_headers == ["id", "name", "price"]
    assert len(res.preview_rows) == 29
    assert not res.had_encoding_replacements


def test_sniffer_detects_encodings_and_boms(tmp_csv_dir: Path) -> None:
    content = "id;name;preis\n1;Müller;12,50 €\n2;Bäcker;9,99 €\n"

    # UTF-8-SIG
    p_sig = tmp_csv_dir / "utf8_sig.csv"
    p_sig.write_bytes(codecs.BOM_UTF8 + content.encode("utf-8"))
    res_sig = sniff_csv(p_sig)
    assert res_sig.detected_config.encoding == "utf-8-sig"
    assert res_sig.preview_headers[0] == "id"
    assert not res_sig.had_encoding_replacements

    # UTF-16-LE
    p_16le = tmp_csv_dir / "utf16_le.csv"
    p_16le.write_bytes(codecs.BOM_UTF16_LE + content.encode("utf-16-le"))
    res_16le = sniff_csv(p_16le)
    assert res_16le.detected_config.encoding == "utf-16-le"
    assert res_16le.preview_headers == ["id", "name", "preis"]
    assert res_16le.preview_rows[0][1] == "Müller"

    # UTF-16-BE
    p_16be = tmp_csv_dir / "utf16_be.csv"
    p_16be.write_bytes(codecs.BOM_UTF16_BE + content.encode("utf-16-be"))
    res_16be = sniff_csv(p_16be)
    assert res_16be.detected_config.encoding == "utf-16-be"
    assert res_16be.preview_headers == ["id", "name", "preis"]
    assert res_16be.preview_rows[0][2] == "12,50 €"

    # CP1252 with Western-European 0x80 (Euro) and umlauts
    p_1252 = tmp_csv_dir / "cp1252.csv"
    p_1252.write_bytes(content.encode("cp1252"))
    res_1252 = sniff_csv(p_1252)
    assert res_1252.detected_config.encoding == "cp1252"
    assert res_1252.preview_rows[0][1] == "Müller"
    assert "€" in res_1252.preview_rows[0][2]
    assert not res_1252.had_encoding_replacements


def test_sniffer_utf8_split_multibyte_at_256kb_boundary(tmp_csv_dir: Path) -> None:
    """A multi-byte UTF-8 character cut exactly at 256 KB must still be detected as UTF-8."""
    p = tmp_csv_dir / "split_boundary.csv"
    header = b"col1;col2\n"
    # Pad so that a 2-byte UTF-8 'ä' (0xC3 0xA4) starts at byte index SNIFF_SAMPLE_BYTES - 1
    row_line = b"1234567890;abcdefghij\n"
    data = bytearray(header)
    while len(data) + len(row_line) < SNIFF_SAMPLE_BYTES - 10:
        data.extend(row_line)
    pad_needed = (SNIFF_SAMPLE_BYTES - 1) - len(data)
    data.extend(b"a" * pad_needed)
    data.extend("ä".encode())  # byte 0 at 262143, byte 1 at 262144
    data.extend(b";end\n")
    p.write_bytes(bytes(data))

    res = sniff_csv(p)
    assert res.detected_config.encoding == "utf-8"
    assert not res.had_encoding_replacements


@pytest.mark.parametrize(
    ("name", "eol", "expected_opt", "expected_display"),
    [
        ("crlf", "\r\n", "\r\n", r"CRLF (\r\n)"),
        ("lf", "\n", "\n", r"LF (\n)"),
        ("cr", "\r", "\r", r"CR (\r)"),
    ],
)
def test_sniffer_detects_eol_quote_aware(
    tmp_csv_dir: Path,
    name: str,
    eol: str,
    expected_opt: str,
    expected_display: str,
) -> None:
    p = tmp_csv_dir / f"eol_{name}.csv"
    # Embed an internal '\n' inside a quoted cell; must NOT be misclassified as mixed EOL
    rows = [
        "a;b;c",
        '1;"line1\nline2";ok',
        "2;normal;ok",
        "3;normal;ok",
    ]
    p.write_bytes((eol.join(rows) + eol).encode("utf-8"))

    res = sniff_csv(p)
    assert res.detected_config.line_terminator == expected_opt
    assert res.detected_eol_display == expected_display


def test_sniffer_detects_mixed_eol(tmp_csv_dir: Path) -> None:
    p = tmp_csv_dir / "mixed_eol.csv"
    p.write_bytes(b"a;b\r\n1;2\n3;4\r5;6\r\n")
    res = sniff_csv(p)
    assert res.detected_config.line_terminator == "auto"
    assert res.detected_eol_display == "Gemischt"


def test_sniffer_detects_single_quote_and_supports_overrides(tmp_csv_dir: Path) -> None:
    p = tmp_csv_dir / "single_quote.csv"
    p.write_text(
        "META_LINE_TO_SKIP\n"
        "id,desc,val\n"
        "1,'hello, world',10\n"
        "2,'foo, bar',20\n"
        "3,'baz, qux',30\n",
        encoding="utf-8",
        newline="\n",
    )

    override = CsvImportConfig(
        path=p,
        encoding="utf-8",
        delimiter=",",
        quote_char="'",
        line_terminator="\n",
        has_header=True,
        skip_rows=1,
        all_as_text=True,
    )
    res = sniff_csv(p, override=override)
    assert res.detected_config.quote_char == "'"
    assert res.detected_config.skip_rows == 1
    assert res.detected_config.all_as_text is True
    assert res.preview_headers == ["id", "desc", "val"]
    assert res.preview_rows[0] == ["1", "hello, world", "10"]

    # Also test override with quote_char=None and has_header=False
    override_no_quote = CsvImportConfig(
        path=p,
        encoding="utf-8",
        delimiter=",",
        quote_char=None,
        line_terminator="auto",
        has_header=False,
        skip_rows=2,
    )
    res2 = sniff_csv(p, override=override_no_quote)
    assert res2.detected_config.quote_char is None
    assert res2.preview_headers == ["Spalte_1", "Spalte_2", "Spalte_3", "Spalte_4"]
    assert res2.preview_rows[0][1] == "'hello"


def test_sniffer_preview_capped_at_100_rows(tmp_csv_dir: Path) -> None:
    p = tmp_csv_dir / "many_rows.csv"
    lines = ["id;val"] + [f"{i};v{i}" for i in range(250)]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res = sniff_csv(p)
    assert len(res.preview_rows) == 100
    assert res.preview_rows[0] == ["0", "v0"]
    assert res.preview_rows[99] == ["99", "v99"]


# ---------------------------------------------------------------------------
# Importer tests
# ---------------------------------------------------------------------------


def test_importer_torture_csv_all_as_text_and_typed(tmp_csv_dir: Path) -> None:
    """Import a 70,000-row torture CSV (> BATCH_SIZE=65,536) with all chaos features enabled."""
    torture_path = tmp_csv_dir / "torture_70k.csv"
    row_count = BATCH_SIZE + 4_464  # 70,000 rows -> 2 RecordBatches
    generate_torture_csv(torture_path, rows=row_count, delimiter=b";", inject_chaos=True)

    # 1. Sniff auto-detection on torture CSV
    sniff_auto = sniff_csv(torture_path)
    assert sniff_auto.detected_config.delimiter == ";"
    assert sniff_auto.detected_config.quote_char == '"'
    assert sniff_auto.detected_config.encoding == "cp1252"
    assert sniff_auto.detected_eol_display == "Gemischt"
    assert len(sniff_auto.preview_rows) == 100

    # 2. Sniff with forced UTF-8 must flag encoding replacements without crashing
    sniff_utf8 = sniff_csv(
        torture_path,
        override=CsvImportConfig(
            path=torture_path,
            encoding="utf-8",
            delimiter=";",
            quote_char='"',
            line_terminator="auto",
        ),
    )
    assert sniff_utf8.had_encoding_replacements is True
    # Row 97 (0-based index 96) has broken UTF-8 bytes
    assert "\ufffd" in sniff_utf8.preview_rows[96][2]

    # 3. Import with UTF-8 + all_as_text=True
    with TempStore(temp_root=tmp_csv_dir) as store:
        progress_events: list[tuple[int, str]] = []
        cfg_text = CsvImportConfig(
            path=torture_path,
            encoding="utf-8",
            delimiter=";",
            quote_char='"',
            line_terminator="auto",
            has_header=True,
            all_as_text=True,
        )
        snap = import_csv_to_ipc(
            cfg_text,
            store,
            progress=lambda pct, msg: progress_events.append((pct, msg)),
        )

        assert snap.physical_row_count == row_count
        assert snap.total_rows == row_count
        assert snap.visible_rows == row_count
        # Header (8) expanded to 10 due to Row 997 having 2 extra columns in Batch 0
        assert len(snap.columns) == 10
        assert snap.columns[8].name == "Spalte_9"
        assert snap.columns[9].name == "Spalte_10"
        assert all(col.dtype == pl.String() for col in snap.columns)
        assert progress_events[0][0] == 0
        assert progress_events[-1][0] == 100

        ipc_path = snap.columns[0].ipc_path
        assert ipc_path is not None
        reader = store.open_reader(ipc_path)
        assert reader.num_record_batches == 2
        b0 = reader.get_batch(0)
        b1 = reader.get_batch(1)
        assert b0.num_rows == BATCH_SIZE
        assert b1.num_rows == row_count - BATCH_SIZE

        # Verify leading zeros preserved in artikel_nr (col 1)
        assert b0.column(1)[0].as_py() == "00000001"
        # Verify broken UTF-8 replaced with U+FFFD at row 97 (index 96)
        assert "\ufffd" in b0.column(2)[96].as_py()
        # Verify unescaped quote preserved at row 131 (index 130)
        assert b0.column(7)[130].as_py() == '24" Zoll Monitor ohne Escaping mitten im Satz'
        # Verify multiline quoted cell with embedded delimiter at row 257 (index 256)
        assert b0.column(2)[256].as_py() == "Schmidt; Dr. Anna"
        assert "Zeile 1 in Zelle" in b0.column(7)[256].as_py()
        assert "Zeile 2 mit ; Semikolon" in b0.column(7)[256].as_py()
        # Verify short jagged row padded with None at row 509 (index 508)
        assert b0.column(2)[508].as_py() == "KurzZeile"
        assert b0.column(3)[508].as_py() is None
        assert b0.column(7)[508].as_py() is None
        # Verify long jagged row captured at row 997 (index 996)
        assert b0.column(8)[996].as_py() == "EXTRA_1"
        assert b0.column(9)[996].as_py() == "EXTRA_2"

    # 4. Import with all_as_text=False -> numeric type inference
    with TempStore(temp_root=tmp_csv_dir) as store:
        cfg_typed = CsvImportConfig(
            path=torture_path,
            encoding="cp1252",
            delimiter=";",
            quote_char='"',
            line_terminator="auto",
            has_header=True,
            all_as_text=False,
        )
        snap_typed = import_csv_to_ipc(cfg_typed, store)
        assert snap_typed.physical_row_count == row_count
        dtypes = {col.name: col.dtype for col in snap_typed.columns}
        assert dtypes["id"] == pl.Int64()
        assert dtypes["netto_preis"] == pl.Float64()
        assert dtypes["menge"] == pl.Int64()
        assert dtypes["kunde"] == pl.String()


def test_importer_late_batch_schema_widening_no_data_loss(tmp_csv_dir: Path) -> None:
    """If Batch 0 is pure Int64 and Batch 1 has a float or text, widen losslessly."""
    p = tmp_csv_dir / "late_widening.csv"
    # Use small batch_size=10 to test widening across batches quickly
    lines = ["id;amount;code"]
    for i in range(10):
        lines.append(f"{i};{i * 10};{100 + i}")
    # Batch 1: amount becomes float, code becomes string
    lines.append("10;12.75;N/A")
    lines.append("11;20;ABC")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with TempStore(temp_root=tmp_csv_dir) as store:
        cfg = CsvImportConfig(path=p, delimiter=";", all_as_text=False)
        snap = import_csv_to_ipc(cfg, store, batch_size=10)

        assert snap.physical_row_count == 12
        assert snap.columns[0].dtype == pl.Int64()
        assert snap.columns[1].dtype == pl.Float64()
        assert snap.columns[2].dtype == pl.String()

        ipc_path = snap.columns[0].ipc_path
        assert ipc_path is not None
        # Old pre-widening IPC file must have been cleaned up
        arrow_files = list(store.session_dir.glob("*.arrow"))
        assert arrow_files == [ipc_path]

        df = pl.scan_ipc(ipc_path).collect(engine="streaming")
        assert df["c0"].to_list() == list(range(12))
        assert df["c1"][10] == pytest.approx(12.75)
        assert df["c2"][0] == "100"
        assert df["c2"][10] == "N/A"
        assert df["c2"][11] == "ABC"


def test_importer_nul_bytes_skip_rows_no_header_and_utf16(tmp_csv_dir: Path) -> None:
    # 1. NUL bytes + skip_rows + has_header=False
    p_nul = tmp_csv_dir / "nul_and_skip.csv"
    p_nul.write_bytes(b"IGNORE ME\n00123;A\x00B;ok\n00456;C;d\n")

    with TempStore(temp_root=tmp_csv_dir) as store:
        cfg = CsvImportConfig(
            path=p_nul,
            encoding="utf-8",
            delimiter=";",
            has_header=False,
            skip_rows=1,
            all_as_text=True,
        )
        snap = import_csv_to_ipc(cfg, store)
        assert [c.name for c in snap.columns] == ["Spalte_1", "Spalte_2", "Spalte_3"]
        assert snap.physical_row_count == 2
        reader = store.open_reader(snap.columns[0].ipc_path)  # type: ignore[arg-type]
        batch = reader.get_batch(0)
        assert batch.column(0).to_pylist() == ["00123", "00456"]
        assert batch.column(1).to_pylist() == ["A\ufffdB", "C"]

    # 2. UTF-16-LE with BOM
    p_u16 = tmp_csv_dir / "utf16le_import.csv"
    p_u16.write_bytes(
        codecs.BOM_UTF16_LE + "Artikel;Preis\r\n00099;19.95\r\n".encode("utf-16-le")
    )
    with TempStore(temp_root=tmp_csv_dir) as store:
        cfg16 = CsvImportConfig(
            path=p_u16,
            encoding="utf-16-le",
            delimiter=";",
            line_terminator="\r\n",
            all_as_text=True,
        )
        snap16 = import_csv_to_ipc(cfg16, store)
        assert [c.name for c in snap16.columns] == ["Artikel", "Preis"]
        reader16 = store.open_reader(snap16.columns[0].ipc_path)  # type: ignore[arg-type]
        assert reader16.get_batch(0).column(0).to_pylist() == ["00099"]


def test_importer_empty_and_header_only_files(tmp_csv_dir: Path) -> None:
    p_empty = tmp_csv_dir / "empty.csv"
    p_empty.write_bytes(b"")

    p_hdr = tmp_csv_dir / "header_only.csv"
    p_hdr.write_text("col_a;col_b\n", encoding="utf-8")

    with TempStore(temp_root=tmp_csv_dir) as store:
        snap_empty = import_csv_to_ipc(CsvImportConfig(path=p_empty), store)
        assert snap_empty.physical_row_count == 0
        assert snap_empty.columns == ()

        snap_hdr = import_csv_to_ipc(CsvImportConfig(path=p_hdr), store)
        assert snap_hdr.physical_row_count == 0
        assert [c.name for c in snap_hdr.columns] == ["col_a", "col_b"]


def test_importer_cancellation_is_fast_and_cleans_up(tmp_csv_dir: Path) -> None:
    p = tmp_csv_dir / "cancel_test.csv"
    generate_torture_csv(p, rows=150_000, delimiter=b";", inject_chaos=False)

    token = CancelToken()
    t0 = 0.0

    def cancel_on_progress(pct: int, _msg: str) -> None:
        nonlocal t0
        if pct >= 5 and not token.is_cancelled:
            t0 = time.perf_counter()
            token.cancel()

    with TempStore(temp_root=tmp_csv_dir) as store:
        with pytest.raises(OperationCancelledError):
            import_csv_to_ipc(
                CsvImportConfig(path=p, delimiter=";"),
                store,
                cancel=token,
                progress=cancel_on_progress,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 100.0
        # Partial .arrow file must have been removed
        assert list(store.session_dir.glob("*.arrow")) == []


def test_engine_has_no_qt_imports() -> None:
    """Verify AGENTS.md rule: no PySide6 imported by engine modules."""
    import subprocess

    code = (
        "import sys; "
        "import csv_editor.engine.types, csv_editor.engine.temp_store, "
        "csv_editor.engine.sniffer, csv_editor.engine.importer, csv_editor.engine.csv_engine; "
        "assert not any(m.startswith('PySide6') for m in sys.modules), 'PySide6 was imported!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_explicit_line_terminator_does_not_split_on_other_eols(tmp_csv_dir: Path) -> None:
    """Explicit CR/LF/CRLF line_terminator must split ONLY on that sequence in preview & import."""
    # 1. LF-only file opened with explicit CR (\r) must NOT split on \n
    p_lf = tmp_csv_dir / "lf_only.csv"
    p_lf.write_bytes(b"col1,col2\n1,2\n3,4\n")

    override_cr = CsvImportConfig(
        path=p_lf,
        encoding="utf-8",
        delimiter=",",
        quote_char='"',
        line_terminator="\r",
        has_header=False,
        all_as_text=True,
    )
    res_cr = sniff_csv(p_lf, override=override_cr)
    assert len(res_cr.preview_rows) == 1
    assert "\n" in res_cr.preview_rows[0][1]

    with TempStore(temp_root=tmp_csv_dir) as store:
        snap_cr = import_csv_to_ipc(override_cr, store)
        assert snap_cr.physical_row_count == 1

    # 2. CR-terminated file containing embedded \n inside cells splits strictly on \r
    p_cr = tmp_csv_dir / "cr_with_lf.csv"
    p_cr.write_bytes(b'a,b\r1,"x\ny"\r2,z\nw\r')

    cfg_cr = CsvImportConfig(
        path=p_cr,
        encoding="utf-8",
        delimiter=",",
        quote_char='"',
        line_terminator="\r",
        has_header=True,
        all_as_text=True,
    )
    res_mac = sniff_csv(p_cr, override=cfg_cr)
    assert res_mac.preview_headers == ["a", "b"]
    assert res_mac.preview_rows == [["1", "x\ny"], ["2", "z\nw"]]

    with TempStore(temp_root=tmp_csv_dir) as store:
        snap_mac = import_csv_to_ipc(cfg_cr, store)
        assert snap_mac.physical_row_count == 2
        ipc_path = snap_mac.columns[0].ipc_path
        assert ipc_path is not None
        df = pl.scan_ipc(ipc_path).collect(engine="streaming")
        assert df["c1"].to_list() == ["x\ny", "z\nw"]

    # 3. CRLF-terminated file containing bare \n splits strictly on \r\n
    p_crlf = tmp_csv_dir / "crlf_with_lf.csv"
    p_crlf.write_bytes(b"a,b\r\n1,line1\nline2\r\n2,ok\r\n")
    cfg_crlf = CsvImportConfig(
        path=p_crlf,
        encoding="utf-8",
        delimiter=",",
        quote_char='"',
        line_terminator="\r\n",
        has_header=True,
        all_as_text=True,
    )
    res_crlf = sniff_csv(p_crlf, override=cfg_crlf)
    assert res_crlf.preview_rows == [["1", "line1\nline2"], ["2", "ok"]]


def test_phase54_explicit_eol_yield_raw_parity() -> None:
    """Phase 54: `iter_csv_rows_explicit_eol(..., yield_raw=True)` preserves parity & flags."""
    from csv_editor.engine.sniffer import iter_csv_rows_explicit_eol

    payload = (
        '1,"legal, ""quoted""\rline2",ok\r'
        '2,"Cafe "De Tuin" Amsterdam",ok\r'
        '3,embedded\nnewline,ok\r'
        '4,"unclosed at eof'
    )
    rows_plain = list(
        iter_csv_rows_explicit_eol(iter((payload,)), ",", '"', "\r", yield_raw=False)
    )
    unclosed_hits: list[bool] = []
    rows_raw = list(
        iter_csv_rows_explicit_eol(
            iter((payload,)),
            ",",
            '"',
            "\r",
            on_unclosed_quote=lambda: unclosed_hits.append(True),
            yield_raw=True,
        )
    )
    assert [r for r, _raw, _err in rows_raw] == rows_plain
    assert len(rows_raw) == 4
    # Row 0: legal multiline quoted -> had_quote_error=False
    assert rows_raw[0][2] is False
    assert rows_raw[0][1] == '1,"legal, ""quoted""\rline2",ok'
    # Row 1: unescaped inner quote -> had_quote_error=True
    assert rows_raw[1][2] is True
    assert rows_raw[1][1] == '2,"Cafe "De Tuin" Amsterdam",ok'
    # Row 2: literal \n inside cell with \r terminator -> had_quote_error=False
    assert rows_raw[2][0] == ["3", "embedded\nnewline", "ok"]
    assert rows_raw[2][2] is False
    # Row 3: unclosed quote at EOF -> had_quote_error=True + callback fired
    assert rows_raw[3][2] is True
    assert unclosed_hits == [True]

