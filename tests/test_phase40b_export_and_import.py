"""Phase 40b tests: Polars CSV export fast-path, sorted spill bucketed export,
strict-EOL cancellation & no double-scan, CP1252 Gang-1 transcoding, Gang-2 vectorized
numeric overrides, sniffer str.find() parity, and JSON/XML/Spreadsheet single-pass streaming.
"""

from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pytest

from csv_editor.engine import _arrow_utils, exporter, importer, sniffer
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.importers import json_importer, spreadsheet, xml_importer
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    INSERTED_ROW_BIT,
    CancelToken,
    ColumnRef,
    CsvExportConfig,
    CsvImportConfig,
    ImportDiagnostics,
    OperationCancelledError,
    SortSpec,
    TableSnapshot,
)

# ---------------------------------------------------------------------------
# 1. Polars CSV Export Parity (UTF-8 / BOM / CP1252 / strict / sanitize / QUOTE_NONE)
# ---------------------------------------------------------------------------


def _reference_csv_bytes(
    headers: list[str],
    rows: list[list[Any]],
    *,
    delimiter: str,
    quote_char: str,
    line_terminator: str,
    encoding: str,
    strict_encoding: bool,
    sanitize_formulas: bool,
    include_header: bool,
) -> bytes:
    buf = io.StringIO()
    if quote_char:
        writer = csv.writer(
            buf,
            delimiter=delimiter,
            quotechar=quote_char,
            quoting=csv.QUOTE_MINIMAL,
            lineterminator=line_terminator,
        )
    else:
        writer = csv.writer(
            buf,
            delimiter=delimiter,
            quoting=csv.QUOTE_NONE,
            escapechar=None,
            lineterminator=line_terminator,
        )
    if include_header:
        writer.writerow(
            [exporter._format_csv_cell(h, sanitize_formulas=sanitize_formulas) for h in headers]  # noqa: SLF001
        )
    for row in rows:
        writer.writerow(
            [exporter._format_csv_cell(v, sanitize_formulas=sanitize_formulas) for v in row]  # noqa: SLF001
        )
    errors = "strict" if strict_encoding else "replace"
    return buf.getvalue().encode(encoding, errors=errors)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
@pytest.mark.parametrize("sanitize_formulas", [False, True])
@pytest.mark.parametrize("line_terminator", ["\r\n", "\n", "\r"])
def test_polars_export_parity_multi_column_overlay_and_inserted_rows(
    tmp_path: Path,
    encoding: str,
    sanitize_formulas: bool,
    line_terminator: str,
) -> None:
    """Polars write_csv fast-path matches Python csv.writer byte-for-byte across dialects."""
    headers = ["=hdr", "txt", "num", "flt", "flag"]
    with TempStore(temp_root=tmp_path / "tmp", memory_mode="auto") as store:
        ipc_path = store.next_path("base")
        schema = pa.schema(
            [
                pa.field("c0", pa.string()),
                pa.field("c1", pa.string()),
                pa.field("c2", pa.int64()),
                pa.field("c3", pa.float64()),
                pa.field("c4", pa.bool_()),
            ]
        )
        with store.create_writer(ipc_path, schema) as w:
            w.write_batch(
                pa.RecordBatch.from_arrays(
                    [
                        pa.array(
                            ["", None, "=SUM(A1)", "a;b", 'a"b', "m\nn", "äöüß€"],
                            type=pa.string(),
                        ),
                        pa.array(
                            ["+1", "-2", "@at", "\ttab", "C:\\tmp\\x", None, ""],
                            type=pa.string(),
                        ),
                        pa.array([0, -42, 9007199254740993, None, 7, -1, 123], type=pa.int64()),
                        pa.array(
                            [1.5, -2.5, None, 0.0, float("nan"), float("inf"), 4.25],
                            type=pa.float64(),
                        ),
                        pa.array([True, False, None, True, False, True, False], type=pa.bool_()),
                    ],
                    schema=schema,
                )
            )

        ins_pid = INSERTED_ROW_BIT | 0
        row_ids_path, total = _arrow_utils.write_row_id_chunks(
            [np.array([0, 1, ins_pid, 2, 3, 4, 5, 6], dtype=np.uint32)],
            store,
            prefix="base_rows",
        )
        assert total == 8
        cols = (
            ColumnRef("c0", headers[0], ipc_path, "c0", pl.String()),
            ColumnRef("c1", headers[1], ipc_path, "c1", pl.String()),
            ColumnRef("c2", headers[2], ipc_path, "c2", pl.Int64()),
            ColumnRef("c3", headers[3], ipc_path, "c3", pl.Float64()),
            ColumnRef("c4", headers[4], ipc_path, "c4", pl.Boolean()),
        )
        snap = TableSnapshot(
            description="t",
            physical_row_count=7,
            columns=cols,
            base_row_ids_path=row_ids_path,
            total_rows=8,
            view_row_ids_path=None,
            visible_rows=8,
        )
        overlay = EditOverlay(
            {
                "c0": {0: "edited;val", ins_pid: "-inserted"},
                "c2": {ins_pid: -99},
                "c4": {1: True},
            }
        )

        out_path = tmp_path / f"out_{encoding}_{sanitize_formulas}_{len(line_terminator)}.csv"
        cfg = CsvExportConfig(
            path=out_path,
            encoding=encoding,
            delimiter=";",
            quote_char='"',
            line_terminator=line_terminator,
            include_header=True,
            strict_encoding=True,
            sanitize_formulas=sanitize_formulas,
        )
        exporter.export_snapshot_to_csv(snap, cfg, store, overlay=overlay)

        # Build exact reference via read_columns_for_physical_ids + Python csv.writer
        col_data = exporter.read_columns_for_physical_ids(
            cols, [0, 1, ins_pid, 2, 3, 4, 5, 6], store, overlay=overlay
        )
        expected_rows = [
            [col_data[c.col_id][r] for c in cols] for r in range(8)
        ]
        expected_bytes = _reference_csv_bytes(
            headers,
            expected_rows,
            delimiter=";",
            quote_char='"',
            line_terminator=line_terminator,
            encoding=encoding,
            strict_encoding=True,
            sanitize_formulas=sanitize_formulas,
            include_header=True,
        )
        assert out_path.read_bytes() == expected_bytes


def test_export_single_column_empty_rows_strict_encoding_error_and_quote_none(
    tmp_path: Path,
) -> None:
    """Single-column empty rows, strict ExportEncodingError, replace mode & QUOTE_NONE parity."""
    with TempStore(temp_root=tmp_path / "tmp", memory_mode="auto") as store:
        ipc_path = store.next_path("single")
        schema = pa.schema([pa.field("c0", pa.string())])
        with store.create_writer(ipc_path, schema) as w:
            w.write_batch(
                pa.RecordBatch.from_arrays(
                    [pa.array(["", None, "hello", "日本語"], type=pa.string())],
                    schema=schema,
                )
            )
        snap = TableSnapshot(
            description="s",
            physical_row_count=4,
            columns=(ColumnRef("c0", "only", ipc_path, "c0", pl.String()),),
            base_row_ids_path=None,
            total_rows=4,
            view_row_ids_path=None,
            visible_rows=4,
        )

        # 1) Single-column UTF-8 parity (csv.writer quotes empty single-column rows as "")
        out_u8 = tmp_path / "single_u8.csv"
        exporter.export_snapshot_to_csv(
            snap,
            CsvExportConfig(path=out_u8, encoding="utf-8", delimiter=";", line_terminator="\n"),
            store,
        )
        assert out_u8.read_bytes() == _reference_csv_bytes(
            ["only"],
            [[""], [None], ["hello"], ["日本語"]],
            delimiter=";",
            quote_char='"',
            line_terminator="\n",
            encoding="utf-8",
            strict_encoding=True,
            sanitize_formulas=False,
            include_header=True,
        )

        # 2) Strict CP1252 raises ExportEncodingError and cleans up .part file
        out_cp_strict = tmp_path / "cp_strict.csv"
        with pytest.raises(exporter.ExportEncodingError):
            exporter.export_snapshot_to_csv(
                snap,
                CsvExportConfig(
                    path=out_cp_strict,
                    encoding="cp1252",
                    delimiter=";",
                    line_terminator="\n",
                    strict_encoding=True,
                ),
                store,
            )
        assert not out_cp_strict.exists()
        assert not list(tmp_path.glob("*.part"))

        # 3) Non-strict CP1252 replaces unrepresentable chars cleanly
        out_cp_repl = tmp_path / "cp_repl.csv"
        exporter.export_snapshot_to_csv(
            snap,
            CsvExportConfig(
                path=out_cp_repl,
                encoding="cp1252",
                delimiter=";",
                line_terminator="\n",
                strict_encoding=False,
            ),
            store,
        )
        assert out_cp_repl.read_bytes() == _reference_csv_bytes(
            ["only"],
            [[""], [None], ["hello"], ["日本語"]],
            delimiter=";",
            quote_char='"',
            line_terminator="\n",
            encoding="cp1252",
            strict_encoding=False,
            sanitize_formulas=False,
            include_header=True,
        )

        # 4) QUOTE_NONE fallback preserves backslashes without Python _format_csv_cell overhead
        ipc2 = store.next_path("paths")
        schema2 = pa.schema([pa.field("c0", pa.string()), pa.field("c1", pa.int64())])
        with store.create_writer(ipc2, schema2) as w2:
            w2.write_batch(
                pa.RecordBatch.from_arrays(
                    [
                        pa.array(["C:\\Users\\a", None, "=1+1"], type=pa.string()),
                        pa.array([1, None, -5], type=pa.int64()),
                    ],
                    schema=schema2,
                )
            )
        snap2 = TableSnapshot(
            description="p",
            physical_row_count=3,
            columns=(
                ColumnRef("c0", "path", ipc2, "c0", pl.String()),
                ColumnRef("c1", "val", ipc2, "c1", pl.Int64()),
            ),
            base_row_ids_path=None,
            total_rows=3,
            view_row_ids_path=None,
            visible_rows=3,
        )
        out_nq = tmp_path / "quote_none.csv"
        exporter.export_snapshot_to_csv(
            snap2,
            CsvExportConfig(
                path=out_nq,
                encoding="utf-8",
                delimiter=";",
                quote_char="",
                line_terminator="\n",
                sanitize_formulas=False,
            ),
            store,
        )
        assert out_nq.read_text(encoding="utf-8") == "path;val\nC:\\Users\\a;1\n;\n=1+1;-5\n"


def test_export_utf8_polars_fast_path_throughput(tmp_path: Path) -> None:
    """Polars UTF-8 export fast-path achieves high throughput (> 50 MB/s even on slow CI)."""
    n_cols = 20
    n_rows = BATCH_SIZE
    with TempStore(temp_root=tmp_path / "tmp", memory_mode="auto") as store:
        ipc_path = store.next_path("bench")
        fields = [pa.field(f"c{i}", pa.string()) for i in range(n_cols)]
        schema = pa.schema(fields)
        col_arr = pa.array([f"value_{r:08d}_payload_text" for r in range(n_rows)], type=pa.string())
        with store.create_writer(ipc_path, schema) as w:
            w.write_batch(pa.RecordBatch.from_arrays([col_arr] * n_cols, schema=schema))

        cols = tuple(
            ColumnRef(f"c{i}", f"col_{i}", ipc_path, f"c{i}", pl.String()) for i in range(n_cols)
        )
        snap = TableSnapshot(
            description="bench",
            physical_row_count=n_rows,
            columns=cols,
            base_row_ids_path=None,
            total_rows=n_rows,
            view_row_ids_path=None,
            visible_rows=n_rows,
        )
        out_csv = tmp_path / "bench_out.csv"
        t0 = time.perf_counter()
        exporter.export_snapshot_to_csv(
            snap,
            CsvExportConfig(path=out_csv, encoding="utf-8", delimiter=";", line_terminator="\n"),
            store,
        )
        elapsed = max(1e-6, time.perf_counter() - t0)
        size_mb = out_csv.stat().st_size / (1024 * 1024)
        mb_per_s = size_mb / elapsed
        assert size_mb > 25.0
        assert mb_per_s > 50.0, f"Polars UTF-8 export too slow: {mb_per_s:.1f} MB/s"


# ---------------------------------------------------------------------------
# 2. Sorted Spilled Multi-Batch Export (No O(B^2) Disk Read Thrashing)
# ---------------------------------------------------------------------------


def test_sorted_spilled_export_avoids_quadratic_thrashing_and_cleans_buckets(
    tmp_path: Path,
) -> None:
    """Sorted eco export across 4 spilled batches reads each source batch once (4, not 16)."""
    num_batches = 4
    n_rows = num_batches * BATCH_SIZE
    with CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco") as eng:
        store = eng._temp_store  # noqa: SLF001
        ipc_path = store.next_path("base")
        schema = pa.schema([pa.field("c0", pa.int64()), pa.field("c1", pa.string())])
        # Key = (row_id * 2654435761) % n_rows -> uniformly scattered across all 4 batches!
        with store.create_writer(ipc_path, schema, force_disk=True) as w:
            for b in range(num_batches):
                start = b * BATCH_SIZE
                ids = np.arange(start, start + BATCH_SIZE, dtype=np.int64)
                keys = (ids * np.int64(7919)) % np.int64(n_rows)
                vals = pa.array([f"r{int(i)}" for i in ids], type=pa.string())
                w.write_batch(
                    pa.RecordBatch.from_arrays(
                        [pa.array(keys, type=pa.int64()), vals], schema=schema
                    )
                )

        snap = TableSnapshot(
            description="sorted_spill",
            physical_row_count=n_rows,
            columns=(
                ColumnRef("c0", "key", ipc_path, "c0", pl.Int64()),
                ColumnRef("c1", "label", ipc_path, "c1", pl.String()),
            ),
            base_row_ids_path=None,
            total_rows=n_rows,
            view_row_ids_path=None,
            visible_rows=n_rows,
        )
        # Build a scattered sorted view_row_ids_path directly (key == 0, 1, 2, ..., n_rows-1)
        all_ids = np.arange(n_rows, dtype=np.uint32)
        all_keys = (all_ids.astype(np.int64) * np.int64(7919)) % np.int64(n_rows)
        sorted_pids = all_ids[np.argsort(all_keys, kind="stable")]
        view_path, view_cnt = _arrow_utils.write_row_id_chunks(
            (sorted_pids[i : i + BATCH_SIZE] for i in range(0, n_rows, BATCH_SIZE)),
            store,
            prefix="view",
        )
        assert view_cnt == n_rows
        sorted_snap = TableSnapshot(
            description="sorted",
            physical_row_count=n_rows,
            columns=snap.columns,
            base_row_ids_path=None,
            total_rows=n_rows,
            view_row_ids_path=view_path,
            visible_rows=n_rows,
            active_sorts=(SortSpec("c0"),),
        )
        overlay = EditOverlay(
            {
                "c1": {
                    int(sorted_pids[0]): "FIRST_EDITED",
                    int(sorted_pids[-1]): "LAST_EDITED",
                }
            }
        )

        # Spy on get_columns_batch calls specifically against the source base IPC file
        orig_get_cols = store.get_columns_batch
        base_reads = 0

        def _spy_get_cols(
            path: Path, batch_idx: int, col_names: Any, *, use_cache: bool = True
        ) -> Any:
            nonlocal base_reads
            if path == ipc_path:
                base_reads += 1
            return orig_get_cols(path, batch_idx, col_names, use_cache=use_cache)

        store.get_columns_batch = _spy_get_cols  # type: ignore[method-assign]
        try:
            out_csv = tmp_path / "sorted_out.csv"
            exporter.export_snapshot_to_csv(
                sorted_snap,
                CsvExportConfig(path=out_csv, delimiter=";", line_terminator="\n"),
                store,
                only_visible=True,
                overlay=overlay,
            )
        finally:
            store.get_columns_batch = orig_get_cols  # type: ignore[method-assign]

        # Must read each of the 4 source batches exactly ONCE (not 4 * 4 = 16!)
        assert base_reads == num_batches

        # Verify exact sorted output order + overlay values
        with open(out_csv, encoding="utf-8") as fh:
            header = fh.readline().strip()
            assert header == "key;label"
            first = fh.readline().strip()
            assert first == "0;FIRST_EDITED"
            last_line = ""
            count = 1
            prev_k = 0
            for ln in fh:
                count += 1
                last_line = ln.strip()
                if count <= 100 or count >= n_rows - 5:
                    k = int(last_line.split(";", 1)[0])
                    assert k >= prev_k
                    prev_k = k
            assert count == n_rows
            assert last_line == f"{n_rows - 1};LAST_EDITED"

        # Zero leftover temporary export_bkt_*.arrow files
        assert not list(store.session_dir.glob("export_bkt_*.arrow"))

        # Cancellation mid-bucketed-export cleans up all temp buckets and .part files
        token = CancelToken()
        token.cancel()
        out_cancel = tmp_path / "cancelled.csv"
        with pytest.raises(OperationCancelledError):
            exporter.export_snapshot_to_csv(
                sorted_snap,
                CsvExportConfig(path=out_cancel, delimiter=";", line_terminator="\n"),
                store,
                only_visible=True,
                cancel=token,
            )
        assert not out_cancel.exists()
        assert not list(store.session_dir.glob("export_bkt_*.arrow"))


# ---------------------------------------------------------------------------
# 3. Strict-EOL Mismatch (CancelToken, str.find() & No Double Full-Scan)
# ---------------------------------------------------------------------------


def test_strict_eol_mismatch_cancel_str_find_and_no_double_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_file_has_strict_eol_mismatch respects CancelToken, handles quotes, and is not repeated."""
    # 1) Quoted multiline LF inside strict CRLF file -> NOT a mismatch
    quoted_ok = tmp_path / "quoted_ok.csv"
    body = "a;b\r\n" + ('"line1\nline2";24" Monitor\r\n' * 3_000) + '"a""b\nc";end\r\n'
    quoted_ok.write_bytes(body.encode("utf-8"))
    cfg_crlf = CsvImportConfig(
        path=quoted_ok, delimiter=";", quote_char='"', line_terminator="\r\n"
    )
    assert importer._file_has_strict_eol_mismatch(quoted_ok, cfg_crlf) is False  # noqa: SLF001

    # 2) Cooperative CancelToken aborts immediately
    token = CancelToken()
    token.cancel()
    with pytest.raises(OperationCancelledError):
        importer._file_has_strict_eol_mismatch(quoted_ok, cfg_crlf, cancel=token)  # noqa: SLF001

    # 3) Unquoted bare LF inside strict CRLF file past 64 KB prefix -> mismatch == True,
    #    and Gang-1 -> Gang-2 fallback calls _file_has_strict_eol_mismatch AT MOST ONCE!
    mismatch_csv = tmp_path / "mismatch_crlf.csv"
    pad_rows = "k;v\r\n" + ("1234567890;abcdefghij\r\n" * 3_200)
    mismatch_csv.write_bytes((pad_rows + "x;y\nz;w\r\n").encode("utf-8"))
    cfg_mm = CsvImportConfig(
        path=mismatch_csv, delimiter=";", quote_char='"', line_terminator="\r\n", all_as_text=True
    )

    calls = 0
    orig_fn = importer._file_has_strict_eol_mismatch  # noqa: SLF001

    def _counting_eol_check(*args: Any, **kwargs: Any) -> bool:
        nonlocal calls
        calls += 1
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(importer, "_file_has_strict_eol_mismatch", _counting_eol_check)
    with TempStore(temp_root=tmp_path / "t_mm", memory_mode="eco") as store:
        snap = importer.import_csv_to_ipc(cfg_mm, store, memory_mode="eco")
        assert snap.total_rows == 3_201  # "x;y\nz;w" kept as single row under strict CRLF!
        assert calls == 1


# ---------------------------------------------------------------------------
# 4. CP1252 / Latin-1 Gang-1 PyArrow Streaming, Fallback & Gang-2 Vectorization
# ---------------------------------------------------------------------------


def test_cp1252_gang1_pyarrow_streaming_and_invalid_byte_fallback(tmp_path: Path) -> None:
    """Clean CP1252 CSV uses Gang-1 PyArrow streaming; invalid byte falls back to Gang-2."""
    # Clean CP1252 file with German umlauts & Euro sign
    clean_cp = tmp_path / "clean_cp1252.csv"
    lines = ["id;stadt;preis"] + [f"{i:05d};München Straße {i};€{i},50" for i in range(2_500)]
    clean_cp.write_bytes(("\r\n".join(lines) + "\r\n").encode("cp1252"))

    cfg_clean = CsvImportConfig(
        path=clean_cp, encoding="cp1252", delimiter=";", line_terminator="\r\n", all_as_text=True
    )
    backend, _ = importer._choose_fast_import_backend(  # noqa: SLF001
        cfg_clean, clean_cp, clean_cp.stat().st_size, "eco"
    )
    assert backend == "pyarrow"

    with CsvEngine(temp_root=tmp_path / "t1", memory_mode="eco") as eng:
        snap = eng.load_csv(cfg_clean)
        assert snap.total_rows == 2_500
        page = eng.fetch_page(0, 3)
        assert page["c0"] == ["00000", "00001", "00002"]
        assert page["c1"][0] == "München Straße 0"
        assert page["c2"][0] == "€0,50"
        assert eng.last_import_diagnostics.decoding_error_count == 0

    # Invalid CP1252 byte (0x81) AFTER the 64 KB prefix -> Gang-1 aborts & Gang-2 replaces cleanly
    bad_cp = tmp_path / "bad_cp1252.csv"
    good_part = ("a;b\r\n" + ("1;Müller\r\n" * 8_000)).encode("cp1252")
    assert len(good_part) > 65_536
    bad_cp.write_bytes(good_part + b"2;bad\x81byte\r\n")

    cfg_bad = CsvImportConfig(
        path=bad_cp, encoding="cp1252", delimiter=";", line_terminator="\r\n", all_as_text=True
    )
    with CsvEngine(temp_root=tmp_path / "t2", memory_mode="eco") as eng2:
        snap2 = eng2.load_csv(cfg_bad)
        assert snap2.total_rows == 8_001
        tail = eng2.fetch_page(8_000, 1)
        assert tail["c1"] == ["bad\ufffdbyte"]
        assert eng2.last_import_diagnostics.decoding_error_count >= 1


def test_read_fast_import_first_row_limit_and_gang2_vectorized_numeric_overrides(
    tmp_path: Path,
) -> None:
    """_read_fast_import_first_row enforces cap + cancel; Gang-2 vectorizes numeric overrides."""
    # 1) Byte limit + cancel on _read_fast_import_first_row
    huge_line = tmp_path / "huge_line.csv"
    huge_line.write_text("a" * 2048 + "\n1;2\n", encoding="utf-8")
    cfg_hl = CsvImportConfig(path=huge_line, delimiter=";")
    row, _ml, _nuls = importer._read_fast_import_first_row(cfg_hl, huge_line, max_bytes=512)  # noqa: SLF001
    assert row is None

    token = CancelToken()
    token.cancel()
    with pytest.raises(OperationCancelledError):
        importer._read_fast_import_first_row(cfg_hl, huge_line, cancel=token)  # noqa: SLF001

    # 2) Gang-2 vectorized numeric overrides (> 1,024 rows) with unparsable cells -> overlay
    n_rows = 1_500
    rows_g2 = [["i_col", "f_col", "n_col"]]
    for r in range(n_rows):
        if r == 10:
            rows_g2.append(["bad_int", "bad_flt", "bad_num"])
        elif r == 1_200:
            rows_g2.append([str(r), "1,25", "3,5"])
        else:
            rows_g2.append([str(r), f"{r},5", str(r)])

    cfg_g2 = CsvImportConfig(
        path=tmp_path / "virtual.csv",
        delimiter=";",
        all_as_text=False,
        column_types={0: "integer", 1: "float", 2: "number"},
    )
    overrides: dict[str, dict[int, str]] = {}
    with TempStore(temp_root=tmp_path / "t_g2", memory_mode="eco") as store:
        snap = importer.import_row_iterator_to_ipc(
            iter(rows_g2),
            cfg_g2,
            store,
            unparsable_overrides_out=overrides,
        )
        assert snap.total_rows == n_rows
        assert snap.columns[0].dtype == pl.Int64
        assert snap.columns[1].dtype == pl.Float64
        assert snap.columns[2].dtype == pl.Float64
        assert overrides["c0"] == {10: "bad_int"}
        assert overrides["c1"] == {10: "bad_flt"}
        assert overrides["c2"] == {10: "bad_num"}
        data = exporter.read_columns_for_physical_ids(
            snap.columns, [0, 10, 1_200], store, overlay=EditOverlay(overrides)
        )
        assert data["c0"] == [0, "bad_int", 1_200]
        assert data["c1"] == [0.5, "bad_flt", 1.25]
        assert data["c2"] == [0.0, "bad_num", 3.5]


# ---------------------------------------------------------------------------
# 5. Sniffer str.find() Parity
# ---------------------------------------------------------------------------


def test_sniffer_advance_quote_state_and_parse_csv_record_parity() -> None:
    """str.find()-accelerated advance_quote_state and _parse_csv_record match RFC-4180 + quirks."""
    assert sniffer._parse_csv_record('"a""b";"c;d";24" Monitor;tail', ";", '"') == [  # noqa: SLF001
        'a"b',
        "c;d",
        '24" Monitor',
        "tail",
    ]
    assert sniffer._parse_csv_record('"quoted"extra;next;', ";", '"') == [  # noqa: SLF001
        "quotedextra",
        "next",
        "",
    ]
    assert sniffer.advance_quote_state('a;"unclosed', ";", '"') == (True, False)
    assert sniffer.advance_quote_state('continued""still', ";", '"', True, False) == (True, False)
    assert sniffer.advance_quote_state('closed";', ";", '"', True, False) == (False, True)
    assert sniffer.advance_quote_state('24" Monitor;ok', ";", '"') == (False, False)
    # Explicit CRLF: bare LF does NOT reset at_field_start, CRLF DOES
    assert sniffer.advance_quote_state('a\n"not_quoted', ";", '"', line_terminator="\r\n") == (
        False,
        False,
    )
    assert sniffer.advance_quote_state('a\r\n"quoted', ";", '"', line_terminator="\r\n") == (
        True,
        False,
    )


# ---------------------------------------------------------------------------
# 6. JSON, XML & Spreadsheet Single-Pass Streaming
# ---------------------------------------------------------------------------


def test_json_single_pass_streaming_schema_drift_and_huge_int_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """JSON/NDJSON imports stream in a single pass, handle Batch-1 drift & >64-bit ints."""
    # 1) JSON array with late schema drift across Batch 1 + >53-bit int -> exactly 1 pass!
    jpath = tmp_path / "drift.json"
    recs: list[dict[str, Any]] = [
        {"id": 9007199254740993 + i, "price": 1.25 + i, "meta": {"tag": f"t{i}"}}
        for i in range(25)
    ]
    recs[-1]["late_col"] = "appeared_in_batch_2"
    jpath.write_text(json.dumps(recs), encoding="utf-8")

    iter_calls = 0
    orig_iter = json_importer._iter_records  # noqa: SLF001

    def _spy_iter(*args: Any, **kwargs: Any) -> Any:
        nonlocal iter_calls
        iter_calls += 1
        return orig_iter(*args, **kwargs)

    monkeypatch.setattr(json_importer, "_iter_records", _spy_iter)
    diags: list[ImportDiagnostics] = []
    with TempStore(temp_root=tmp_path / "tj", memory_mode="eco") as store:
        snap = json_importer.import_json_to_ipc(
            CsvImportConfig(path=jpath, all_as_text=True),
            store,
            batch_size=10,
            diagnostics_out=diags,
        )
        assert iter_calls == 1
        assert snap.total_rows == 25
        assert [c.name for c in snap.columns] == ["id", "price", "meta.tag", "late_col"]
        assert diags[0].has_jagged_rows is False
        rows = exporter.read_columns_for_physical_ids(snap.columns, range(25), store)
        assert rows["c0"][0] == "9007199254740993"
        assert rows["c3"][0] in ("", None)
        assert rows["c3"][24] == "appeared_in_batch_2"

    # 2) >64-bit JSON integer triggers seamless use_float=False retry without data loss
    huge_json = tmp_path / "huge_int.json"
    huge_json.write_text(
        '[{"big": 123456789012345678901234567890, "v": 1.5}]', encoding="utf-8"
    )
    with TempStore(temp_root=tmp_path / "tj2", memory_mode="eco") as store2:
        snap2 = json_importer.import_json_to_ipc(
            CsvImportConfig(path=huge_json, all_as_text=True), store2
        )
        data2 = exporter.read_columns_for_physical_ids(snap2.columns, [0], store2)
        assert data2["c0"] == ["123456789012345678901234567890"]
        assert data2["c1"] == ["1.5"]


def test_xml_single_pass_streaming_and_mid_subtree_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """XML imports stream in 1 pass, preserve drift/namespaces/tail, and cancel on end-events."""
    xpath = tmp_path / "drift.xml"
    items = []
    for i in range(25):
        extra = "<Late>batch2</Late>" if i == 24 else ""
        items.append(
            f'  <ns:Item id="{i}"><ns:Name>n{i}</ns:Name>'
            f"<ns:Note>a<b>b</b>tail</ns:Note>{extra}</ns:Item>"
        )
    xpath.write_text(
        '<ns:Export xmlns:ns="http://ex.test">\n' + "\n".join(items) + "\n</ns:Export>\n",
        encoding="utf-8",
    )

    iter_calls = 0
    orig_iter = xml_importer._iter_records  # noqa: SLF001

    def _spy_xml_iter(*args: Any, **kwargs: Any) -> Any:
        nonlocal iter_calls
        iter_calls += 1
        return orig_iter(*args, **kwargs)

    monkeypatch.setattr(xml_importer, "_iter_records", _spy_xml_iter)
    diags: list[ImportDiagnostics] = []
    with TempStore(temp_root=tmp_path / "tx", memory_mode="eco") as store:
        snap = xml_importer.import_xml_to_ipc(
            CsvImportConfig(path=xpath, all_as_text=True),
            store,
            batch_size=10,
            diagnostics_out=diags,
        )
        assert iter_calls == 1
        assert snap.total_rows == 25
        assert [c.name for c in snap.columns] == [
            "@id",
            "Name",
            "Note/#text",
            "Note/b",
            "Late",
        ]
        assert diags[0].has_jagged_rows is False
        rows = exporter.read_columns_for_physical_ids(snap.columns, range(25), store)
        assert rows["c2"][0] == "a; tail"
        assert rows["c4"][24] == "batch2"

    # Cancellation inside a non-matching subtree with > 4,096 end events
    big_skip = tmp_path / "big_skip.xml"
    big_skip.write_text(
        "<Root><Noise>"
        + ("<x/>" * 5_000)
        + "</Noise><Item><A>1</A></Item><Item><A>2</A></Item></Root>",
        encoding="utf-8",
    )
    token = CancelToken()
    token.cancel()
    with (
        TempStore(temp_root=tmp_path / "tx2", memory_mode="eco") as store2,
        pytest.raises(OperationCancelledError),
    ):
        xml_importer.import_xml_to_ipc(
            CsvImportConfig(path=big_skip, xml_record_path="Root/Item"),
            store2,
            cancel=token,
        )


def test_spreadsheet_single_pass_streaming_no_scan_extent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spreadsheet import iterates sheet.iter_rows() exactly once (no _scan_extent 2nd pass)."""
    iter_calls = 0

    class _CountingSheet:
        def __init__(self) -> None:
            self.height = 15
            self._rows: list[list[Any]] = [
                [None, None, None],  # leading blank row
                [None, "h1", "h2", None],  # indented header at col 1
                [None, "v0", "w0", None],
                [None, None, None, None],  # interior blank row (must be kept!)
                [None, "v2", "w2", "late_extra"],  # wider row
                [None, None, None, None],  # trailing blank row (must be dropped!)
            ]

        def iter_rows(self) -> Any:
            nonlocal iter_calls
            iter_calls += 1
            return iter(self._rows)

    class _CountingWorkbook:
        sheet_names = ["S1"]

        def get_sheet_by_name(self, _name: str) -> _CountingSheet:
            return _CountingSheet()

        def close(self) -> None:
            pass

    fake_xlsx = tmp_path / "single_pass.xlsx"
    fake_xlsx.write_bytes(b"PK\x03\x04")
    monkeypatch.setattr(spreadsheet, "_open_workbook", lambda _p: _CountingWorkbook())
    diags: list[ImportDiagnostics] = []
    with TempStore(temp_root=tmp_path / "ts", memory_mode="eco") as store:
        snap = spreadsheet.import_spreadsheet_to_ipc(
            CsvImportConfig(path=fake_xlsx, all_as_text=True),
            store,
            batch_size=2,
            diagnostics_out=diags,
        )
        assert iter_calls == 1
        assert snap.total_rows == 3
        assert len(snap.columns) == 3
        assert snap.columns[0].name == "h1"
        assert snap.columns[1].name == "h2"
        assert diags[0].has_jagged_rows is False
        rows = exporter.read_columns_for_physical_ids(snap.columns, [0, 1, 2], store)
        assert rows["c0"] == ["v0", "", "v2"]
        assert rows["c1"] == ["w0", "", "w2"]
        assert rows["c2"][2] == "late_extra"
