"""Phase 52c regression tests: numeric/date precision, import/sniffer parity, sidecar cleanup."""

from __future__ import annotations

import codecs
import datetime as dt
import re
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pyarrow as pa
import pytest

from csv_editor.engine import dates, exporter, importer, jagged_repair, mojibake, numbers, sniffer
from csv_editor.engine.importers import spreadsheet
from csv_editor.engine.jagged_repair import ColumnRepairRule, JaggedRepairConfig
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    CancelToken,
    ColumnRef,
    ColumnTypeConversionConfig,
    CsvImportConfig,
    DateConversionConfig,
    OperationCancelledError,
    TableSnapshot,
)

# ---------------------------------------------------------------------------
# 1. > 2^53 Integer Precision in numbers.py & jagged_repair.py
# ---------------------------------------------------------------------------


def test_numbers_scalar_and_expr_preserve_over_53bit_integers_with_separators_and_dot_zero() -> (
    None
):
    exact = 9_007_199_254_740_993  # 2^53 + 1 (rounds to ...992 in IEEE 754 float64)
    neg_exact = -9_007_199_254_740_993

    # Scalar parsers must NOT round through float()
    assert numbers.parse_number_scalar("9,007,199,254,740,993", "dot") == exact
    assert isinstance(numbers.parse_number_scalar("9,007,199,254,740,993", "dot"), int)
    assert numbers.parse_number_scalar("9,007,199,254,740,993", "auto") == exact
    assert numbers.parse_number_scalar("9.007.199.254.740.993", "comma") == exact
    assert numbers.parse_number_scalar("-9.007.199.254.740.993", "comma") == neg_exact

    # Integral .0 / ,0 decimals > 2^53 must stay exact int when allow_large_int_as_float=False
    assert numbers.parse_number_scalar("9007199254740993.0", "dot") == exact
    assert numbers.parse_number_scalar("9007199254740993.00", "auto") == exact
    assert numbers.parse_number_scalar("9,007,199,254,740,993.0", "dot") == exact
    assert numbers.parse_number_scalar("9.007.199.254.740.993,0", "comma") == exact
    assert numbers.parse_number_scalar("9.007.199.254.740.993,00", "auto") == exact
    assert numbers.parse_number_scalar("9007199254740993,0", "auto") == exact

    assert numbers.parse_int_scalar("9,007,199,254,740,993", "dot") == exact
    assert numbers.parse_int_scalar("9.007.199.254.740.993", "comma") == exact
    assert numbers.parse_int_scalar("9007199254740993.0", "dot") == exact
    assert numbers.parse_int_scalar("9.007.199.254.740.993,0", "comma") == exact
    assert numbers.parse_int_scalar("9007199254740993,0", "auto") == exact

    # Non-zero fractional > 2^52 must NOT falsely parse as Int64 via float.is_integer()
    assert numbers.parse_int_scalar("9007199254740993.5", "dot") is None
    assert numbers.parse_int_scalar("9.007.199.254.740.993,5", "comma") is None

    # > INT64_MAX with thousands separators or .0/,0 must trigger oversize_int guard -> None
    assert numbers.parse_number_scalar("99,999,999,999,999,999,999", "dot") is None
    assert numbers.parse_number_scalar("99,999,999,999,999,999,999", "auto") is None
    assert numbers.parse_number_scalar("99.999.999.999.999.999.999", "comma") is None
    assert numbers.parse_number_scalar("99.999.999.999.999.999.999,0", "comma") is None
    assert numbers.parse_number_scalar("99999999999999999999.0", "auto") is None
    assert numbers.parse_int_scalar("99,999,999,999,999,999,999", "dot") is None

    # Vectorized Polars expressions (dot & comma)
    df_us = pl.DataFrame(
        {
            "v": [
                "9,007,199,254,740,993",
                "9007199254740993.0",
                "9007199254740993.5",
                "99,999,999,999,999,999,999",
                "99999999999999999999.0",
                "1e3",
            ]
        }
    )
    res_us = df_us.select(
        numbers.build_parse_int_expr(pl.col("v"), "dot").alias("i"),
        numbers.build_parse_float_expr(pl.col("v"), "dot").alias("f"),
    )
    assert res_us["i"].to_list() == [exact, exact, None, None, None, 1000]
    assert res_us["f"][3] is None
    assert res_us["f"][4] is None

    df_de = pl.DataFrame(
        {
            "v": [
                "9.007.199.254.740.993",
                "9.007.199.254.740.993,0",
                "9.007.199.254.740.993,5",
                "99.999.999.999.999.999.999",
                "99.999.999.999.999.999.999,0",
            ]
        }
    )
    res_de = df_de.select(
        numbers.build_parse_int_expr(pl.col("v"), "comma").alias("i"),
        numbers.build_parse_float_expr(pl.col("v"), "comma").alias("f"),
    )
    assert res_de["i"].to_list() == [exact, exact, None, None, None]
    assert res_de["f"][3] is None
    assert res_de["f"][4] is None


def test_collapse_cells_and_shift_left_preserves_over_53bit_int64_with_float64(
    tmp_path: Path,
) -> None:
    """collapse_cells_and_shift_left_op promotes Int64 (>2^53) + Float64 to String losslessly."""
    big_id = 9_007_199_254_740_993
    with TempStore(temp_root=tmp_path / "tmp") as store:
        ipc_path = store.next_path("base")
        schema = pa.schema(
            [
                pa.field("c0", pa.string()),
                pa.field("c1", pa.string()),
                pa.field("c2", pa.int64()),
                pa.field("c3", pa.float64()),
            ]
        )
        n_rows = 20_005  # > 20_000 triggers streaming sidecar path
        c0 = pa.array(["a"] * n_rows, type=pa.string())
        c1 = pa.array(["b"] * n_rows, type=pa.string())
        c2 = pa.array([big_id] + [1] * (n_rows - 1), type=pa.int64())
        c3 = pa.array([1.5] + [None] * (n_rows - 1), type=pa.float64())
        with store.create_writer(ipc_path, schema) as w:
            w.write_batch(pa.RecordBatch.from_arrays([c0, c1, c2, c3], schema=schema))

        snap = TableSnapshot(
            description="test",
            physical_row_count=n_rows,
            columns=(
                ColumnRef("c0", "A", ipc_path, "c0", pl.String()),
                ColumnRef("c1", "B", ipc_path, "c1", pl.String()),
                ColumnRef("c2", "ID", ipc_path, "c2", pl.Int64()),
                ColumnRef("c3", "Extra", ipc_path, "c3", pl.Float64()),
            ),
            base_row_ids_path=None,
            total_rows=n_rows,
            view_row_ids_path=None,
            visible_rows=n_rows,
        )

        # Direct helper check: must widen to pa.string(), not pa.float64()
        common_t = jagged_repair._common_shifted_arrow_type(
            snap.columns[2:], force_string=False, overlay=EditOverlay(), temp_store=store
        )
        assert pa.types.is_string(common_t)

        res = jagged_repair.collapse_cells_and_shift_left_op(
            snap,
            EditOverlay(),
            {},
            store,
            mode="to_target_width",
            start_col_idx=0,
            target_col_count=3,
            scope="all",
            joiner=";",
        )
        assert res is not None
        new_snap, new_ov, _, modified, _ = res
        assert modified == 1
        # Column c1 receives shifted values from c2 (Int64 with big_id) & c3 (Float64) -> String
        assert new_snap.columns[1].dtype == pl.String()
        assert new_snap.columns[2].dtype == pl.String()
        row0 = exporter.read_columns_for_physical_ids(
            new_snap.columns, [0, 1], store, overlay=new_ov
        )
        assert row0["c0"][0] == "a;b"
        assert row0["c1"][0] == str(big_id)
        assert row0["c2"][0] == "1.5"
        assert row0["c2"][1] == "1"


# ---------------------------------------------------------------------------
# 2. Sniffer & Importer: Decimal Sep Detection, BOM-less UTF-16/32, CRLF Trim & Parity
# ---------------------------------------------------------------------------


def test_column_decimal_separator_in_preview_gang1_and_gang2(tmp_path: Path) -> None:
    """Ambiguous '1,234' with '2,500' is detected as US thousands (1234, 2500), not 1.234."""
    csv_path = tmp_path / "us_thousands.csv"
    csv_path.write_text(
        'item;amount;de_amt\nA;"1,234";"1.234,56"\nB;"2,500";"2.500"\n',
        encoding="utf-8",
    )

    cfg = CsvImportConfig(
        path=csv_path,
        encoding="utf-8",
        delimiter=";",
        quote_char='"',
        has_header=True,
        all_as_text=False,
        column_types={1: "number", 2: "number"},
    )

    # Preview
    sniff_res = sniffer.sniff_csv(csv_path, override=cfg)
    assert sniff_res.preview_rows[0][1] == "1234"
    assert sniff_res.preview_rows[1][1] == "2500"
    assert sniff_res.preview_rows[0][2] == "1234.56"
    assert sniff_res.preview_rows[1][2] == "2500"

    # Gang 1 Polars
    with TempStore(temp_root=tmp_path / "s_polars", memory_mode="turbo") as s1:
        with patch.object(
            importer, "_choose_fast_import_backend", return_value=("polars", False)
        ):
            snap1 = importer.import_csv_to_ipc(cfg, s1, memory_mode="turbo")
        d1 = exporter.read_columns_for_physical_ids(snap1.columns, range(2), s1)
        assert d1["c1"] == [1234, 2500]
        assert d1["c2"] == [1234.56, 2500.0]

    # Gang 1 PyArrow
    with TempStore(temp_root=tmp_path / "s_pa", memory_mode="turbo") as s2:
        with patch.object(
            importer, "_choose_fast_import_backend", return_value=("pyarrow", False)
        ):
            snap2 = importer.import_csv_to_ipc(cfg, s2, memory_mode="turbo")
        d2 = exporter.read_columns_for_physical_ids(snap2.columns, range(2), s2)
        assert d2["c1"] == [1234, 2500]
        assert d2["c2"] == [1234.56, 2500.0]

    # Gang 2 Python fallback
    with TempStore(temp_root=tmp_path / "s_g2", memory_mode="eco") as s3:
        with patch.object(
            importer, "_choose_fast_import_backend", return_value=(None, False)
        ):
            snap3 = importer.import_csv_to_ipc(cfg, s3, memory_mode="eco")
        d3 = exporter.read_columns_for_physical_ids(snap3.columns, range(2), s3)
        assert d3["c1"] == [1234, 2500]
        assert d3["c2"] == [1234.56, 2500.0]


@pytest.mark.parametrize("enc", ["utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be"])
def test_sniffer_detects_bomless_ascii_utf16_and_utf32(tmp_path: Path, enc: str) -> None:
    p = tmp_path / f"bomless_{enc}.csv"
    content = "id;name;city\n1;Alice;Berlin\n2;Bob;Munich\n"
    p.write_bytes(content.encode(enc))  # NO BOM!

    res = sniffer.sniff_csv(p)
    assert res.detected_config.encoding == enc
    assert res.preview_headers == ["id", "name", "city"]
    assert res.preview_rows[0] == ["1", "Alice", "Berlin"]
    assert res.had_encoding_replacements is False


def test_sniffer_utf8_with_isolated_nul_is_not_misdetected_as_utf16() -> None:
    raw = b"id;name;city\n1;Ali\x00ce;Berlin\n2;Bob;Hamburg\n"
    assert sniffer._detect_encoding(raw, is_truncated=False) == "utf-8"


def test_sniffer_trim_incomplete_last_line_strips_split_crlf_trailing_cr(tmp_path: Path) -> None:
    # Truncated right between '\r' and '\n' of a CRLF file
    trimmed = sniffer._trim_incomplete_last_line("a;b\r\n1;2\r\n3;4\r", is_truncated=True)
    assert trimmed == "a;b\r\n1;2\r\n"
    eol_opt, eol_disp = sniffer._detect_eol(trimmed)
    assert eol_opt == "\r\n"
    assert "CRLF" in eol_disp

    # End-to-end sniff_csv with sample_bytes slicing right after '\r'
    p = tmp_path / "split_crlf.csv"
    payload = b"a;b\r\n1;2\r\n3;4\r\n5;6\r\n"
    p.write_bytes(payload)
    cut_after_cr = payload.index(b"3;4\r") + 4  # ends with '\r', '\n' is next byte
    res = sniffer.sniff_csv(p, sample_bytes=cut_after_cr)
    assert res.detected_config.line_terminator == "\r\n"


def test_gang1_polars_pyarrow_and_gang2_empty_cells_bom_and_header_fallback_parity(
    tmp_path: Path,
) -> None:
    # 1. Unquoted empty cells with all_as_text=True must be "" across Polars, PyArrow, and Gang 2
    p_empty = tmp_path / "empty_cells.csv"
    p_empty.write_text('a;b;c\n1;;3\n4;"";6\n', encoding="utf-8")
    cfg_empty = CsvImportConfig(
        path=p_empty, encoding="utf-8", delimiter=";", quote_char='"', all_as_text=True
    )

    results: list[list[object]] = []
    for backend in ("polars", "pyarrow", None):
        with TempStore(temp_root=tmp_path / f"st_{backend}", memory_mode="turbo") as store:
            with patch.object(
                importer, "_choose_fast_import_backend", return_value=(backend, False)
            ):
                snap = importer.import_csv_to_ipc(cfg_empty, store, memory_mode="turbo")
            data = exporter.read_columns_for_physical_ids(snap.columns, range(2), store)
            results.append([data["c0"], data["c1"], data["c2"]])
    assert results[0] == results[1] == results[2] == [["1", "4"], ["", ""], ["3", "6"]]

    # 2. UTF-8 BOM stripping in Gang 2 when cfg.encoding == "utf-8" (matches Gang 1)
    p_bom = tmp_path / "utf8_bom.csv"
    p_bom.write_bytes(codecs.BOM_UTF8 + b"Name;Wert\nAlice;10\n")
    cfg_bom = CsvImportConfig(path=p_bom, encoding="utf-8", delimiter=";", all_as_text=True)
    with TempStore(temp_root=tmp_path / "st_bom_g2") as store:
        with patch.object(importer, "_choose_fast_import_backend", return_value=(None, False)):
            snap_bom = importer.import_csv_to_ipc(cfg_bom, store)
        assert [c.name for c in snap_bom.columns] == ["Name", "Wert"]

    # 3. Polars fast-import returns None when _read_fast_import_first_row exceeds 4 MiB (> None)
    with TempStore(temp_root=tmp_path / "st_hdr_fb", memory_mode="turbo") as store:
        with patch.object(
            importer, "_read_fast_import_first_row", return_value=(None, False, 0)
        ):
            fast = importer._try_polars_fast_import(
                cfg=cfg_empty,
                file_path=p_empty,
                total_bytes=p_empty.stat().st_size,
                temp_store=store,
                cancel=None,
                progress=lambda _p, _m: None,
                batch_size=1024,
                backend="polars",
            )
            assert fast is None

    # 4. Dynamic Batch-1+ overhang columns respect short_row_fill consistently
    rows_iter = [["a", "b"], ["1", "2"], ["3", "4"], ["5", "6", "EXTRA"], ["7", "8"]]
    cfg_oh = CsvImportConfig(path=p_empty, delimiter=";", has_header=True, all_as_text=True)

    with TempStore(temp_root=tmp_path / "st_oh_none") as store:
        snap_none = importer.import_row_iterator_to_ipc(
            iter(rows_iter), cfg_oh, store, batch_size=2, short_row_fill=None
        )
        d_none = exporter.read_columns_for_physical_ids(snap_none.columns, range(4), store)
        assert d_none["c2"] == [None, None, "EXTRA", None]

    with TempStore(temp_root=tmp_path / "st_oh_empty") as store:
        snap_empty = importer.import_row_iterator_to_ipc(
            iter(rows_iter), cfg_oh, store, batch_size=2, short_row_fill=""
        )
        d_empty = exporter.read_columns_for_physical_ids(snap_empty.columns, range(4), store)
        assert d_empty["c2"] == ["", "", "EXTRA", ""]


# ---------------------------------------------------------------------------
# 3. Dates, Spreadsheet Date Formatter, Sidecar Cleanup & Jagged-Repair Edge Cases
# ---------------------------------------------------------------------------


def test_q_token_boundaries_in_dates_and_jagged_regex() -> None:
    assert dates.translate_calc_date_pattern("Q JJJJ") == "Q__CSV_ED_Q__ %Y"
    assert dates.translate_calc_date_pattern("JJJJ-Q") == "%Y-Q__CSV_ED_Q__"
    assert dates.translate_calc_date_pattern("Quartal Q JJJJ") == "Quartal Q__CSV_ED_Q__ %Y"
    assert dates.translate_calc_date_pattern("FAQ YYYY-MM-DD") == "FAQ %Y-%m-%d"
    assert dates.translate_calc_date_pattern("Q1 YYYY") == "Q1 %Y"

    rx_q = re.compile(jagged_repair.date_pattern_to_regex("Quartal Q JJJJ"))
    assert rx_q.match("Quartal Q3 2024") is not None
    assert rx_q.match("Q3uartal Q3 2024") is None

    rx_faq = re.compile(jagged_repair.date_pattern_to_regex("FAQ YYYY-MM-DD"))
    assert rx_faq.match("FAQ 2024-05-01") is not None
    assert rx_faq.match("FAQ2 2024-05-01") is None


def test_resolve_column_date_mode_mixed_iso_with_eu_and_us() -> None:
    mixed_eu = ["2024-03-15", "15.03.2024", "05.04.2024"]
    mode_eu = dates.resolve_column_date_mode(mixed_eu, "auto_dmy")
    assert mode_eu == "auto_dmy"
    out_eu, _ = dates.convert_series_date_format(
        pl.Series("d", mixed_eu, dtype=pl.String),
        source_mode=mode_eu,
        target_format="JJJJ-MM-TT",
    )
    assert out_eu.to_list() == ["2024-03-15", "2024-03-15", "2024-04-05"]

    mixed_us = ["2024-03-15", "03/15/2024", "04/05/2024"]
    mode_us = dates.resolve_column_date_mode(mixed_us, "auto_dmy")
    assert mode_us == "auto_mdy"
    out_us, _ = dates.convert_series_date_format(
        pl.Series("d", mixed_us, dtype=pl.String),
        source_mode=mode_us,
        target_format="JJJJ-MM-TT",
    )
    assert out_us.to_list() == ["2024-03-15", "2024-03-15", "2024-04-05"]

    # Pure MDY / DMY without ISO still lock strictly
    assert dates.resolve_column_date_mode(["03/15/2024", "04/05/2024"], "auto_dmy") == "mdy"
    assert dates.resolve_column_date_mode(["15.03.2024", "05.04.2024"], "auto_dmy") == "dmy"


def test_build_date_series_fn_supports_mm_dd_yyyy_dash() -> None:
    fn = dates.build_date_series_fn(["01-15-2024", "01-16-2024"])
    assert fn is not None
    assert fn(2) == "01-17-2024"
    assert fn(17) == "02-01-2024"

    fn_month = dates.build_date_series_fn(["01-31-2024", "02-29-2024"])
    assert fn_month is not None
    assert fn_month(2) == "03-31-2024"


def test_spreadsheet_make_date_formatter_german_months_and_quarter() -> None:
    d_mar = dt.date(2024, 3, 15)
    d_dec = dt.datetime(2024, 12, 31, 0, 0)
    d_oct = dt.date(2024, 10, 5)

    fmt_full = spreadsheet._make_date_formatter("MMMM JJJJ")
    assert fmt_full(d_mar) == "März 2024"
    assert fmt_full(d_dec) == "Dezember 2024"
    assert fmt_full(d_oct) == "Oktober 2024"

    fmt_abbr = spreadsheet._make_date_formatter("TT. MMM JJJJ")
    assert fmt_abbr(d_mar) == "15. Mär 2024"
    assert fmt_abbr(d_dec) == "31. Dez 2024"
    assert fmt_abbr(d_oct) == "05. Okt 2024"

    fmt_q = spreadsheet._make_date_formatter("Q JJJJ")
    assert fmt_q(d_mar) == "Q1 2024"
    assert fmt_q(d_dec) == "Q4 2024"
    assert fmt_q(d_oct) == "Q4 2024"


def test_multi_column_ops_cleanup_sidecars_on_cancel(tmp_path: Path) -> None:
    """Cancelling on column 2 must remove sidecars already written for column 1."""
    csv_path = tmp_path / "multi.csv"
    csv_path.write_text(
        "c0;c1\n"
        "MÃ¼ller;12,50\n"
        "KÃ¶ln;34,50\n",
        encoding="utf-8",
    )
    with TempStore(temp_root=tmp_path / "tmp") as store:
        snap = importer.import_csv_to_ipc(
            CsvImportConfig(path=csv_path, encoding="utf-8", delimiter=";", all_as_text=True),
            store,
        )
        base_count = store.in_memory_file_count + store.spilled_file_count
        base_disk = set(store.session_dir.glob("*.arrow"))

        def _assert_no_leaked_sidecars() -> None:
            assert store.in_memory_file_count + store.spilled_file_count == base_count
            assert set(store.session_dir.glob("*.arrow")) == base_disk

        # 1. mojibake.repair_column_mojibake_op cancels after col 0 completes
        tok_m = CancelToken()

        def _prog_m(_pct: int, msg: str) -> None:
            if "c0" in msg:
                tok_m.cancel()

        with pytest.raises(OperationCancelledError):
            mojibake.repair_column_mojibake_op(
                snap,
                mojibake.MojibakeRepairConfig(
                    col_ids=["c0", "c1"], encode_as="cp1252", decode_as="utf-8"
                ),
                EditOverlay(),
                store,
                cancel=tok_m,
                progress=_prog_m,
            )
        _assert_no_leaked_sidecars()

        # 2. dates.apply_date_conversion_op cancels after col 0 completes
        tok_d = CancelToken()

        def _prog_d(_pct: int, msg: str) -> None:
            if "c0" in msg:
                tok_d.cancel()

        with pytest.raises(OperationCancelledError):
            dates.apply_date_conversion_op(
                snap,
                store,
                EditOverlay(),
                DateConversionConfig(col_ids=["c0", "c1"], target_format="JJJJ-MM-TT"),
                progress=_prog_d,
                cancel=tok_d,
            )
        _assert_no_leaked_sidecars()

        # 3. numbers.apply_column_type_conversion_op cancels after col 0 completes
        tok_n = CancelToken()

        def _prog_n(_pct: int, msg: str) -> None:
            if "c0" in msg:
                tok_n.cancel()

        with pytest.raises(OperationCancelledError):
            numbers.apply_column_type_conversion_op(
                snap,
                store,
                EditOverlay(),
                ColumnTypeConversionConfig(col_ids=["c0", "c1"], target_type="number"),
                progress=_prog_n,
                cancel=tok_n,
            )
        _assert_no_leaked_sidecars()


def test_jagged_repair_cutoff_ambiguous_cache_compat_and_decimal_thousands(
    tmp_path: Path,
) -> None:
    # 1. Solver cutoff with 1 found solution marks row as "ambiguous" instead of "repaired"
    p_cut = tmp_path / "cutoff.csv"
    p_cut.write_text("a;b;c\n1;2;3\n1;x;y;z;w;v;u;2;3\n", encoding="utf-8")
    imp_cfg = CsvImportConfig(path=p_cut, encoding="utf-8", delimiter=";", has_header=True)
    rep_cfg = JaggedRepairConfig(
        column_rules=(
            ColumnRepairRule(col_idx=0, is_freetext=True),
            ColumnRepairRule(col_idx=1, is_freetext=True),
            ColumnRepairRule(col_idx=2, is_freetext=True),
        ),
        ambiguity_policy="keep_raw",
    )
    # With _MAX_SOLVER_STEPS=4, solver finds 1st match and hits cutoff before proving uniqueness
    with patch.object(jagged_repair, "_MAX_SOLVER_STEPS", 4):
        prev = jagged_repair.preview_jagged_repair(imp_cfg, rep_cfg)
    assert prev.summary.ambiguous_count == 1
    assert prev.summary.repaired_count == 0
    assert prev.items[0].status == "ambiguous"
    assert "1+" in prev.items[0].reason

    # 2. preview_jagged_repair with expected_col_count=None does NOT reuse stale 5-col cache
    p_cache = tmp_path / "cache_width.csv"
    p_cache.write_text("a;b;c\n1;2;3\n4;5;6;7\n", encoding="utf-8")
    cfg_c = CsvImportConfig(path=p_cache, encoding="utf-8", delimiter=";", has_header=True)
    stale_cache = jagged_repair.load_raw_csv_preview_cache(cfg_c, expected_col_count=5)
    assert len(stale_cache.headers) == 5
    assert stale_cache.expected_col_count == 5

    res_auto = jagged_repair.preview_jagged_repair(
        cfg_c, JaggedRepairConfig(expected_col_count=None), raw_cache=stale_cache
    )
    assert len(res_auto.headers) == 3
    assert res_auto.headers == ("a", "b", "c")

    # 3. "decimal" anchor accepts DE & US thousands separators, rejects dates & invalid grouping
    pat, err = jagged_repair.compile_anchor_rule(
        ColumnRepairRule(col_idx=0, anchor_kind="decimal")
    )
    assert err is None and pat is not None
    for good in (
        "123",
        "-45.67",
        "+45,67",
        ".5",
        ",5",
        "1.234,56",
        "-1.234.567,89",
        "1.234.567",
        "1,234.56",
        "+1,234,567.89",
        "1,234,567",
    ):
        assert pat.match(good) is not None, f"Should match decimal anchor: {good!r}"
    for bad in ("12.03.2024", "12.34,56", "1.2.3,4", "abc", "1,23,45"):
        assert pat.match(bad) is None, f"Should reject decimal anchor: {bad!r}"
