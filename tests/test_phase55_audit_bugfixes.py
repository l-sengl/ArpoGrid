"""Phase 55 regression tests covering 55a–55e audit bugfixes."""

from __future__ import annotations

import zipfile
from pathlib import Path

import polars as pl
import pytest

from csv_editor.engine import (
    _expression_ops,
    _jagged_quotes,
    _ops_filter_sort,
    _ops_find_replace,
    dates,
    formulas,
    numbers,
)
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.importers import json_importer, spreadsheet
from csv_editor.engine.importers.spreadsheet import SpreadsheetImportError
from csv_editor.engine.jagged_repair import read_raw_csv_snippet
from csv_editor.engine.sniffer import _parse_csv_record_with_strict_flag, iter_csv_rows_explicit_eol
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    CancelToken,
    CsvImportConfig,
    OperationCancelledError,
    SortSpec,
)

# ---------------------------------------------------------------------------
# 55a: Jagged Repair & Quote-Modul
# ---------------------------------------------------------------------------


def test_55a_measurement_quote_after_closed_quote_not_stripped() -> None:
    raw = '10,"Monitor",24"'
    spans = _jagged_quotes.parse_record_with_spans(raw, ",", '"')
    fields = [sp.parsed_value for sp in spans]
    val, used_q = _jagged_quotes.reconstruct_freetext_span(
        fields,
        1,
        2,
        joiner=",",
        quote_char='"',
        raw_record=raw,
        spans=spans,
    )
    assert used_q is False
    assert val == 'Monitor,24"'


def test_55a_unclosed_quote_guard_replays_continuation_lines(tmp_path: Path) -> None:
    # Line 2 has an unclosed quote, followed by normal lines exceeding max_unclosed_record_bytes.
    lines = ["id,text\n", '1,"unclosed start\n']
    lines.extend(f"{i},ok_{i:04d}_{'x' * 60}\n" for i in range(2, 60))
    csv_path = tmp_path / "unclosed_guard.csv"
    csv_path.write_text("".join(lines), encoding="utf-8")

    cfg = CsvImportConfig(path=csv_path, delimiter=",", quote_char='"', line_terminator="auto")
    stats = _jagged_quotes.QuoteStreamStats()
    with _jagged_quotes.open_weg2_strict_csv_records(
        cfg,
        quote_stats=stats,
        max_raw_record_bytes=1024,
        max_unclosed_record_bytes=2048,
    ) as recs:
        rows = list(recs)

    assert stats.unclosed_quote_detected is True
    # Every physical line must be preserved without silent row loss between 1 KB and 2 KB!
    assert len(rows) == len(lines)
    assert rows[0][0] == ["id", "text"]
    assert rows[1][3] is True  # unclosed quote line flagged
    assert rows[-1][0][0] == "59"


def test_55a_explicit_eol_has_offsets_progress_and_ram_guard(tmp_path: Path) -> None:
    lines = ["id,text\r\n", '1,"unclosed\r\n']
    lines.extend(f"{i},row_{i:04d}_{'y' * 60}\r\n" for i in range(2, 50))
    csv_path = tmp_path / "explicit_crlf.csv"
    csv_path.write_bytes("".join(lines).encode("utf-8"))

    cfg = CsvImportConfig(path=csv_path, delimiter=",", quote_char='"', line_terminator="\r\n")
    stats = _jagged_quotes.QuoteStreamStats()
    with _jagged_quotes.open_weg2_strict_csv_records(
        cfg,
        quote_stats=stats,
        max_raw_record_bytes=1024,
        max_unclosed_record_bytes=2048,
    ) as recs:
        rows = list(recs)

    assert stats.unclosed_quote_detected is True
    assert len(rows) == len(lines)
    assert rows[0][1] == 0
    assert rows[1][1] == len("id,text\r\n")
    assert rows[-1][1] > rows[1][1]
    assert rows[-1][0][0] == "49"


def test_55a_ebcdic_and_stateful_encodings_not_ascii_compatible() -> None:
    for enc in ("cp037", "cp500", "iso-2022-jp", "utf-7", "utf-16-le"):
        assert _jagged_quotes._is_ascii_compatible_encoding(enc) is False
    assert _jagged_quotes._is_ascii_compatible_encoding("utf-8") is True
    assert _jagged_quotes._is_ascii_compatible_encoding("cp1252") is True


def test_55a_cp1252_leading_high_bytes_preserved_in_raw_snippet(tmp_path: Path) -> None:
    csv_path = tmp_path / "cp1252.csv"
    # Euro sign (0x80) and Pound sign (0xA3) in CP1252 are in 0x80..0xBF
    raw = "col1,col2\r\n€100,£50\r\n§1,°C\r\n".encode("cp1252")
    csv_path.write_bytes(raw)
    cfg = CsvImportConfig(path=csv_path, delimiter=",", encoding="cp1252")
    row2_off = raw.index(b"\xa7")  # §1
    snip = read_raw_csv_snippet(cfg, source_line=3, start_byte_offset=row2_off)
    assert "€100" in snip.raw_text
    assert "£50" in snip.raw_text
    assert "§1" in snip.raw_text


# ---------------------------------------------------------------------------
# 55b: TempStore, Lifecycle, OOC & Ops
# ---------------------------------------------------------------------------


def test_55b_next_path_pinned_in_staging_scope_survives_gc(tmp_path: Path) -> None:
    with TempStore(temp_root=tmp_path) as ts:
        with ts.staging_scope():
            p = ts.next_path(prefix="sidecar")
            # Simulated concurrent unlocked GC before create_writer(p)
            ts.release_unreferenced(set())
            assert p in ts._tracked_files  # noqa: SLF001


def test_55b_polars_ooc_query_guards_spill_dir_cleanup(tmp_path: Path) -> None:
    with TempStore(temp_root=tmp_path) as ts:
        spill_file = ts.polars_temp_dir / "active_spill.tmp"
        spill_file.write_bytes(b"active")
        with ts.polars_ooc_query():
            ts.release_unreferenced(set())
            assert spill_file.exists()
        ts.release_unreferenced(set())
        assert not spill_file.exists()


def test_55b_whitespace_only_run_then_dates_sorts_without_arrow_invalid(tmp_path: Path) -> None:
    csv_path = tmp_path / "ws_dates.csv"
    rows = ["id,dt\n"]
    rows.extend(f"{i},   \n" for i in range(100))
    rows.extend(f"{100 + i},2025-01-{(i % 28) + 1:02d}\n" for i in range(100))
    csv_path.write_text("".join(rows), encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "ts", memory_mode="eco") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=",", all_as_text=True))
        sorted_snap = engine.apply_filters_and_sort(
            [], [SortSpec(col_id=snap.columns[1].col_id, descending=False)]
        )
        assert sorted_snap.visible_rows == 200


def test_55b_normalize_selection_blocks_large_stepped_slice_fast(tmp_path: Path) -> None:
    csv_path = tmp_path / "stepped.csv"
    csv_path.write_text("a\n" + "\n".join(str(i) for i in range(20_000)) + "\n", encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "ts") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path))
        cid = snap.columns[0].col_id
        segs = _ops_find_replace._normalize_selection_blocks(  # noqa: SLF001
            snap, [(slice(0, 20_000, 2), [cid])]
        )
        assert len(segs) == 10_000


def test_55b_parse_int64_bound_exact_over_2_53() -> None:
    assert _ops_filter_sort._parse_int64_bound("9007199254740993.5") == (  # noqa: SLF001
        9007199254740993,
        True,
    )
    assert _ops_filter_sort._parse_int64_bound("9007199254740993,5") == (  # noqa: SLF001
        9007199254740993,
        True,
    )
    # Huge exponent does not hang or overflow
    bound = _ops_filter_sort._parse_int64_bound("1e1000000")  # noqa: SLF001
    assert bound is not None and bound[0] > (1 << 62)


# ---------------------------------------------------------------------------
# 55c: Zahlen, Datum, Importer & Sniffer
# ---------------------------------------------------------------------------


def test_55c_int64_min_no_abs_overflow_and_decimal_outlier() -> None:
    # INT64_MIN must widen to string when mixed with float, never wrap on .abs()
    assert numbers.parse_int_scalar("-9223372036854775808") == -(1 << 63)
    assert numbers.parse_int_scalar("9007199254740993e0") == 9007199254740993
    assert numbers.parse_number_scalar("9" * 5000) is None
    assert numbers.parse_int_scalar("9" * 5000 + ".0") is None

    # Single outlier "0.5" in German column must not corrupt "1.234" to 1.234
    de_col = ["1.234", "2.345", "1.234,56", "0.5"]
    assert numbers.detect_column_decimal_separator(de_col) == "comma"


def test_55c_json_truncated_tail_stays_standard_json() -> None:
    for sample in (
        '[{"a": 1, "b": tru',
        '[{"a": 1, "b": "hello\\u00',
        '[{"a": 1, "b": 12.',
        '[{"a": 1, "b": -1e',
    ):
        assert json_importer._starts_as_valid_standard_json(sample, truncated=True) is True


def test_55c_dates_auto_ymd_and_8digit_validation() -> None:
    # 2-digit German dates must NOT be misread as YY.MM.DD in auto_ymd
    s = pl.Series("d", ["31.01.24", "10.12.24"])
    out = dates.build_parse_datetime_expr("d", "auto_ymd")
    parsed = pl.DataFrame({"d": s}).select(out.alias("d"))["d"].to_list()
    assert parsed[0].year == 2024 and parsed[0].month == 1 and parsed[0].day == 31
    assert parsed[1].year == 2024 and parsed[1].month == 12 and parsed[1].day == 10

    # Bogus 8-digit integer must not soften strict dmy locking
    assert dates.resolve_column_date_mode(["12345678", "15.03.2024"], "auto_dmy") == "dmy"


def test_55c_spreadsheet_not_implemented_and_sniffer_unquoted_quote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Deflate64 / NotImplementedError mapped cleanly to SpreadsheetImportError
    xlsx = tmp_path / "deflate64.xlsx"
    with zipfile.ZipFile(xlsx, "w") as zf:
        zf.writestr("xl/workbook.xml", "<workbook/>")

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise NotImplementedError("compression type 9 (deflate64)")

    monkeypatch.setattr(spreadsheet, "_open_untrusted_zip_member", _boom)
    with pytest.raises(SpreadsheetImportError):
        spreadsheet._validate_zip_spreadsheet_safety(xlsx)  # noqa: SLF001

    # Unquoted field containing quote char is flagged in _parse_csv_record_with_strict_flag
    fields, had_err = _parse_csv_record_with_strict_flag('1,24" Monitor,3', ",", '"')
    assert fields == ["1", '24" Monitor', "3"]
    assert had_err is True

    # iter_csv_rows_explicit_eol RAM guard preserves rows after unclosed quote
    chunks = iter(['1,"unclosed\r\n' + "".join(f"{i},ok_{'z' * 50}\r\n" for i in range(2, 40))])
    out_rows = list(
        iter_csv_rows_explicit_eol(
            chunks, ",", '"', "\r\n", yield_raw=True, max_unclosed_bytes=1024
        )
    )
    assert len(out_rows) == 39
    assert out_rows[0][2] is True
    assert out_rows[-1][0][0] == "39"


# ---------------------------------------------------------------------------
# 55d: Expressions, Sandbox, Formeln & Autofill
# ---------------------------------------------------------------------------


def test_55d_sandbox_guards_and_exact_round(tmp_path: Path) -> None:
    # Indirect pad_start bypass blocked
    with pytest.raises(ValueError):
        _expression_ops.build_polars_expr_from_text(
            '[f(5000) for f in [c("A").str.pad_start]][0]', ()
        )

    # perm(10000) blocked against MAX_SAFE_FACTORIAL
    with pytest.raises(ValueError):
        _expression_ops._safe_perm(10_000)  # noqa: SLF001

    # {m,m} and ? ReDoS patterns blocked
    with pytest.raises(ValueError):
        _expression_ops._validate_safe_regex_pattern("(a+){2,2}")  # noqa: SLF001
    with pytest.raises(ValueError):
        _expression_ops._validate_safe_regex_pattern("(a?a)+$")  # noqa: SLF001

    # Stateful Polars ops blocked
    for bad in (
        'c("A").fill_null(strategy="forward")',
        'c("A").sort()',
        'c("A").reverse()',
        'c("A").rolling_skew(3)',
        'c("A").rolling_kurtosis(3)',
        'c("A").interpolate_by("B")',
    ):
        with pytest.raises(ValueError):
            _expression_ops.build_polars_expr_from_text(bad, ())

    # Exact ROUND without 3e-16 nudge
    assert formulas._calc_round(1.0049999999999997, 2) == 1.0  # noqa: SLF001
    assert formulas._calc_round(1.005, 2) == 1.01  # noqa: SLF001

    # preview_expression respects CancelToken
    csv_path = tmp_path / "prev_cancel.csv"
    csv_path.write_text("a\n1\n2\n", encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "ts") as engine:
        engine.load_csv(CsvImportConfig(path=csv_path))
        tok = CancelToken()
        tok.cancel()
        with pytest.raises(OperationCancelledError):
            engine.preview_expression("=A1+1", "calc", cancel=tok)


# ---------------------------------------------------------------------------
# 55e: UI helpers & crash_log
# ---------------------------------------------------------------------------


def test_55e_standard_filter_quoted_spaces_and_crash_log(tmp_path: Path) -> None:
    from csv_editor import crash_log
    from csv_editor.ui.dialogs.standard_filter_dialog import _parse_set_values_text

    assert _parse_set_values_text('"  foo  "; " "; bar') == ("  foo  ", " ", "bar")

    log_path = tmp_path / "crash.log"
    log_path.write_text("x" * 200, encoding="utf-8")
    crash_log.enable_fault_handler(log_path)
    assert crash_log.rotate_crash_log(log_path, max_bytes=100, max_backups=2) is True
    assert log_path.with_name("crash.log.1").exists()
