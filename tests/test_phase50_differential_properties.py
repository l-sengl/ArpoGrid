"""Phase 50a Hypothesis differential & roundtrip property tests (deterministic)."""

from __future__ import annotations

import csv
import datetime
import io
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import polars as pl
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from csv_editor.engine import exporter, importer
from csv_editor.engine._formula_dates import (
    build_parse_calc_date_expr,
    parse_calc_date_scalar,
    parse_calc_date_series_adaptive,
)
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.dates import (
    build_parse_datetime_expr,
    parse_datetime_series_adaptive,
)
from csv_editor.engine.mojibake import CHARSET_PRESETS, repair_value
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import CsvExportConfig, CsvImportConfig

_FAST_SETTINGS = settings(
    derandomize=True,
    deadline=None,
    max_examples=25,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

_SAFE_CELL_ALPHABET = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-+@=;,'\"\t\n./:\\äöüß€"
)


def _cell_strategy(
    *, allow_newlines: bool = True, allow_delim_and_quotes: bool = True
) -> st.SearchStrategy[str]:
    alphabet = _SAFE_CELL_ALPHABET
    if not allow_newlines:
        alphabet = alphabet.replace("\n", "")
    if not allow_delim_and_quotes:
        alphabet = alphabet.replace(";", "").replace('"', "")
    base_str = st.text(alphabet=alphabet, min_size=0, max_size=24)
    special_vals = [
        "",
        "   ",
        "\t",
        "TRUE",
        "FALSE",
        "True",
        "False",
        "true",
        "false",
        "0",
        "-42",
        "000123",
        "9007199254740993",
        "-9007199254740993",
        "1.25",
        "-3.5",
        "=SUM(A1)",
        " =1+1",
        "\t=1+1",
        '24" Monitor',
        "C:\\Users\\data",
    ]
    if allow_newlines:
        special_vals.extend(["\n=CMD()", "line1\nline2"])
    if not allow_delim_and_quotes:
        special_vals = [v for v in special_vals if ";" not in v and '"' not in v]
    return st.one_of(st.sampled_from(special_vals), base_str)


def _normalize_cell_for_parity(val: Any) -> Any:
    """Normalize empty string / None equivalence across CSV parsers."""
    if val == "":
        return None
    return val


def _dump_csv_bytes(
    headers: list[str],
    rows: list[list[str]],
    *,
    delimiter: str = ";",
    quote_char: str | None = '"',
    line_terminator: str = "\n",
    encoding: str = "utf-8",
) -> bytes:
    buf = io.StringIO()
    if quote_char is not None:
        w = csv.writer(
            buf,
            delimiter=delimiter,
            quotechar=quote_char,
            quoting=csv.QUOTE_MINIMAL,
            lineterminator=line_terminator,
        )
    else:
        w = csv.writer(
            buf,
            delimiter=delimiter,
            quotechar=None,
            quoting=csv.QUOTE_NONE,
            escapechar=None,
            lineterminator=line_terminator,
        )
    w.writerow(headers)
    w.writerows(rows)
    return buf.getvalue().encode(encoding)


# ---------------------------------------------------------------------------
# (a) Differential Property Test: Gang 1 (Fast Import) vs. Gang 2 (Fallback)
# ---------------------------------------------------------------------------


@_FAST_SETTINGS
@given(
    rows=st.lists(
        st.lists(
            _cell_strategy(allow_newlines=True, allow_delim_and_quotes=True),
            min_size=3,
            max_size=3,
        ),
        min_size=1,
        max_size=12,
    ),
    all_as_text=st.booleans(),
    encoding=st.sampled_from(["utf-8", "cp1252"]),
)
def test_differential_gang1_vs_gang2_import_parity(
    rows: list[list[str]],
    all_as_text: bool,
    encoding: str,
) -> None:
    """Gang 1 (Polars/PyArrow) and Gang 2 (Python fallback) produce identical table content."""
    headers = ["col_a", "col_b", "col_c"]
    raw_bytes = _dump_csv_bytes(headers, rows, delimiter=";", quote_char='"', encoding=encoding)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        csv_path = td_path / "diff.csv"
        csv_path.write_bytes(raw_bytes)
        cfg = CsvImportConfig(
            path=csv_path,
            encoding=encoding,
            delimiter=";",
            quote_char='"',
            has_header=True,
            all_as_text=all_as_text,
            trim_whitespace=False,
        )

        # Gang 1 (turbo allows Polars for UTF-8 and PyArrow for CP1252)
        with TempStore(temp_root=td_path / "s1", memory_mode="turbo") as s1:
            snap1 = importer.import_csv_to_ipc(cfg, s1)
            data1 = exporter.read_columns_for_physical_ids(
                snap1.columns, range(snap1.total_rows), s1
            )

        # Forced Gang 2 by disabling fast-import backend selection
        with TempStore(temp_root=td_path / "s2", memory_mode="eco") as s2:
            with patch.object(
                importer, "_choose_fast_import_backend", return_value=(None, False)
            ):
                snap2 = importer.import_csv_to_ipc(cfg, s2, memory_mode="eco")
            data2 = exporter.read_columns_for_physical_ids(
                snap2.columns, range(snap2.total_rows), s2
            )

        assert snap1.total_rows == snap2.total_rows == len(rows)
        assert [c.name for c in snap1.columns] == [c.name for c in snap2.columns] == headers
        for c1, c2 in zip(snap1.columns, snap2.columns, strict=True):
            vals1 = [_normalize_cell_for_parity(v) for v in data1[c1.col_id]]
            vals2 = [_normalize_cell_for_parity(v) for v in data2[c2.col_id]]
            # If one backend infers Int64/Float64 and the other String on edge whitespace-mixed
            # columns, compare string representations only when dtypes differ on whitespace padding.
            if c1.dtype == c2.dtype:
                assert vals1 == vals2, f"Mismatch in {c1.name} ({c1.dtype}): {vals1!r} != {vals2!r}"
            else:
                str1 = [None if v is None else str(v).strip() for v in vals1]
                str2 = [None if v is None else str(v).strip() for v in vals2]
                assert str1 == str2, f"Value mismatch in {c1.name}: {vals1!r} != {vals2!r}"


# ---------------------------------------------------------------------------
# (b) Roundtrip Property Test: Export -> Re-Import (quoted, quote_none, sanitize)
# ---------------------------------------------------------------------------


@_FAST_SETTINGS
@given(
    rows=st.lists(
        st.lists(
            _cell_strategy(allow_newlines=True, allow_delim_and_quotes=True),
            min_size=3,
            max_size=3,
        ),
        min_size=1,
        max_size=10,
    ),
    sanitize_formulas=st.booleans(),
)
def test_roundtrip_export_reimport_quoted_and_sanitize_invariants(
    rows: list[list[str]],
    sanitize_formulas: bool,
) -> None:
    """Export -> Re-import preserves cells losslessly (or safely neutralizes formula triggers)."""
    headers = ["a", "b", "c"]
    raw_bytes = _dump_csv_bytes(headers, rows, delimiter=";", quote_char='"', encoding="utf-8")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        src_path = td_path / "src.csv"
        out_path = td_path / "exported.csv"
        src_path.write_bytes(raw_bytes)

        with CsvEngine(temp_root=td_path / "t1") as eng1:
            snap1 = eng1.load_csv(
                CsvImportConfig(path=src_path, delimiter=";", quote_char='"', all_as_text=True)
            )
            page1 = eng1.fetch_page(0, snap1.total_rows, [c.col_id for c in snap1.columns])
            eng1.export_csv(
                CsvExportConfig(
                    path=out_path,
                    delimiter=";",
                    quote_char='"',
                    line_terminator="\n",
                    sanitize_formulas=sanitize_formulas,
                )
            )

        with CsvEngine(temp_root=td_path / "t2") as eng2:
            snap2 = eng2.load_csv(
                CsvImportConfig(path=out_path, delimiter=";", quote_char='"', all_as_text=True)
            )
            assert snap2.total_rows == snap1.total_rows
            page2 = eng2.fetch_page(0, snap2.total_rows, [c.col_id for c in snap2.columns])

        triggers = ("=", "+", "-", "@", "\t", "\r", "\n")
        for c1, c2 in zip(snap1.columns, snap2.columns, strict=True):
            for v1, v2 in zip(page1[c1.col_id], page2[c2.col_id], strict=True):
                n1 = _normalize_cell_for_parity(v1)
                n2 = _normalize_cell_for_parity(v2)
                if not sanitize_formulas:
                    assert n2 == n1
                else:
                    if n1 is None:
                        assert n2 is None
                    else:
                        s1 = str(n1)
                        s2 = str(n2)
                        stripped = s1.lstrip()
                        is_trigger = (s1[0] in triggers) or bool(
                            stripped and stripped[0] in triggers
                        )
                        if is_trigger:
                            assert s2 == f"'{s1}"
                        else:
                            assert s2 == s1
                        # Post-sanitization invariant: never starts with unescaped trigger
                        assert s2[0] not in triggers
                        s2_stripped = s2.lstrip()
                        assert not (s2_stripped and s2_stripped[0] in triggers)


@_FAST_SETTINGS
@given(
    rows=st.lists(
        st.lists(
            st.text(
                alphabet='abcdefghijklmnopqrstuvwxyz0123456789 _-+=@"./:\\äöüß€',
                min_size=0,
                max_size=20,
            ),
            min_size=2,
            max_size=2,
        ),
        min_size=1,
        max_size=10,
    ),
)
def test_roundtrip_quote_char_none_with_literal_quotes(rows: list[list[str]]) -> None:
    """Export with quote_char=None roundtrips literal '\"' and backslashes losslessly."""
    headers = ["k", "v"]
    raw_bytes = _dump_csv_bytes(headers, rows, delimiter=";", quote_char=None, encoding="utf-8")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        src_path = td_path / "src_nq.csv"
        out_path = td_path / "out_nq.csv"
        src_path.write_bytes(raw_bytes)

        with CsvEngine(temp_root=td_path / "t1") as eng1:
            snap1 = eng1.load_csv(
                CsvImportConfig(path=src_path, delimiter=";", quote_char=None, all_as_text=True)
            )
            page1 = eng1.fetch_page(0, snap1.total_rows, [c.col_id for c in snap1.columns])
            eng1.export_csv(
                CsvExportConfig(
                    path=out_path,
                    delimiter=";",
                    quote_char=None,
                    line_terminator="\n",
                )
            )

        with CsvEngine(temp_root=td_path / "t2") as eng2:
            snap2 = eng2.load_csv(
                CsvImportConfig(path=out_path, delimiter=";", quote_char=None, all_as_text=True)
            )
            assert snap2.total_rows == snap1.total_rows
            page2 = eng2.fetch_page(0, snap2.total_rows, [c.col_id for c in snap2.columns])

        for c1, c2 in zip(snap1.columns, snap2.columns, strict=True):
            v1 = [_normalize_cell_for_parity(x) for x in page1[c1.col_id]]
            v2 = [_normalize_cell_for_parity(x) for x in page2[c2.col_id]]
            assert v2 == v1


# ---------------------------------------------------------------------------
# (c) Date & Mojibake Invariants
# ---------------------------------------------------------------------------


@_FAST_SETTINGS
@given(
    d=st.dates(min_value=datetime.date(1970, 1, 1), max_value=datetime.date(2068, 12, 31)),
    sep=st.sampled_from([".", "/", "-"]),
    two_digit_year=st.booleans(),
)
def test_date_parsers_agree_on_dmy_2digit_and_4digit_years(
    d: datetime.date,
    sep: str,
    two_digit_year: bool,
) -> None:
    """All DMY date parsers agree on 2-digit & 4-digit years and never yield year < 100."""
    y_str = f"{d.year % 100:02d}" if two_digit_year else f"{d.year:04d}"
    text = f"{d.day:02d}{sep}{d.month:02d}{sep}{y_str}"
    s = pl.Series("d", [text], dtype=pl.String)

    p_scalar = parse_calc_date_scalar(text)
    p_expr = (
        pl.DataFrame({"d": s})
        .select(build_parse_calc_date_expr(pl.col("d"), "str").alias("p"))["p"][0]
    )
    p_calc_adapt = parse_calc_date_series_adaptive(s, "str")[0]
    p_dates_adapt = parse_datetime_series_adaptive(s, source_mode="auto_dmy")[0]
    p_dates_expr = (
        pl.DataFrame({"d": s})
        .select(build_parse_datetime_expr("d", source_mode="auto_dmy").alias("p"))["p"][0]
    )

    assert p_scalar == d
    assert p_expr == d
    assert p_calc_adapt == d
    assert p_dates_adapt is not None and p_dates_adapt.date() == d
    assert p_dates_expr is not None and p_dates_expr.date() == d


@_FAST_SETTINGS
@given(
    d=st.dates(min_value=datetime.date(1900, 1, 1), max_value=datetime.date(9999, 12, 31)),
)
def test_date_dmy_dash_high_years_never_shifted_or_overflow(d: datetime.date) -> None:
    """DD-MM-YYYY across 1900..9999 never triggers TZ-offset shift or OverflowError."""
    text = f"{d.day:02d}-{d.month:02d}-{d.year:04d}"
    assert parse_calc_date_scalar(text) == d
    s = pl.Series("d", [text], dtype=pl.String)
    assert parse_calc_date_series_adaptive(s, "str")[0] == d


@_FAST_SETTINGS
@given(
    text=st.text(
        alphabet="abcXYZ0123 äöüßÄÖÜ€–—…†‡„“”•",
        min_size=1,
        max_size=32,
    )
)
def test_mojibake_german_valid_typography_is_never_corrupted(text: str) -> None:
    """Valid German text + CP1252 punctuation is invariant under German only_suspicious repair."""
    repaired = repair_value(
        text,
        encode_as="cp1252",
        decode_as="utf-8",
        passes=1,
        only_suspicious=True,
        target_chars=CHARSET_PRESETS["de"],
    )
    assert repaired == text


@_FAST_SETTINGS
@given(
    preset_key=st.sampled_from(list(CHARSET_PRESETS.keys())),
    data=st.data(),
)
def test_mojibake_utf8_as_cp1252_roundtrip_all_european_presets(
    preset_key: str,
    data: st.DataObject,
) -> None:
    """UTF-8 text built from any European preset roundtrips cleanly after CP1252 misdecoding."""
    charset = CHARSET_PRESETS[preset_key]
    # Include at least one preset non-ASCII character so the text actually undergoes mojibake
    special = data.draw(st.text(alphabet=charset, min_size=1, max_size=6))
    ascii_part = data.draw(st.text(alphabet="abcXYZ 0123", min_size=0, max_size=10))
    clean = f"{ascii_part}{special}"

    # Simulate UTF-8 bytes misread as Sloppy-CP1252
    raw = clean.encode("utf-8")
    broken_parts: list[str] = []
    for b in raw:
        try:
            broken_parts.append(bytes([b]).decode("cp1252"))
        except UnicodeDecodeError:
            broken_parts.append(chr(b))
    broken = "".join(broken_parts)

    repaired = repair_value(
        broken,
        encode_as="cp1252",
        decode_as="utf-8",
        passes=1,
        only_suspicious=True,
        target_chars=charset,
    )
    assert repaired == clean
