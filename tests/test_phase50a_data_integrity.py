"""Phase 50a regression tests: Import/Export, Date & Encoding data integrity."""

from __future__ import annotations

import datetime
from pathlib import Path

import polars as pl
import pyarrow as pa
import pytest
from PySide6.QtCore import QThreadPool

from csv_editor.engine import exporter, importer
from csv_editor.engine._formula_dates import (
    build_parse_calc_date_expr,
    parse_calc_date_scalar,
    parse_calc_date_series_adaptive,
)
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.dates import (
    DateConversionConfig,
    build_parse_datetime_expr,
    convert_series_date_format,
    parse_datetime_series_adaptive,
)
from csv_editor.engine.formulas import (
    FormulaCompiler,
    eval_batch_polars_expr,
    evaluate_calc_formula,
)
from csv_editor.engine.mojibake import (
    CHARSET_PRESET_LABELS,
    CHARSET_PRESETS,
    MojibakeRepairConfig,
    get_charset_preset_labels,
    repair_value,
)
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    ColumnRef,
    CsvExportConfig,
    CsvImportConfig,
    SortSpec,
    TableSnapshot,
)
from csv_editor.i18n import set_language
from csv_editor.ui.dialogs.mojibake_repair import MojibakeRepairDialog

# ---------------------------------------------------------------------------
# 1. Two-digit year separation (%Y vs %y) across dates.py & _formula_dates.py
# ---------------------------------------------------------------------------


def test_two_digit_years_parsed_as_modern_century_not_year_00xx() -> None:
    """'01.02.24' -> 2024-02-01 and '31.12.99' -> 1999-12-31 (never year 0024/0099/0001)."""
    samples = [
        "01.02.24",
        "31.12.99",
        "15.06.2024",
        "01/02/24",
        "31-12-99",
        "01.02.24 14:30",
        "2025-03-04",
    ]
    expected_iso = [
        "2024-02-01",
        "1999-12-31",
        "2024-06-15",
        "2024-02-01",
        "1999-12-31",
        "2024-02-01",
        "2025-03-04",
    ]
    expected_dates = [datetime.date.fromisoformat(x) for x in expected_iso]

    s = pl.Series("d", samples, dtype=pl.String)

    # Adaptive series parser (used by date conversion, sort, Calc)
    dt_adaptive = parse_datetime_series_adaptive(s, source_mode="auto_dmy")
    assert [d.date() if d is not None else None for d in dt_adaptive.to_list()] == expected_dates

    # Vectorized Polars expression (used by Import Wizard date_* overrides)
    dt_expr = (
        pl.DataFrame({"d": s})
        .select(build_parse_datetime_expr("d", source_mode="auto_dmy").alias("p"))["p"]
    )
    assert [d.date() if d is not None else None for d in dt_expr.to_list()] == expected_dates

    # Conversion output formatting
    out_s, changed = convert_series_date_format(
        s, source_mode="auto_dmy", target_format="JJJJ-MM-TT"
    )
    assert out_s.to_list() == expected_iso
    assert changed == len(samples) - 1  # '2025-03-04' unchanged

    # Format-hint reuse across 4-digit batch -> 2-digit batch -> 4-digit batch
    hint: list[str] = []
    b1 = parse_datetime_series_adaptive(
        pl.Series("d", ["15.06.2024", "16.06.2024"], dtype=pl.String),
        source_mode="auto_dmy",
        format_hint=hint,
    )
    assert hint == ["%d.%m.%Y"]
    assert [d.date() for d in b1.to_list()] == [
        datetime.date(2024, 6, 15),
        datetime.date(2024, 6, 16),
    ]
    b2 = parse_datetime_series_adaptive(
        pl.Series("d", ["01.02.24", "31.12.99"], dtype=pl.String),
        source_mode="auto_dmy",
        format_hint=hint,
    )
    assert [d.date() for d in b2.to_list()] == [
        datetime.date(2024, 2, 1),
        datetime.date(1999, 12, 31),
    ]

    # Calc date parsers (scalar, expr, adaptive)
    assert [parse_calc_date_scalar(v) for v in samples] == expected_dates
    calc_expr = (
        pl.DataFrame({"d": s})
        .select(build_parse_calc_date_expr(pl.col("d"), "str").alias("p"))["p"]
    )
    assert calc_expr.to_list() == expected_dates
    assert parse_calc_date_series_adaptive(s, "str").to_list() == expected_dates


def test_two_digit_years_chronological_sort_import_and_calc_formulas(tmp_path: Path) -> None:
    """Chronological sort, import date_dmy, and Calc =YEAR() handle 2-digit years accurately."""
    csv_path = tmp_path / "dates_2y.csv"
    csv_path.write_text(
        "id;datum\n1;01.02.24\n2;31.12.99\n3;15.06.2024\n4;05.01.2000\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "tmp1") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        d_cid = snap.columns[1].col_id

        # Chronological sort: 31.12.99 (1999) < 05.01.2000 < 01.02.24 (2024) < 15.06.2024
        eng.apply_filters_and_sort(
            filters=[], sorts=[SortSpec(col_id=d_cid, descending=False)]
        )
        sorted_vals = eng.fetch_page(0, 4, [d_cid])[d_cid]
        assert sorted_vals == ["31.12.99", "05.01.2000", "01.02.24", "15.06.2024"]

        # Calc formula =YEAR(B1) (both scalar & vectorized FormulaCompiler parity)
        eng.apply_filters_and_sort(filters=[], sorts=[])
        snap_cur = eng.current_snapshot
        assert snap_cur is not None
        overlay = eng._get_overlay_for(snap_cur)  # noqa: SLF001
        compiler = FormulaCompiler(snap_cur, overlay, eng._temp_store)  # noqa: SLF001
        compiled = compiler.try_compile("=YEAR(B1)", source_row=0)
        assert compiled is not None
        col_map = {c.col_id: c for c in snap_cur.columns}
        vec_years = eval_batch_polars_expr(
            compiled.expr,
            tuple(col_map[cid] for cid in compiled.referenced_col_ids),
            list(range(snap_cur.visible_rows)),
            overlay,
            eng._temp_store,  # noqa: SLF001
            err_expr=compiled.err_expr,
            normalize_int=compiled.normalize_int,
        )
        scalar_years = [
            evaluate_calc_formula(
                "=YEAR(B1)", snap_cur, overlay, eng._temp_store, row_shift=r  # noqa: SLF001
            )
            for r in range(snap_cur.visible_rows)
        ]
        assert vec_years == [2024, 1999, 2024, 2000]
        assert scalar_years == [2024, 1999, 2024, 2000]

        # Date conversion op
        eng.convert_date_format(
            DateConversionConfig(
                col_ids=[d_cid],
                source_mode="auto_dmy",
                target_format="JJJJ-MM-TT",
                in_place=True,
            )
        )
        assert eng.fetch_page(0, 4, [d_cid])[d_cid] == [
            "2024-02-01",
            "1999-12-31",
            "2024-06-15",
            "2000-01-05",
        ]

    # Import Wizard column type override date_dmy
    with CsvEngine(temp_root=tmp_path / "tmp2") as eng2:
        snap2 = eng2.load_csv(
            CsvImportConfig(
                path=csv_path,
                delimiter=";",
                all_as_text=False,
                column_types={1: "date_dmy"},
                import_date_target_format="JJJJ-MM-TT",
            )
        )
        assert eng2.fetch_page(0, 4, [snap2.columns[1].col_id])[snap2.columns[1].col_id] == [
            "2024-02-01",
            "1999-12-31",
            "2024-06-15",
            "2000-01-05",
        ]


# ---------------------------------------------------------------------------
# 2. Calc scalar date parser: DD-MM-YYYY > 2400 & 31-12-9999 without TZ misfire
# ---------------------------------------------------------------------------


def test_calc_scalar_date_parser_dmy_high_years_and_real_tz_offsets(tmp_path: Path) -> None:
    """'15-01-2500' -> 2500-01-15 (not +1 day) and '31-12-9999' does not raise OverflowError."""
    assert parse_calc_date_scalar("15-01-2500") == datetime.date(2500, 1, 15)
    assert parse_calc_date_scalar("31-12-9999") == datetime.date(9999, 12, 31)
    assert parse_calc_date_scalar("01-01-2400") == datetime.date(2400, 1, 1)
    assert parse_calc_date_scalar("28-02-9000") == datetime.date(9000, 2, 28)

    # Genuine ISO timestamps with TZ offset still normalize to UTC date properly
    assert parse_calc_date_scalar("2024-06-15T23:30:00-02:00") == datetime.date(2024, 6, 16)
    assert parse_calc_date_scalar("2024-06-15T00:30:00+02:00") == datetime.date(2024, 6, 14)
    assert parse_calc_date_scalar("2024-06-15T12:00:00.123456+0200") == datetime.date(2024, 6, 15)

    # Extreme boundary with TZ offset overflowing year 9999 returns None cleanly (no crash)
    assert parse_calc_date_scalar("9999-12-31T23:30:00-02:00") is None

    # End-to-end Calc formula evaluation in CsvEngine (scalar + vectorized)
    csv_path = tmp_path / "high_years.csv"
    csv_path.write_text("d;tag;jahr\n15-01-2500;;\n31-12-9999;;\n", encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        eng.set_cells(
            [
                (0, snap.columns[1].col_id, "=DAY(A1)"),
                (1, snap.columns[1].col_id, "=DAY(A2)"),
                (0, snap.columns[2].col_id, "=YEAR(A1)"),
                (1, snap.columns[2].col_id, "=YEAR(A2)"),
            ]
        )
        page = eng.fetch_page(0, 2, [snap.columns[1].col_id, snap.columns[2].col_id])
        assert page[snap.columns[1].col_id] == [15, 31]
        assert page[snap.columns[2].col_id] == [2500, 9999]


# ---------------------------------------------------------------------------
# 3. > 2 MiB CP1252 CSV with multiline quoted fields after 64 KB
# ---------------------------------------------------------------------------


def test_pyarrow_fast_import_large_cp1252_multiline_after_64kb(tmp_path: Path) -> None:
    """CP1252 CSV > 2 MiB with quoted multiline cells starting past 64 KB keeps exact row count."""
    csv_path = tmp_path / "large_cp1252_multiline.csv"
    # Build > 2.2 MiB of single-line CP1252 rows first (~110 KB before first multiline,
    # then > 2 MiB total with multiline rows right across the 2 MiB PyArrow block boundary).
    pad_text = "ÄÖÜß€_" + ("x" * 90)
    lines: list[str] = ["id;text"]
    expected_multiline: dict[int, str] = {}

    row_idx = 0
    # 2,000 single-line rows (~200 KB > 64 KB probe window)
    for _ in range(2_000):
        lines.append(f"{row_idx};{pad_text}")
        row_idx += 1

    # Multiline quoted row well past 64 KB
    ml1 = "Erste Zeile ÄÖÜ\nZweite Zeile ß€\nDritte Zeile"
    lines.append(f'{row_idx};"{ml1}"')
    expected_multiline[row_idx] = ml1
    row_idx += 1

    # Add rows until we approach and cross the 2 MiB boundary (~22,000 rows * ~104 bytes > 2.2 MiB)
    for i in range(22_000):
        if i in (18_500, 19_000, 19_500, 20_000, 20_500):
            ml = f"BoundaryRow {i} €\nLine B äöü\nLine C"
            lines.append(f'{row_idx};"{ml}"')
            expected_multiline[row_idx] = ml
        else:
            lines.append(f"{row_idx};{pad_text}")
        row_idx += 1

    payload = ("\r\n".join(lines) + "\r\n").encode("cp1252")
    assert len(payload) > 2 * 1024 * 1024
    csv_path.write_bytes(payload)

    expected_rows = row_idx
    with CsvEngine(temp_root=tmp_path / "tmp", memory_mode="turbo") as eng:
        snap = eng.load_csv(
            CsvImportConfig(
                path=csv_path,
                encoding="cp1252",
                delimiter=";",
                quote_char='"',
                all_as_text=True,
            )
        )
        assert snap.total_rows == expected_rows
        assert snap.physical_row_count == expected_rows
        id_cid, txt_cid = snap.columns[0].col_id, snap.columns[1].col_id
        for target_row, expected_text in expected_multiline.items():
            page = eng.fetch_page(target_row, 1, [id_cid, txt_cid])
            assert page[id_cid] == [str(target_row)]
            assert page[txt_cid] == [expected_text]


# ---------------------------------------------------------------------------
# 4. Polars Fast-Import Boolean-like string casing preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("memory_mode", ["turbo", "eco"])
def test_boolean_string_casing_preserved_with_all_as_text_false(
    tmp_path: Path, memory_mode: str
) -> None:
    """'TRUE'/'FALSE'/'True'/'False' keep exact casing under both Gang 1 and Gang 2."""
    csv_path = tmp_path / f"bool_casing_{memory_mode}.csv"
    csv_path.write_text(
        "id;flag1;flag2\n"
        "1;TRUE;True\n"
        "2;FALSE;False\n"
        "3;true;TRUE\n"
        "4;false;FALSE\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / f"tmp_{memory_mode}", memory_mode=memory_mode) as eng:
        snap = eng.load_csv(
            CsvImportConfig(
                path=csv_path,
                encoding="utf-8",
                delimiter=";",
                all_as_text=False,
            )
        )
        assert snap.columns[0].dtype == pl.Int64
        assert snap.columns[1].dtype == pl.String
        assert snap.columns[2].dtype == pl.String
        page = eng.fetch_page(0, 4, [c.col_id for c in snap.columns])
        assert page[snap.columns[1].col_id] == ["TRUE", "FALSE", "true", "false"]
        assert page[snap.columns[2].col_id] == ["True", "False", "TRUE", "FALSE"]


# ---------------------------------------------------------------------------
# 5. Gang-2 whitespace-only columns stay String (never Int64 -> NULL)
# ---------------------------------------------------------------------------


def test_whitespace_only_columns_inferred_as_string_not_int64(tmp_path: Path) -> None:
    """Pure whitespace columns ('   ', '\\t') infer as pa.string() in scalar & vectorized paths."""
    # Small (< 1024) scalar path
    assert pa.types.is_string(importer._infer_column_type(["   ", "\t", "  ", ""]))  # noqa: SLF001
    # Large (>= 1024) vectorized path
    assert pa.types.is_string(
        importer._infer_column_type(["   ", "\t"] * 600)  # noqa: SLF001
    )

    # End-to-end Gang-2 CSV import (line_terminator='\r' forces Gang-2 reliably)
    csv_path = tmp_path / "ws_cols.csv"
    csv_path.write_bytes(b"id;spaces;tabs\r1;   ;\t\r2;  ; \t \r")
    with CsvEngine(temp_root=tmp_path / "tmp", memory_mode="eco") as eng:
        snap = eng.load_csv(
            CsvImportConfig(
                path=csv_path,
                encoding="utf-8",
                delimiter=";",
                line_terminator="\r",
                all_as_text=False,
                trim_whitespace=False,
            )
        )
        assert snap.columns[0].dtype == pl.Int64
        assert snap.columns[1].dtype == pl.String
        assert snap.columns[2].dtype == pl.String
        page = eng.fetch_page(0, 2, [c.col_id for c in snap.columns])
        assert page[snap.columns[1].col_id] == ["   ", "  "]
        assert page[snap.columns[2].col_id] == ["\t", " \t "]


# ---------------------------------------------------------------------------
# 6. quote_char=None export with literal '"' ('24" Monitor')
# ---------------------------------------------------------------------------


def test_quote_none_export_preserves_literal_double_quote(tmp_path: Path) -> None:
    """quote_char=None exports '24\" Monitor' cleanly and still rejects delimiter in cells."""
    csv_path = tmp_path / "monitor.csv"
    csv_path.write_text('id;item;path\n1;24" Monitor;C:\\Users\\data\n', encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        eng.load_csv(
            CsvImportConfig(
                path=csv_path,
                delimiter=";",
                quote_char=None,
                all_as_text=True,
            )
        )
        out_path = tmp_path / "out_quote_none.csv"
        eng.export_csv(
            CsvExportConfig(
                path=out_path,
                delimiter=";",
                quote_char=None,
                line_terminator="\n",
            )
        )
        exported = out_path.read_text(encoding="utf-8")
        assert exported == 'id;item;path\n1;24" Monitor;C:\\Users\\data\n'

        # Delimiter inside cell under quote_char=None still fails with localized ValueError
        snap = eng.current_snapshot
        assert snap is not None
        eng.set_cells([(0, snap.columns[1].col_id, '24" ; Monitor')])
        with pytest.raises(ValueError):
            eng.export_csv(
                CsvExportConfig(
                    path=tmp_path / "out_bad.csv",
                    delimiter=";",
                    quote_char=None,
                    line_terminator="\n",
                )
            )


# ---------------------------------------------------------------------------
# 7. sanitize_formulas: keep typed numerics (-42) numeric, escape \n= & ' ='
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quote_char", ['"', None])
def test_sanitize_formulas_numeric_vs_text_triggers(
    tmp_path: Path, quote_char: str | None
) -> None:
    """sanitize_formulas=True keeps typed Int64/Float64 negative numbers numeric & escapes text."""
    with TempStore(temp_root=tmp_path / f"tmp_{quote_char is None}", memory_mode="auto") as store:
        ipc_path = store.next_path("base")
        schema = pa.schema(
            [
                pa.field("c0", pa.int64()),
                pa.field("c1", pa.float64()),
                pa.field("c2", pa.string()),
            ]
        )
        text_vals = (
            [" =1+1", "\t=SUM(A1)", "  +CMD()", "  -2+2", "  @A1", "   ", "normal"]
            if quote_char is None
            else ["\n=CMD()", " =1+1", "\t=SUM(A1)", "  +CMD()", "  -2+2", "   ", "normal"]
        )
        int_vals = [-42, -1, 0, 9007199254740993, -9007199254740993, 7, 123]
        flt_vals = [-3.5, -0.25, 0.0, 1.5, -99.75, 2.0, 4.25]
        with store.create_writer(ipc_path, schema) as w:
            w.write_batch(
                pa.RecordBatch.from_arrays(
                    [
                        pa.array(int_vals, type=pa.int64()),
                        pa.array(flt_vals, type=pa.float64()),
                        pa.array(text_vals, type=pa.string()),
                    ],
                    schema=schema,
                )
            )
        cols = (
            ColumnRef("c0", "num", ipc_path, "c0", pl.Int64()),
            ColumnRef("c1", "flt", ipc_path, "c1", pl.Float64()),
            ColumnRef("c2", "txt", ipc_path, "c2", pl.String()),
        )
        snap = TableSnapshot(
            description="t",
            physical_row_count=7,
            columns=cols,
            base_row_ids_path=None,
            total_rows=7,
            view_row_ids_path=None,
            visible_rows=7,
        )
        out_path = tmp_path / f"sanitized_{quote_char is None}.csv"
        exporter.export_snapshot_to_csv(
            snap,
            CsvExportConfig(
                path=out_path,
                delimiter=";",
                quote_char=quote_char,
                line_terminator="\n",
                sanitize_formulas=True,
            ),
            store,
        )
        raw = out_path.read_text(encoding="utf-8")
        # Typed negative numbers are NOT prefixed with "'"
        assert "-42;-3.5;" in raw
        assert "'-42" not in raw
        assert "'-3.5" not in raw
        assert "-9007199254740993;-99.75;" in raw

        # Text formula triggers ARE neutralized
        assert "' =1+1" in raw
        assert "'\t=SUM(A1)" in raw
        assert "'  +CMD()" in raw
        assert "'  -2+2" in raw
        if quote_char is not None:
            assert '"\'\n=CMD()"' in raw
        # Pure spaces remain untouched (not prefixed with "'")
        assert ";   \n" in raw


# ---------------------------------------------------------------------------
# 8. > 2^53 integer edit in Float64 column overlay export
# ---------------------------------------------------------------------------


def test_over_53bit_int_overlay_on_float64_export_no_rounding(tmp_path: Path) -> None:
    """Overlay int edit 9007199254740993 on Float64 column exports exact integer, never .0."""
    big_pos = 9007199254740993  # 2**53 + 1
    big_neg = -9007199254740993
    with TempStore(temp_root=tmp_path / "tmp", memory_mode="auto") as store:
        ipc_path = store.next_path("flt")
        schema = pa.schema([pa.field("c0", pa.float64())])
        with store.create_writer(ipc_path, schema) as w:
            w.write_batch(
                pa.RecordBatch.from_arrays(
                    [pa.array([1.5, 2.5, 3.5], type=pa.float64())],
                    schema=schema,
                )
            )
        cols = (ColumnRef("c0", "val", ipc_path, "c0", pl.Float64()),)
        snap = TableSnapshot(
            description="t",
            physical_row_count=3,
            columns=cols,
            base_row_ids_path=None,
            total_rows=3,
            view_row_ids_path=None,
            visible_rows=3,
        )
        overlay = EditOverlay({"c0": {0: big_pos, 2: big_neg}})
        out_path = tmp_path / "big_int_overlay.csv"
        exporter.export_snapshot_to_csv(
            snap,
            CsvExportConfig(
                path=out_path,
                delimiter=";",
                quote_char='"',
                line_terminator="\n",
            ),
            store,
            overlay=overlay,
        )
        lines = out_path.read_text(encoding="utf-8").splitlines()
        assert lines == ["val", "9007199254740993", "2.5", "-9007199254740993"]


# ---------------------------------------------------------------------------
# 9. Mojibake CP1252 typography protection & extended European presets
# ---------------------------------------------------------------------------


def test_mojibake_german_preset_preserves_valid_cp1252_typography() -> None:
    """Valid German text with CP1252 punctuation ('Ä–', 'Ä…', 'Ä†') is never corrupted."""
    protected_cases = [
        "Ä–",
        "Ä…",
        "Ä†",
        "Ä–Test",
        "Ä… Ende",
        "Ä† Hinweis",
        "Ä– und Ä… sowie Ä†",
        "Ö–Ü…ß“",
    ]
    for text in protected_cases:
        assert (
            repair_value(
                text,
                encode_as="cp1252",
                decode_as="utf-8",
                passes=1,
                only_suspicious=True,
                target_chars=CHARSET_PRESETS["de"],
            )
            == text
        )

    # Genuine German mojibake still repairs cleanly
    for clean in ("Müller", "Straße", "Österreich", "Übung", "Äpfel", "100 €"):
        broken = clean.encode("utf-8").decode("cp1252")
        assert (
            repair_value(
                broken,
                encode_as="cp1252",
                decode_as="utf-8",
                passes=1,
                only_suspicious=True,
                target_chars=CHARSET_PRESETS["de"],
            )
            == clean
        )


def test_mojibake_extended_european_presets_and_dialog_dropdown(
    qtbot, tmp_path: Path
) -> None:
    """Extended European presets exist in engine, locales (de/en), and MojibakeRepairDialog."""
    expected_keys = [
        "de",
        "fr",
        "es",
        "tr",
        "da_no",
        "sv_fi",
        "pl",
        "cs_sk",
        "pt",
        "it",
        "nl",
        "ru",
    ]
    assert list(CHARSET_PRESETS.keys()) == expected_keys
    assert set(CHARSET_PRESET_LABELS.keys()) == set(expected_keys)

    for lang in ("de", "en"):
        set_language(lang)
        labels = get_charset_preset_labels()
        assert set(labels.keys()) == set(expected_keys)
        for key, label in labels.items():
            assert label and not label.startswith("engine.mojibake."), f"{lang}/{key}: {label}"
    set_language("de")

    # Verify representative UTF-8-as-CP1252 repairs for new presets
    preset_samples: dict[str, list[str]] = {
        "tr": ["İstanbul", "Çağlar", "Şahin", "Güneş"],
        "da_no": ["København", "Århus", "Blåbær"],
        "sv_fi": ["Göteborg", "Malmö", "Åland"],
        "pl": ["Łódź", "Gdańsk", "Żółć"],
        "cs_sk": ["Příliš", "Košice", "Děčín"],
        "pt": ["São Paulo", "Coração", "Ação"],
        "it": ["Perché", "Città", "Così"],
        "nl": ["België", "Coördinatie", "Café"],
        "ru": ["Москва", "Центр", "день", "Привет"],
    }
    for key, clean_words in preset_samples.items():
        for word in clean_words:
            # Sloppy-CP1252 simulation (handles C1 gap bytes like 0x81/0x8D/0x8F/0x90/0x9D)
            raw = word.encode("utf-8")
            broken_chars: list[str] = []
            for b in raw:
                try:
                    broken_chars.append(bytes([b]).decode("cp1252"))
                except UnicodeDecodeError:
                    broken_chars.append(chr(b))
            broken = "".join(broken_chars)
            repaired = repair_value(
                broken,
                encode_as="cp1252",
                decode_as="utf-8",
                passes=1,
                only_suspicious=True,
                target_chars=CHARSET_PRESETS[key],
            )
            assert repaired == word, f"preset={key}: {broken!r} -> {repaired!r} != {word!r}"

    # Verify dialog dropdown exposes all extended presets + custom
    csv_path = tmp_path / "tr.csv"
    csv_path.write_text("id;city\n1;Ä°stanbul\n", encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        dlg = MojibakeRepairDialog(
            engine=eng,
            columns=snap.columns,
            initial_col_idx=1,
            initial_samples=["Ä°stanbul"],
        )
        qtbot.addWidget(dlg)

        combo_keys = [dlg.preset_combo.itemData(i) for i in range(dlg.preset_combo.count())]
        assert combo_keys == [*expected_keys, "custom"]

        tr_idx = dlg.preset_combo.findData("tr")
        assert tr_idx >= 0
        dlg.preset_combo.setCurrentIndex(tr_idx)
        assert dlg.target_chars_edit.text() == CHARSET_PRESETS["tr"]
        cfg = dlg.get_config()
        assert cfg.target_chars == CHARSET_PRESETS["tr"]

        # Apply repair with Turkish preset end-to-end
        eng.apply_mojibake_repair(
            MojibakeRepairConfig(
                col_ids=[snap.columns[1].col_id],
                encode_as="cp1252",
                decode_as="utf-8",
                passes=1,
                only_suspicious=True,
                target_chars=CHARSET_PRESETS["tr"],
                in_place=True,
            )
        )
        assert eng.fetch_page(0, 1, [snap.columns[1].col_id])[snap.columns[1].col_id] == [
            "İstanbul"
        ]

        dlg.close()
        QThreadPool.globalInstance().waitForDone(2000)
