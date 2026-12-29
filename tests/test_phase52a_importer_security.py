"""Tests for Phase 52a: Importer security hardening (XML, XLSX/ODS/ZIP, JSON, overlay limit)."""

from __future__ import annotations

import struct
import zipfile
import zlib
from pathlib import Path

import polars as pl
import pytest

from csv_editor.engine.importers import import_to_ipc, json_importer, spreadsheet, xml_importer
from csv_editor.engine.importers.spreadsheet import SpreadsheetImportError
from csv_editor.engine.importers.xml_importer import XmlImportError
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import CsvImportConfig, ImportDiagnostics

# ---------------------------------------------------------------------------
# 1. XML DTD / Entity blocking under CPython
# ---------------------------------------------------------------------------


def test_xml_safe_parser_exposes_real_expat_and_blocks_doctype_and_entity(tmp_path: Path) -> None:
    parser = xml_importer._create_safe_xml_parser("sample.xml")  # noqa: SLF001
    assert getattr(parser, "parser", None) is not None

    doctype_xml = tmp_path / "doctype.xml"
    doctype_xml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<!DOCTYPE root>\n"
        "<root><row><a>1</a><b>2</b></row><row><a>3</a><b>4</b></row></root>\n",
        encoding="utf-8",
    )

    entity_xml = tmp_path / "entity.xml"
    entity_xml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE root [ <!ENTITY boom "EXPANDED"> ]>\n'
        "<root><row><a>&boom;</a><b>1</b></row><row><a>x</a><b>2</b></row></root>\n",
        encoding="utf-8",
    )

    xxe_xml = tmp_path / "xxe.xml"
    xxe_xml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE root [ <!ENTITY secret SYSTEM "file:///etc/passwd"> ]>\n'
        "<root><row><a>&secret;</a><b>1</b></row><row><a>x</a><b>2</b></row></root>\n",
        encoding="utf-8",
    )

    with TempStore(temp_root=tmp_path / "tmp") as store:
        for bad_file in (doctype_xml, entity_xml, xxe_xml):
            with pytest.raises(XmlImportError, match="(?i)dtd|entity|forbidden"):
                xml_importer.detect_layout(bad_file)
            with pytest.raises(XmlImportError, match="(?i)dtd|entity|forbidden"):
                xml_importer.sniff_xml(bad_file)
            with pytest.raises(XmlImportError, match="(?i)dtd|entity|forbidden"):
                xml_importer.import_xml_to_ipc(
                    CsvImportConfig(path=bad_file, all_as_text=True, source_format="xml"),
                    store,
                )

    # Sanity check: valid XML with standard built-in entities & namespaces still imports cleanly
    good_xml = tmp_path / "good.xml"
    good_xml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<ns:root xmlns:ns="urn:test">\n'
        '  <ns:row id="1"><ns:name>A &amp; B</ns:name><ns:val>&lt;10&gt;</ns:val></ns:row>\n'
        '  <ns:row id="2"><ns:name>C &quot;D&quot;</ns:name><ns:val>20</ns:val></ns:row>\n'
        "</ns:root>\n",
        encoding="utf-8",
    )
    with TempStore(temp_root=tmp_path / "tmp_ok") as store:
        snap = xml_importer.import_xml_to_ipc(
            CsvImportConfig(path=good_xml, all_as_text=True, source_format="xml"),
            store,
        )
        assert snap.total_rows == 2
        assert [c.name for c in snap.columns] == ["@id", "name", "val"]


# ---------------------------------------------------------------------------
# 2. Spreadsheet safety: XLSX <dimension> bypass, ODS UTF-16/padded DTD, spoofed ZIP
# ---------------------------------------------------------------------------


def _write_minimal_xlsx_with_sheet_xml(path: Path, sheet_xml: bytes) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            b'<?xml version="1.0"?>'
            b'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            b'<Relationship Id="rId1" '
            b'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            b'Target="worksheets/sheet1.xml"/>'
            b"</Relationships>",
        )
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    return path


def test_xlsx_lying_small_dimension_cannot_bypass_sparse_cell_scan(tmp_path: Path) -> None:
    # Lying <dimension ref="A1:A1"/> right at the top, followed by XFD1048576 past 64 KB padding
    padding = b"<!-- " + (b"x" * 70_000) + b" -->"
    sheet_xml = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        b'<dimension ref="A1:A1"/>'
        + padding
        + b'<sheetData>'
        b'<row r="1"><c r="A1"><v>1</v></c></row>'
        b'<row r="1048576"><c r="XFD1048576"><v>2</v></c></row>'
        b"</sheetData></worksheet>"
    )
    xlsx = _write_minimal_xlsx_with_sheet_xml(tmp_path / "lying_dim.xlsx", sheet_xml)
    with pytest.raises(SpreadsheetImportError):
        spreadsheet._validate_zip_spreadsheet_safety(xlsx)  # noqa: SLF001

    # Also test UTF-16LE encoded worksheet with lying small <dimension>
    sheet_utf16 = (
        '<?xml version="1.0" encoding="UTF-16"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<dimension ref="A1:A1"/>'
        '<sheetData>'
        '<row r="1"><c r="A1"><v>1</v></c></row>'
        '<row r="1048576"><c r="XFD1048576"><v>2</v></c></row>'
        "</sheetData></worksheet>"
    ).encode("utf-16")
    xlsx_u16 = _write_minimal_xlsx_with_sheet_xml(tmp_path / "lying_dim_u16.xlsx", sheet_utf16)
    with pytest.raises(SpreadsheetImportError):
        spreadsheet._validate_zip_spreadsheet_safety(xlsx_u16)  # noqa: SLF001


@pytest.mark.parametrize("variant", ["utf16_bom", "utf16_le_nobom", "padded_64k_utf8"])
def test_ods_content_xml_blocks_utf16_and_padded_dtd_entity(
    tmp_path: Path, variant: str
) -> None:
    ods_body = (
        '<!DOCTYPE office:document-content [ <!ENTITY xxe "boom"> ]>'
        '<office:document-content '
        'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">'
        "<office:body><office:spreadsheet>"
        '<table:table table:name="S1">'
        "<table:table-row><table:table-cell><text>&xxe;</text></table:table-cell></table:table-row>"
        "</table:table></office:spreadsheet></office:body></office:document-content>"
    )
    if variant == "utf16_bom":
        xml_bytes = ('<?xml version="1.0" encoding="UTF-16"?>' + ods_body).encode("utf-16")
    elif variant == "utf16_le_nobom":
        xml_bytes = ('<?xml version="1.0" encoding="UTF-16LE"?>' + ods_body).encode("utf-16-le")
    else:
        padding = "<!-- " + ("a" * 80_000) + " -->"
        xml_bytes = ('<?xml version="1.0" encoding="UTF-8"?>' + padding + ods_body).encode("utf-8")

    ods_path = tmp_path / f"evil_{variant}.ods"
    with zipfile.ZipFile(ods_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("content.xml", xml_bytes)

    with pytest.raises(SpreadsheetImportError):
        spreadsheet._validate_zip_spreadsheet_safety(ods_path)  # noqa: SLF001


def _spoof_zip_declared_sizes(
    zip_bytes: bytes,
    *,
    fake_uncompressed: int,
    fake_compressed: int | None = None,
    fake_crc: int | None = None,
) -> bytes:
    """Patch local file header and central directory size/CRC fields in a single-entry ZIP."""
    buf = bytearray(zip_bytes)
    # Local file header PK\x03\x04: crc at +14, compressed_size at +18, uncompressed_size at +22
    lh = buf.find(b"PK\x03\x04")
    assert lh >= 0
    if fake_crc is not None:
        struct.pack_into("<I", buf, lh + 14, fake_crc & 0xFFFFFFFF)
    if fake_compressed is not None:
        struct.pack_into("<I", buf, lh + 18, fake_compressed)
    struct.pack_into("<I", buf, lh + 22, fake_uncompressed)

    # Central directory PK\x01\x02: crc at +16, compressed_size at +20, uncompressed_size at +24
    cd = buf.find(b"PK\x01\x02")
    assert cd >= 0
    if fake_crc is not None:
        struct.pack_into("<I", buf, cd + 16, fake_crc & 0xFFFFFFFF)
    if fake_compressed is not None:
        struct.pack_into("<I", buf, cd + 20, fake_compressed)
    struct.pack_into("<I", buf, cd + 24, fake_uncompressed)
    return bytes(buf)


def test_zip_safety_enforces_actual_decompressed_size_and_ratio_on_spoofed_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build a small compressible ZIP (~1 MiB zeros -> ~1.5 KB compressed) and spoof header sizes
    payload = b"0" * (1024 * 1024)
    raw_zip = tmp_path / "raw_bomb.xlsx"
    with zipfile.ZipFile(raw_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/sharedStrings.xml", payload)

    # Spoof file_size=100 AND matching CRC for the first 100 bytes (fools plain zipfile.open!)
    spoofed = tmp_path / "spoofed_size_bomb.xlsx"
    spoofed.write_bytes(
        _spoof_zip_declared_sizes(
            raw_zip.read_bytes(),
            fake_uncompressed=100,
            fake_crc=zlib.crc32(payload[:100]),
        )
    )

    # Confirm plain zipfile sees only 100 bytes and raises no error on its own
    with zipfile.ZipFile(spoofed, "r") as zf:
        assert zf.infolist()[0].file_size == 100
        with zf.open(zf.infolist()[0], "r") as member:
            assert len(member.read()) == 100

    # 1. Actual entry byte limit catches spoofed file_size
    monkeypatch.setattr(spreadsheet, "MAX_ZIP_ENTRY_BYTES", 256 * 1024)
    with pytest.raises(SpreadsheetImportError):
        spreadsheet._validate_zip_spreadsheet_safety(spoofed)  # noqa: SLF001

    # 2. Actual compression ratio limit catches spoofed file_size
    monkeypatch.setattr(spreadsheet, "MAX_ZIP_ENTRY_BYTES", 10 * 1024 * 1024)
    monkeypatch.setattr(spreadsheet, "_ZIP_RATIO_MIN_UNCOMPRESSED", 128 * 1024)
    monkeypatch.setattr(spreadsheet, "MAX_ZIP_COMPRESSION_RATIO", 50.0)
    with pytest.raises(SpreadsheetImportError):
        spreadsheet._validate_zip_spreadsheet_safety(spoofed)  # noqa: SLF001

    # 3. Spoofed huge compress_size (> archive_size) is also rejected immediately
    spoofed_comp = tmp_path / "spoofed_comp_bomb.xlsx"
    spoofed_comp.write_bytes(
        _spoof_zip_declared_sizes(
            raw_zip.read_bytes(),
            fake_uncompressed=100,
            fake_compressed=500_000_000,
        )
    )
    with pytest.raises(SpreadsheetImportError):
        spreadsheet._validate_zip_spreadsheet_safety(spoofed_comp)  # noqa: SLF001


# ---------------------------------------------------------------------------
# 3. JSON NUL replacement, TLS isolation, and NDJSON preview/sniffer parity
# ---------------------------------------------------------------------------


def test_json_nul_bytes_become_ufffd_in_json_ndjson_and_preview(tmp_path: Path) -> None:
    arr_file = tmp_path / "nul_arr.json"
    arr_file.write_bytes(b'[{"name": "a\x00b", "other": "ok"}]')

    nd_file = tmp_path / "nul_lines.ndjson"
    nd_file.write_bytes(b'{"name": "x\x00y", "other": "ok"}\n')

    # Preview
    sniff_arr = json_importer.sniff_json(arr_file)
    assert sniff_arr.preview_rows[0][0] == "a\ufffdb"
    sniff_nd = json_importer.sniff_json(nd_file)
    assert sniff_nd.preview_rows[0][0] == "x\ufffdy"

    # Full import
    with TempStore(temp_root=tmp_path / "tmp_json") as store:
        diag_arr: list[ImportDiagnostics] = []
        snap_arr = json_importer.import_json_to_ipc(
            CsvImportConfig(path=arr_file, all_as_text=True, source_format="json"),
            store,
            diagnostics_out=diag_arr,
        )
        col_arr = store.get_column_batch(
            snap_arr.columns[0].ipc_path, 0, snap_arr.columns[0].physical_name
        )
        assert col_arr.to_pylist() == ["a\ufffdb"]
        assert diag_arr[0].nul_byte_count == 1

        diag_nd: list[ImportDiagnostics] = []
        snap_nd = json_importer.import_json_to_ipc(
            CsvImportConfig(path=nd_file, all_as_text=True, source_format="json"),
            store,
            diagnostics_out=diag_nd,
        )
        col_nd = store.get_column_batch(
            snap_nd.columns[0].ipc_path, 0, snap_nd.columns[0].physical_name
        )
        assert col_nd.to_pylist() == ["x\ufffdy"]
        assert diag_nd[0].nul_byte_count == 1


def test_ndjson_tls_counter_does_not_leak_across_yield(tmp_path: Path) -> None:
    p1 = tmp_path / "a.ndjson"
    p1.write_bytes(b'{"v": "ok1"}\n{"v": "ok2"}\n')
    p2 = tmp_path / "b.ndjson"
    p2.write_bytes(b'{"v": "bad\xff1"}\n{"v": "ok"}\n')

    stats1 = json_importer._Stats()  # noqa: SLF001
    stats2 = json_importer._Stats()  # noqa: SLF001
    gen1 = json_importer._iter_ndjson(p1, stats1, None, lambda _pos: None)  # noqa: SLF001
    gen2 = json_importer._iter_ndjson(p2, stats2, None, lambda _pos: None)  # noqa: SLF001
    try:
        assert next(gen1) == {"v": "ok1"}
        # While gen1 is suspended at `yield`, thread-local counter MUST NOT remain set to stats1
        assert getattr(json_importer._json_decode_tls, "counter", None) is None  # noqa: SLF001
        assert next(gen2) == {"v": "bad\ufffd1"}
        assert getattr(json_importer._json_decode_tls, "counter", None) is None  # noqa: SLF001
        assert stats1.decoding_error_count == 0
        assert stats2.decoding_error_count == 1
    finally:
        gen1.close()
        gen2.close()


def test_ndjson_preview_and_sniffer_match_import_for_dict_arrays_and_broken_prefix(
    tmp_path: Path,
) -> None:
    # 1. Single-line dict array in `.jsonl` -> unpacked in both preview and import
    dict_arr_jsonl = tmp_path / "packed.jsonl"
    dict_arr_jsonl.write_text('[{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]\n', encoding="utf-8")
    sniffed = json_importer.sniff_json(dict_arr_jsonl)
    assert sniffed.json_layout == json_importer.KIND_NDJSON
    assert sniffed.preview_headers == ["a", "b"]
    assert sniffed.preview_rows == [["1", "x"], ["2", "y"]]

    # 2. Multi-line dict arrays in `.json` -> detected as NDJSON and unpacked in preview
    dict_arr_json = tmp_path / "packed_multi.json"
    dict_arr_json.write_text(
        '[{"a": 1, "b": "x"}]\n[{"a": 2, "b": "y"}]\n',
        encoding="utf-8",
    )
    sniffed_multi = json_importer.sniff_json(dict_arr_json)
    assert sniffed_multi.json_layout == json_importer.KIND_NDJSON
    assert sniffed_multi.preview_headers == ["a", "b"]
    assert sniffed_multi.preview_rows == [["1", "x"], ["2", "y"]]

    # 3. More than 10 broken start lines (15 corrupt lines before valid NDJSON records)
    broken_prefix = "\n".join(f"not-valid-json-{i}" for i in range(15))
    body = broken_prefix + '\n{"k": "v1"}\n{"k": "v2"}\n'
    for suffix in (".ndjson", ".json"):
        p = tmp_path / f"broken_head{suffix}"
        p.write_text(body, encoding="utf-8")
        layout = json_importer.detect_layout(p)
        assert layout.kind == json_importer.KIND_NDJSON
        res = json_importer.sniff_json(p)
        assert res.preview_headers == ["k"]
        assert res.preview_rows == [["v1"], ["v2"]]

    # 4. Guard: pretty-printed multi-line standard `.json` with multiple arrays stays KIND_JSON
    pretty = tmp_path / "pretty.json"
    pretty.write_text(
        '{\n'
        '  "first": [\n'
        '    {"x": 1},\n'
        '    {"x": 2}\n'
        '  ],\n'
        '  "second": [\n'
        '    {"y": 10},\n'
        '    {"y": 20}\n'
        '  ]\n'
        '}\n',
        encoding="utf-8",
    )
    assert json_importer.detect_layout(pretty).kind == json_importer.KIND_JSON


# ---------------------------------------------------------------------------
# 4. `unparsable_overlay_limit` forwarded by `import_to_ipc()` to non-CSV importers
# ---------------------------------------------------------------------------


def test_import_to_ipc_forwards_unparsable_overlay_limit_to_non_csv_importers(
    tmp_path: Path,
) -> None:
    # Build JSON, XML, and XLSX files each with 6 rows where 4 values are non-integers
    json_path = tmp_path / "nums.json"
    json_path.write_text(
        '[{"n": "1"}, {"n": "bad1"}, {"n": "bad2"}, {"n": "bad3"}, {"n": "bad4"}, {"n": "2"}]',
        encoding="utf-8",
    )

    xml_path = tmp_path / "nums.xml"
    xml_path.write_text(
        "<rows>"
        "<r><n>1</n></r><r><n>bad1</n></r><r><n>bad2</n></r>"
        "<r><n>bad3</n></r><r><n>bad4</n></r><r><n>2</n></r>"
        "</rows>",
        encoding="utf-8",
    )

    # Create a tiny valid .xlsx using openpyxl or xlsxwriter if available, else minimal OOXML
    xlsx_path = tmp_path / "nums.xlsx"
    with zipfile.ZipFile(xlsx_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" '
            'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            "</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/'
            'relationships/officeDocument" '
            'Target="xl/workbook.xml"/>'
            "</Relationships>",
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets>'
            "</workbook>",
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            'Target="worksheets/sheet1.xml"/>'
            "</Relationships>",
        )
        cells = ["n", "1", "bad1", "bad2", "bad3", "bad4", "2"]
        rows_xml = "".join(
            f'<row r="{i}"><c r="A{i}" t="inlineStr"><is><t>{v}</t></is></c></row>'
            for i, v in enumerate(cells, start=1)
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f"<sheetData>{rows_xml}</sheetData></worksheet>",
        )

    with TempStore(temp_root=tmp_path / "tmp_ov") as store:
        for file_path in (json_path, xml_path, xlsx_path):
            overrides: dict[str, dict[int, str]] = {}
            cfg = CsvImportConfig(
                path=file_path,
                all_as_text=False,
                column_types={0: "integer"},
            )
            snap = import_to_ipc(
                cfg,
                store,
                unparsable_overrides_out=overrides,
                unparsable_overlay_limit=2,
            )
            # Because 4 unparsable rows > limit 2, column MUST be demoted to pl.String with no
            # sparse overlay promotion leak.
            assert snap.columns[0].dtype == pl.String, f"Expected String demotion for {file_path}"
            assert not overrides.get(snap.columns[0].col_id)

            # With a higher limit (>= 4), column stays Int64 and keeps the 4 raw overrides
            overrides_high: dict[str, dict[int, str]] = {}
            snap_high = import_to_ipc(
                cfg,
                store,
                unparsable_overrides_out=overrides_high,
                unparsable_overlay_limit=10,
            )
            assert snap_high.columns[0].dtype == pl.Int64
            assert len(overrides_high.get(snap_high.columns[0].col_id, {})) == 4
