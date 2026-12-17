"""Tests for Phase 37: streaming `.xml` import (`iterparse`, record detection, flattening, UI)."""

from __future__ import annotations

import ast
import json
import re
import tracemalloc
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent
from PySide6.QtWidgets import QMessageBox

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.importers import (
    detect_source_format,
    is_non_csv_source,
    is_xml_extension,
)
from csv_editor.engine.importers import xml_importer as xmod
from csv_editor.engine.types import (
    BATCH_SIZE,
    CancelToken,
    CsvImportConfig,
    OperationCancelledError,
)
from csv_editor.i18n import t
from csv_editor.ui.dialogs.import_wizard import ImportWizardDialog
from csv_editor.ui.main_window import MainWindow


def _write(path: Path, text: str, encoding: str = "utf-8") -> Path:
    path.write_bytes(text.encode(encoding))
    return path


def _load(engine: CsvEngine, path: Path, **kw: Any) -> dict[str, list[Any]]:
    engine.load_csv(CsvImportConfig(path=path, **kw))
    snap = engine.current_snapshot
    return engine.fetch_page(0, snap.visible_rows)


def _cols(engine: CsvEngine) -> list[str]:
    return [c.name for c in engine.current_snapshot.columns]


def _rows(engine: CsvEngine) -> list[list[Any]]:
    snap = engine.current_snapshot
    page = engine.fetch_page(0, snap.visible_rows)
    ids = [c.col_id for c in snap.columns]
    return [[page[i][r] for i in ids] for r in range(snap.visible_rows)]


# ---------------------------------------------------------------------------
# Detection & config defaults
# ---------------------------------------------------------------------------


def test_detect_source_format_xml(tmp_path: Path) -> None:
    for ext in (".xml", ".XML"):
        p = tmp_path / f"export{ext}"
        assert is_xml_extension(p)
        assert detect_source_format(p) == "xml"
        assert is_non_csv_source(p)
    assert detect_source_format(tmp_path / "export.xml", "csv") == "csv"


def test_config_defaults_backward_compatible(tmp_path: Path) -> None:
    cfg = CsvImportConfig(path=tmp_path / "x.csv")
    assert cfg.xml_record_path is None
    assert cfg.xml_include_attributes is True
    assert cfg.xml_strip_namespaces is True


def test_layout_detection_candidates(tmp_path: Path) -> None:
    erp = _write(
        tmp_path / "erp.xml",
        "<Export>"
        "  <Meta><Generated>2026-12-17</Generated></Meta>"
        "  <Products>"
        '    <Product id="1"><Name>Bolt</Name><Price>1.50</Price></Product>'
        '    <Product id="2"><Name>Nut</Name><Price>0.80</Price></Product>'
        "  </Products>"
        "</Export>",
    )
    lay = xmod.detect_layout(erp)
    assert lay.record_path == "Export/Products/Product"
    assert "Export/Products/Product" in lay.available_paths

    nested = _write(
        tmp_path / "orders.xml",
        "<Export>"
        '  <Order id="10"><Customer>Ann</Customer>'
        '    <Lines><Line sku="A1" qty="2"/><Line sku="B2" qty="5"/></Lines>'
        "  </Order>"
        '  <Order id="11"><Customer>Bob</Customer>'
        '    <Lines><Line sku="C3" qty="1"/><Line sku="D4" qty="3"/></Lines>'
        "  </Order>"
        "</Export>",
    )
    lay_ord = xmod.detect_layout(nested)
    assert lay_ord.record_path == "Export/Order"
    assert "Export/Order/Lines/Line" in lay_ord.available_paths


# ---------------------------------------------------------------------------
# Engine: attributes, nesting, repeated tags, missing tags, namespaces
# ---------------------------------------------------------------------------


def test_xml_import_attributes_nesting_repeated_tags_and_drift(tmp_path: Path) -> None:
    p = _write(
        tmp_path / "items.xml",
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Export>\n"
        '  <Item id="0001" active="true">\n'
        "    <Name>  Widget  </Name>\n"
        "    <Address><City>Wien</City><Zip country='AT'>1010</Zip></Address>\n"
        "    <Tag>alpha</Tag>\n"
        "    <Tag>beta</Tag>\n"
        "  </Item>\n"
        '  <Item id="0002">\n'
        "    <Name>Gadget</Name>\n"
        "    <Address><City>Graz</City></Address>\n"
        "    <Extra>bonus</Extra>\n"
        "  </Item>\n"
        "</Export>\n",
    )
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        _load(engine, p, all_as_text=True, trim_whitespace=True)
        assert _cols(engine) == [
            "@id",
            "@active",
            "Name",
            "Address/City",
            "Address/Zip@country",
            "Address/Zip",
            "Tag",
            "Extra",
        ]
        rows = _rows(engine)
        assert rows[0] == ["0001", "true", "Widget", "Wien", "AT", "1010", "alpha; beta", ""]
        assert rows[1] == ["0002", "", "Gadget", "Graz", "", "", "", "bonus"]

        # Without attributes: no @ columns
        _load(engine, p, all_as_text=True, trim_whitespace=True, xml_include_attributes=False)
        assert _cols(engine) == ["Name", "Address/City", "Address/Zip", "Tag", "Extra"]
        assert _rows(engine)[0] == ["Widget", "Wien", "1010", "alpha; beta", ""]


def test_xml_namespaces_strip_and_keep(tmp_path: Path) -> None:
    ns = "http://example.com/ns/erp"
    p = _write(
        tmp_path / "ns.xml",
        f'<erp:Export xmlns:erp="{ns}">'
        f'  <erp:Row erp:id="1" xml:lang="de">'
        f'    <erp:Title>Schraube</erp:Title><erp:Price cur="EUR">4.20</erp:Price>'
        f"  </erp:Row>"
        f'  <erp:Row erp:id="2" xml:lang="en">'
        f'    <erp:Title>Nut</erp:Title><erp:Price cur="USD">1.10</erp:Price>'
        f"  </erp:Row>"
        f"</erp:Export>",
    )
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        _load(engine, p, all_as_text=True, xml_strip_namespaces=True)
        assert _cols(engine) == ["@id", "@lang", "Title", "Price@cur", "Price"]
        assert _rows(engine)[0] == ["1", "de", "Schraube", "EUR", "4.20"]

        # Keep full Clark notation namespaces (including `/` inside namespace URI)
        _load(engine, p, all_as_text=True, xml_strip_namespaces=False)
        cols = _cols(engine)
        assert f"@{{{ns}}}id" in cols
        assert f"{{{ns}}}Title" in cols
        assert f"{{{ns}}}Price@cur" in cols
        assert _rows(engine)[1][0] == "2"


def test_xml_attribute_only_single_record_and_scalar_records(tmp_path: Path) -> None:
    attr_only = _write(
        tmp_path / "attrs.xml",
        '<Data><Row id="1" name="A"/><Row id="2" name="B"/></Data>',
    )
    single = _write(
        tmp_path / "single.xml",
        '<Export><Item id="1"><Name>Solo</Name><Val>42</Val></Item></Export>',
    )
    scalars = _write(
        tmp_path / "scalars.xml",
        "<Items><Item>Alpha</Item><Item>Beta</Item></Items>",
    )
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        _load(engine, attr_only, all_as_text=True)
        assert _cols(engine) == ["@id", "@name"]
        assert _rows(engine) == [["1", "A"], ["2", "B"]]

        _load(engine, single, all_as_text=True)
        assert _cols(engine) == ["@id", "Name", "Val"]
        assert _rows(engine) == [["1", "Solo", "42"]]

        _load(engine, scalars, all_as_text=True)
        assert _cols(engine) == ["Item"]
        assert _rows(engine) == [["Alpha"], ["Beta"]]


def test_xml_explicit_record_path_and_column_types(tmp_path: Path) -> None:
    p = _write(
        tmp_path / "orders.xml",
        "<Export>"
        '  <Order id="10">'
        '    <Lines><Line sku="A1" qty="2" dt="17.12.2026"/>'
        '           <Line sku="B2" qty="5" dt="18.12.2026"/></Lines>'
        "  </Order>"
        '  <Order id="11">'
        '    <Lines><Line sku="C3" qty="1" dt="19.12.2026"/></Lines>'
        "  </Order>"
        "</Export>",
    )
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        # Select nested Line records + typed columns
        _load(
            engine,
            p,
            xml_record_path="Export/Order/Lines/Line",
            all_as_text=False,
            column_types={0: "text", 1: "integer", 2: "date_dmy"},
            import_date_target_format="YYYY-MM-DD",
        )
        assert _cols(engine) == ["@sku", "@qty", "@dt"]
        assert _rows(engine) == [
            ["A1", 2, "2026-12-17"],
            ["B2", 5, "2026-12-18"],
            ["C3", 1, "2026-12-19"],
        ]

        # Bare tag shorthand also works
        _load(engine, p, xml_record_path="Line", all_as_text=True)
        assert len(_rows(engine)) == 3


def test_xml_encodings_bom_utf16_cp1252_and_invalid_bytes(tmp_path: Path) -> None:
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        bom = _write(
            tmp_path / "bom.xml",
            "\ufeff<Root><Row><Name>Äpfel</Name></Row><Row><Name>Öl</Name></Row></Root>",
            "utf-8",
        )
        _load(engine, bom, all_as_text=True)
        assert _rows(engine) == [["Äpfel"], ["Öl"]]

        u16 = _write(
            tmp_path / "u16.xml",
            '<?xml version="1.0" encoding="UTF-16"?>'
            "<Root><Row><Name>Übung</Name></Row><Row><Name>Straße</Name></Row></Root>",
            "utf-16",
        )
        _load(engine, u16, all_as_text=True)
        assert _rows(engine) == [["Übung"], ["Straße"]]

        cp = _write(
            tmp_path / "cp1252.xml",
            '<?xml version="1.0" encoding="windows-1252"?>'
            "<Root><Row><Name>Müller €</Name></Row><Row><Name>Bäcker</Name></Row></Root>",
            "cp1252",
        )
        _load(engine, cp, all_as_text=True)
        assert _rows(engine) == [["Müller €"], ["Bäcker"]]

        bad = tmp_path / "bad_bytes.xml"
        bad.write_bytes(b"<Root><Row><Name>a\xffb</Name></Row><Row><Name>ok</Name></Row></Root>")
        sniffed = engine.sniff(bad)
        assert sniffed.had_encoding_replacements is True
        _load(engine, bad, all_as_text=True)
        assert _rows(engine) == [["a\ufffdb"], ["ok"]]


# ---------------------------------------------------------------------------
# Error handling, non-tabular detection & XXE safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "key"),
    [
        ("", "xml_empty"),
        ("   \n\t  ", "xml_empty"),
        ("not xml at all", None),
        ("<Export><Item>unclosed</Export>", None),
        ("<Export><Item><A>1</A>", None),
        ("<doc>Just plain text</doc>", "xml_not_tabular"),
        ("<empty/>", "xml_not_tabular"),
        ("<doc><title>Hello</title><body>Some prose text</body></doc>", "xml_not_tabular"),
        (
            "<article><p>Hello <b>world</b> more</p><p>Second <i>para</i> text</p></article>",
            "xml_not_tabular",
        ),
        (
            "<doc><header><title>Hi</title><author>Bob</author></header>"
            "<body><p>Hello <b>world</b></p></body></doc>",
            "xml_not_tabular",
        ),
    ],
)
def test_invalid_or_non_tabular_xml_raises_localized_error(
    tmp_path: Path, content: str, key: str | None
) -> None:
    p = _write(tmp_path / "bad.xml", content)
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        with pytest.raises(xmod.XmlImportError) as exc_info:
            engine.load_csv(CsvImportConfig(path=p))
        if key is not None:
            assert str(exc_info.value) == t(f"engine.importer.{key}", name=p.name)
        assert str(exc_info.value)


def test_non_matching_explicit_path_raises_no_records(tmp_path: Path) -> None:
    p = _write(tmp_path / "d.xml", "<Export><Item><A>1</A></Item><Item><A>2</A></Item></Export>")
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        with pytest.raises(xmod.XmlImportError) as exc_info:
            engine.load_csv(CsvImportConfig(path=p, xml_record_path="Export/DoesNotExist"))
        assert str(exc_info.value) == t("engine.importer.xml_no_records", name=p.name)


def test_xxe_external_entity_is_not_resolved(tmp_path: Path) -> None:
    secret = _write(tmp_path / "secret.txt", "TOP_SECRET_VALUE")
    xml_doc = (
        f'<?xml version="1.0"?>'
        f'<!DOCTYPE foo [<!ENTITY ext SYSTEM "{secret.as_uri()}">]>'
        f"<Export><Item><Val>&ext;</Val></Item><Item><Val>ok</Val></Item></Export>"
    )
    p = _write(tmp_path / "xxe.xml", xml_doc)
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        with pytest.raises(xmod.XmlImportError):
            engine.load_csv(CsvImportConfig(path=p))


def test_cancel_and_progress_during_import(tmp_path: Path) -> None:
    p = tmp_path / "cancel.xml"
    with p.open("w", encoding="utf-8") as fh:
        fh.write("<Export>\n")
        for i in range(5_000):
            fh.write(f'<Item id="{i}"><Name>n{i}</Name></Item>\n')
        fh.write("</Export>\n")

    token = CancelToken()
    token.cancel()
    with CsvEngine(temp_root=tmp_path / "t") as engine, pytest.raises(OperationCancelledError):
        engine.load_csv(CsvImportConfig(path=p), cancel=token)

    seen_pct: list[int] = []
    with CsvEngine(temp_root=tmp_path / "t2") as engine:
        engine.load_csv(
            CsvImportConfig(path=p),
            progress=lambda pct, _msg: seen_pct.append(pct),
        )
        assert seen_pct and seen_pct[0] == 0 and seen_pct[-1] == 100


def test_recipe_serialization_roundtrip(tmp_path: Path) -> None:
    from csv_editor.engine._columns import serialize_import_config

    cfg = CsvImportConfig(
        path=tmp_path / "a.xml",
        source_format="xml",
        xml_record_path="Export/Item",
        xml_include_attributes=False,
        xml_strip_namespaces=False,
    )
    data = serialize_import_config(cfg)
    assert data["source_format"] == "xml"
    assert data["xml_record_path"] == "Export/Item"
    assert data["xml_include_attributes"] is False
    assert data["xml_strip_namespaces"] is False

    default_data = serialize_import_config(CsvImportConfig(path=cfg.path))
    assert "xml_record_path" not in default_data
    assert "xml_include_attributes" not in default_data
    assert "xml_strip_namespaces" not in default_data


# ---------------------------------------------------------------------------
# Streaming / constant-memory test with > 100k records (> 2 * BATCH_SIZE)
# ---------------------------------------------------------------------------


def test_streaming_import_over_100k_xml_records(tmp_path: Path) -> None:
    n = 140_000
    assert n > 2 * BATCH_SIZE
    p = tmp_path / "big.xml"
    with p.open("w", encoding="utf-8") as fh:
        fh.write("<Export>\n")
        for i in range(n):
            extra = "<Late>drift</Late>" if i == n - 1 else ""
            fh.write(
                f'<Item id="{i}"><Name>user-{i}</Name>'
                f"<Geo><Lat>{i % 90}</Lat></Geo>{extra}</Item>\n"
            )
        fh.write("</Export>\n")

    with CsvEngine(temp_root=tmp_path / "t") as engine:
        tracemalloc.start()
        try:
            engine.load_csv(CsvImportConfig(path=p, all_as_text=True))
            _cur, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        snap = engine.current_snapshot
        assert snap.total_rows == n
        assert _cols(engine) == ["@id", "Name", "Geo/Lat", "Late"]
        last = engine.fetch_page(n - 5, 5)
        ids = [c.col_id for c in snap.columns]
        assert last[ids[0]][-1] == str(n - 1)
        assert last[ids[3]][-1] == "drift"
        assert last[ids[3]][0] in ("", None)
        # Constant-memory iterparse + elem.clear() keeps Python peak well below materialised table.
        assert peak < 160 * 1024 * 1024


# ---------------------------------------------------------------------------
# UI (ImportWizardDialog, MainWindow save protection, Drag & Drop)
# ---------------------------------------------------------------------------


def test_wizard_xml_controls_and_live_preview(qtbot: Any, tmp_path: Path) -> None:
    ns = "http://example.com/ns"
    p = _write(
        tmp_path / "orders.xml",
        f'<ns:Export xmlns:ns="{ns}">'
        f'  <ns:Order id="1"><ns:Customer>Ann</ns:Customer>'
        f'    <ns:Lines><ns:Line sku="A"/><ns:Line sku="B"/></ns:Lines>'
        f"  </ns:Order>"
        f'  <ns:Order id="2"><ns:Customer>Bob</ns:Customer>'
        f'    <ns:Lines><ns:Line sku="C"/><ns:Line sku="D"/></ns:Lines>'
        f"  </ns:Order>"
        f"</ns:Export>",
    )
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        wiz = ImportWizardDialog(engine, p, config_path=tmp_path / "cfg.json")
        qtbot.addWidget(wiz)
        wiz.show()

        assert wiz.xml_group.isVisible()
        assert not wiz.encoding_combo.isVisible()
        assert not wiz.sheet_group.isVisible()
        assert not wiz.json_group.isVisible()
        assert not wiz.advanced_repair_button.isVisible()
        assert not wiz.skip_rows_spin.isEnabled()
        assert not wiz.has_header_check.isEnabled()

        cfg = wiz.get_config()
        assert cfg.source_format == "xml"
        assert cfg.xml_record_path == "Export/Order"
        assert cfg.xml_include_attributes is True
        assert cfg.xml_strip_namespaces is True

        def _headers() -> list[str]:
            return [
                wiz.preview_table.horizontalHeaderItem(i).text().split(": ", 1)[1].split(" [")[0]
                for i in range(wiz.preview_table.columnCount())
            ]

        assert _headers() == ["@id", "Customer", "Lines/Line@sku"]

        # Uncheck include attributes -> @ columns disappear immediately
        wiz.xml_attrs_check.setChecked(False)
        assert _headers() == ["Customer", "Lines/Line"]
        assert wiz.get_config().xml_include_attributes is False
        wiz.xml_attrs_check.setChecked(True)

        # Uncheck strip namespaces -> full Clark notation appears immediately
        wiz.xml_strip_ns_check.setChecked(False)
        assert wiz.get_config().xml_strip_namespaces is False
        assert any(f"{{{ns}}}" in h for h in _headers())
        wiz.xml_strip_ns_check.setChecked(True)

        # Switch record path to nested Line elements -> live preview updates to 4 rows
        wiz.xml_path_combo.setCurrentText("Export/Order/Lines/Line")
        wiz.xml_path_combo.lineEdit().editingFinished.emit()
        assert wiz.get_config().xml_record_path == "Export/Order/Lines/Line"
        assert _headers() == ["@sku"]
        assert wiz.preview_table.rowCount() == 4


def test_save_never_overwrites_xml_source_and_dnd_accepts_xml(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = _write(
        tmp_path / "report.xml",
        '<Export><Row id="1"><Name>A</Name></Row><Row id="2"><Name>B</Name></Row></Export>',
    )
    original = p.read_bytes()
    engine = CsvEngine(temp_root=tmp_path / "t")
    win = MainWindow(
        engine=engine, confirm_unsaved_on_close=False, config_path=tmp_path / "cfg.json"
    )
    qtbot.addWidget(win)

    # Verify dragEnterEvent accepts .xml files
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(p))])
    drag_evt = QDragEnterEvent(
        QPointF(10, 10).toPoint(),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    win.dragEnterEvent(drag_evt)
    assert drag_evt.isAccepted()

    # Load and verify Save redirects to CSV export without touching report.xml
    win.load_csv_config(CsvImportConfig(path=p), open_mode="normal")
    qtbot.waitUntil(
        lambda: win.table_model.snapshot is not None and not win._active_tasks, timeout=8000
    )
    assert win._source_is_non_csv is True

    seen: dict[str, Any] = {}
    monkeypatch.setattr(
        MainWindow,
        "export_file_dialog",
        lambda self, **kw: seen.__setitem__(
            "name", self._current_file.with_name(f"{self._current_file.stem}.csv").name
        )
        or True,
    )
    monkeypatch.setattr(QMessageBox, "exec", lambda *a, **k: 0)
    assert win.save_current_file() is True
    assert seen["name"] == "report.csv"
    assert p.read_bytes() == original
    win.close()
    engine.close()


# ---------------------------------------------------------------------------
# Locales & architecture boundaries
# ---------------------------------------------------------------------------


def test_locales_in_sync_for_xml_keys() -> None:
    en = json.loads(Path("src/csv_editor/locales/en.json").read_text(encoding="utf-8"))
    de = json.loads(Path("src/csv_editor/locales/de.json").read_text(encoding="utf-8"))

    def flat(d: dict[str, Any], pre: str = "") -> dict[str, str]:
        out: dict[str, str] = {}
        for k, v in d.items():
            key = f"{pre}{k}"
            if isinstance(v, dict):
                out.update(flat(v, key + "."))
            else:
                out[key] = v
        return out

    fe, fd = flat(en), flat(de)
    assert fe.keys() == fd.keys()
    assert "*.xml" in fe["common.file_filters.open_supported"]
    assert "*.xml" in fd["common.file_filters.open_supported"]
    for k, v in fe.items():
        if "xml" in k:
            assert sorted(re.findall(r"\{[^}]*\}", v)) == sorted(re.findall(r"\{[^}]*\}", fd[k]))


def _imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_architecture_boundaries_xml_importer() -> None:
    assert "PySide6" not in _imported_roots(
        Path("src/csv_editor/engine/importers/xml_importer.py")
    )
    assert "pyarrow" not in _imported_roots(
        Path("src/csv_editor/ui/dialogs/import_wizard.py")
    )
    assert "pyarrow" not in _imported_roots(Path("src/csv_editor/ui/main_window.py"))
