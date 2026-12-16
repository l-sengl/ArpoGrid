"""Tests for Phase 35: multi-format importer base + spreadsheet import (.xlsx/.xls/.xlsb/.ods)."""

from __future__ import annotations

import datetime as dt
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("python_calamine")
xlsxwriter = pytest.importorskip("xlsxwriter")

from PySide6.QtWidgets import QMessageBox  # noqa: E402

from csv_editor.engine.csv_engine import CsvEngine  # noqa: E402
from csv_editor.engine.importers import (  # noqa: E402
    detect_source_format,
    is_non_csv_source,
)
from csv_editor.engine.importers import spreadsheet as sheet_mod  # noqa: E402
from csv_editor.engine.types import (  # noqa: E402
    BATCH_SIZE,
    CancelToken,
    CsvExportConfig,
    CsvImportConfig,
    OperationCancelledError,
)
from csv_editor.engine.user_config import (  # noqa: E402
    UserConfig,
    load_user_config,
    save_user_config,
)
from csv_editor.ui.dialogs.import_wizard import ImportWizardDialog  # noqa: E402
from csv_editor.ui.main_window import MainWindow  # noqa: E402

# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _make_xlsx(path: Path) -> Path:
    wb = xlsxwriter.Workbook(str(path))
    ws1 = wb.add_worksheet("Kunden")
    date_fmt = wb.add_format({"num_format": "yyyy-mm-dd"})
    ws1.write_row(0, 0, ["id", "code", "amount", "day", "flag"])
    ws1.write_row(1, 0, [1, "000123", 10.5, None, True])
    ws1.write_datetime(1, 3, dt.datetime(2024, 3, 7), date_fmt)
    ws1.write_row(2, 0, [2, "ABC", 20, None, False])
    ws1.write_datetime(2, 3, dt.datetime(2025, 12, 31), date_fmt)
    ws1.write_row(3, 0, [3, "x", 3.25])
    ws2 = wb.add_worksheet("Zweit")
    ws2.write_row(0, 0, ["a", "b"])
    ws2.write_row(1, 0, ["zwei", "sheet"])
    wb.close()
    return path


def _make_ods(path: Path, sheets: dict[str, list[list[Any]]]) -> Path:
    def _cell(v: Any) -> str:
        if v is None:
            return "<table:table-cell/>"
        if isinstance(v, dt.date):
            return (
                f'<table:table-cell office:value-type="date" '
                f'office:date-value="{v.isoformat()}"><text:p>{v}</text:p></table:table-cell>'
            )
        if isinstance(v, (int, float)):
            return (
                f'<table:table-cell office:value-type="float" office:value="{v}">'
                f"<text:p>{v}</text:p></table:table-cell>"
            )
        return (
            f'<table:table-cell office:value-type="string"><text:p>{v}</text:p>'
            "</table:table-cell>"
        )

    tables = ""
    for name, rows in sheets.items():
        body = "".join(
            "<table:table-row>" + "".join(_cell(c) for c in r) + "</table:table-row>"
            for r in rows
        )
        tables += f'<table:table table:name="{name}">{body}</table:table>'
    content = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<office:document-content '
        'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" office:version="1.2">'
        f"<office:body><office:spreadsheet>{tables}</office:spreadsheet></office:body>"
        "</office:document-content>"
    )
    manifest = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0"'
        ' manifest:version="1.2">'
        '<manifest:file-entry manifest:full-path="/" '
        'manifest:media-type="application/vnd.oasis.opendocument.spreadsheet"/>'
        '<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>'
        "</manifest:manifest>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "mimetype",
            "application/vnd.oasis.opendocument.spreadsheet",
            compress_type=zipfile.ZIP_STORED,
        )
        zf.writestr("META-INF/manifest.xml", manifest)
        zf.writestr("content.xml", content)
    return path


def _all_rows(engine: CsvEngine) -> dict[str, list[Any]]:
    snap = engine.current_snapshot
    return engine.fetch_page(0, snap.visible_rows)


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------


def test_detect_source_format_by_extension_and_override(tmp_path: Path) -> None:
    assert detect_source_format(tmp_path / "a.xlsx") == "spreadsheet"
    assert detect_source_format(tmp_path / "a.XLS") == "spreadsheet"
    assert detect_source_format(tmp_path / "a.xlsb") == "spreadsheet"
    assert detect_source_format(tmp_path / "a.ods") == "spreadsheet"
    assert detect_source_format(tmp_path / "a.csv") == "csv"
    assert detect_source_format(tmp_path / "a.csv", "spreadsheet") == "spreadsheet"
    assert detect_source_format(tmp_path / "a.xlsx", "csv") == "csv"
    assert is_non_csv_source(tmp_path / "a.ods")
    assert not is_non_csv_source(tmp_path / "a.txt")


def test_csv_config_defaults_stay_backward_compatible(tmp_path: Path) -> None:
    cfg = CsvImportConfig(path=tmp_path / "x.csv")
    assert cfg.source_format == "auto"
    assert cfg.sheet_name is None


# ---------------------------------------------------------------------------
# Engine: .xlsx
# ---------------------------------------------------------------------------


def test_sniff_xlsx_lists_sheets_and_previews_default_sheet(tmp_path: Path) -> None:
    xlsx = _make_xlsx(tmp_path / "book.xlsx")
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        res = engine.sniff(xlsx)
        assert res.source_format == "spreadsheet"
        assert res.available_sheets == ["Kunden", "Zweit"]
        assert res.detected_config.sheet_name == "Kunden"
        assert res.preview_headers == ["id", "code", "amount", "day", "flag"]
        assert res.preview_rows[0][1] == "000123"
        assert res.preview_rows[0][3] == "2024-03-07"

        other = engine.sniff(
            xlsx, override=CsvImportConfig(path=xlsx, sheet_name="Zweit", all_as_text=True)
        )
        assert other.detected_config.sheet_name == "Zweit"
        assert other.preview_headers == ["a", "b"]
        assert other.preview_rows == [["zwei", "sheet"]]


def test_load_xlsx_all_as_text_keeps_leading_zeros_and_dates(tmp_path: Path) -> None:
    xlsx = _make_xlsx(tmp_path / "book.xlsx")
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        snap = engine.load_csv(CsvImportConfig(path=xlsx, all_as_text=True))
        assert [c.name for c in snap.columns] == ["id", "code", "amount", "day", "flag"]
        assert snap.total_rows == 3
        data = _all_rows(engine)
        cols = [c.col_id for c in snap.columns]
        assert data[cols[0]] == ["1", "2", "3"]
        assert data[cols[1]] == ["000123", "ABC", "x"]
        assert data[cols[2]] == ["10.5", "20", "3.25"]
        assert data[cols[3]] == ["2024-03-07", "2025-12-31", ""]
        assert data[cols[4]] == ["TRUE", "FALSE", ""]
        assert engine.last_import_diagnostics.has_jagged_rows is False


def test_load_xlsx_selected_sheet_and_unknown_sheet_error(tmp_path: Path) -> None:
    xlsx = _make_xlsx(tmp_path / "book.xlsx")
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        snap = engine.load_csv(CsvImportConfig(path=xlsx, sheet_name="Zweit", all_as_text=True))
        assert [c.name for c in snap.columns] == ["a", "b"]
        assert _all_rows(engine)[snap.columns[0].col_id] == ["zwei"]
        with pytest.raises(ValueError):
            engine.load_csv(CsvImportConfig(path=xlsx, sheet_name="Nope"))


def test_load_xlsx_date_target_format_and_no_header_skip_rows(tmp_path: Path) -> None:
    xlsx = _make_xlsx(tmp_path / "book.xlsx")
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        snap = engine.load_csv(
            CsvImportConfig(
                path=xlsx, all_as_text=True, import_date_target_format="TT.MM.JJJJ"
            )
        )
        assert _all_rows(engine)[snap.columns[3].col_id][:2] == ["07.03.2024", "31.12.2025"]
        snap = engine.load_csv(
            CsvImportConfig(path=xlsx, all_as_text=True, has_header=False, skip_rows=1)
        )
        assert snap.total_rows == 3
        assert snap.columns[0].name.endswith("_1")
        assert _all_rows(engine)[snap.columns[0].col_id][0] == "1"


def test_trim_whitespace_and_blank_border_rows_and_columns(tmp_path: Path) -> None:
    path = tmp_path / "gaps.xlsx"
    wb = xlsxwriter.Workbook(str(path))
    ws = wb.add_worksheet()
    ws.write_row(2, 2, ["h1", "h2"])  # leading blank rows/cols
    ws.write_row(3, 2, ["  pad  ", "v"])
    ws.write_row(5, 2, ["after gap", "x"])  # interior blank row kept
    ws.write_string(9, 6, "")  # trailing formatted-but-empty cell
    wb.close()
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        snap = engine.load_csv(
            CsvImportConfig(path=path, all_as_text=True, trim_whitespace=True)
        )
        assert [c.name for c in snap.columns] == ["h1", "h2"]
        data = _all_rows(engine)
        assert data[snap.columns[0].col_id] == ["pad", "", "after gap"]
        assert engine.last_import_diagnostics.has_jagged_rows is False


def test_formula_error_values_do_not_crash(tmp_path: Path) -> None:
    path = tmp_path / "err.xlsx"
    wb = xlsxwriter.Workbook(str(path))
    ws = wb.add_worksheet()
    ws.write_row(0, 0, ["a", "b"])
    ws.write_formula(1, 0, "=1/0", None, "#DIV/0!")
    ws.write_formula(1, 1, "=NA()", None, "#N/A")
    ws.write_row(2, 0, ["ok", "fine"])
    wb.close()
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        snap = engine.load_csv(CsvImportConfig(path=path, all_as_text=True))
        data = _all_rows(engine)
        assert snap.total_rows == 2
        # calamine reports error cells as empty values; the import must not crash.
        assert data[snap.columns[0].col_id] == ["", "ok"]
        assert data[snap.columns[1].col_id] == ["", "fine"]


def test_empty_sheet_imports_zero_rows(tmp_path: Path) -> None:
    path = tmp_path / "empty.xlsx"
    wb = xlsxwriter.Workbook(str(path))
    wb.add_worksheet()
    wb.close()
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        snap = engine.load_csv(CsvImportConfig(path=path))
        assert snap.total_rows == 0


def test_large_sheet_is_batched_and_cancellable(tmp_path: Path) -> None:
    path = tmp_path / "big.xlsx"
    n = BATCH_SIZE + 1_500
    wb = xlsxwriter.Workbook(str(path), {"constant_memory": True})
    ws = wb.add_worksheet()
    ws.write_row(0, 0, ["n", "txt"])
    for i in range(n):
        ws.write_row(i + 1, 0, [i, f"{i:07d}"])
    wb.close()
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        snap = engine.load_csv(CsvImportConfig(path=path, all_as_text=True))
        assert snap.total_rows == n
        page = engine.fetch_page(BATCH_SIZE - 1, 3)
        assert page[snap.columns[1].col_id] == [
            f"{BATCH_SIZE - 1:07d}", f"{BATCH_SIZE:07d}", f"{BATCH_SIZE + 1:07d}"
        ]
        token = CancelToken()
        token.cancel()
        with pytest.raises(OperationCancelledError):
            engine.load_csv(CsvImportConfig(path=path), cancel=token)


def test_recipe_metadata_records_sheet(tmp_path: Path) -> None:
    xlsx = _make_xlsx(tmp_path / "book.xlsx")
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        engine.load_csv(CsvImportConfig(path=xlsx, sheet_name="Zweit", all_as_text=True))
        rec = engine.get_active_recipe()
        assert rec.import_config.get("source_format") is None  # "auto" is not serialized
        assert rec.import_config["sheet_name"] == "Zweit"
        json.dumps(rec.import_config)


# ---------------------------------------------------------------------------
# Engine: .ods / .xls / .xlsb
# ---------------------------------------------------------------------------


def test_ods_multi_sheet_dates_numbers_and_text(tmp_path: Path) -> None:
    ods = _make_ods(
        tmp_path / "calc.ods",
        {
            "Leer": [],
            "Daten": [
                ["id", "code", "val", "when"],
                [1, "007", 2.5, dt.date(2024, 5, 6)],
                [2, "x", 3, dt.date(2024, 5, 7)],
            ],
        },
    )
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        res = engine.sniff(ods)
        assert res.available_sheets == ["Leer", "Daten"]
        assert res.detected_config.sheet_name == "Daten"  # first non-empty sheet
        snap = engine.load_csv(CsvImportConfig(path=ods, all_as_text=True))
        data = _all_rows(engine)
        assert [c.name for c in snap.columns] == ["id", "code", "val", "when"]
        assert data[snap.columns[1].col_id] == ["007", "x"]
        assert data[snap.columns[2].col_id] == ["2.5", "3"]
        assert data[snap.columns[3].col_id] == ["2024-05-06", "2024-05-07"]


def test_xls_legacy_roundtrip(tmp_path: Path) -> None:
    xlwt = pytest.importorskip("xlwt")
    path = tmp_path / "old.xls"
    wb = xlwt.Workbook()
    ws = wb.add_sheet("S1")
    for c, v in enumerate(["k", "v"]):
        ws.write(0, c, v)
    ws.write(1, 0, "007")
    ws.write(1, 1, 4.0)
    wb.save(str(path))
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        snap = engine.load_csv(CsvImportConfig(path=path, all_as_text=True))
        data = _all_rows(engine)
        assert data[snap.columns[0].col_id] == ["007"]
        assert data[snap.columns[1].col_id] == ["4"]


class _FakeSheet:
    def __init__(self, rows: list[list[Any]]) -> None:
        self._rows = rows
        self.height = len(rows)

    def iter_rows(self) -> Any:
        return iter(self._rows)


class _FakeWorkbook:
    sheet_names = ["B1"]

    def get_sheet_by_name(self, _name: str) -> _FakeSheet:
        return _FakeSheet([["h", "n"], ["a", 1.0], ["b", dt.timedelta(hours=26, minutes=5)]])

    def close(self) -> None:
        pass


def test_xlsb_routes_through_spreadsheet_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "bin.xlsb"
    path.write_bytes(b"PK\x03\x04 not really")
    monkeypatch.setattr(sheet_mod, "_open_workbook", lambda _p: _FakeWorkbook())
    sheet_mod.clear_preview_cache()
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        res = engine.sniff(path)
        assert res.source_format == "spreadsheet"
        snap = engine.load_csv(CsvImportConfig(path=path, all_as_text=True))
        data = _all_rows(engine)
        assert data[snap.columns[1].col_id] == ["1", "26:05:00"]
    sheet_mod.clear_preview_cache()


# ---------------------------------------------------------------------------
# Errors: corrupt / protected
# ---------------------------------------------------------------------------


def test_corrupt_and_protected_files_raise_clear_errors(tmp_path: Path) -> None:
    bad = tmp_path / "bad.xlsx"
    bad.write_bytes(b"this is definitely not a zip archive")
    prot = tmp_path / "locked.xlsx"
    prot.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)
    sheet_mod.clear_preview_cache()
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        with pytest.raises(sheet_mod.SpreadsheetImportError, match="bad.xlsx"):
            engine.load_csv(CsvImportConfig(path=bad))
        with pytest.raises(sheet_mod.SpreadsheetImportError, match="locked.xlsx"):
            engine.load_csv(CsvImportConfig(path=prot))
        with pytest.raises(sheet_mod.SpreadsheetImportError):
            engine.sniff(bad)


# ---------------------------------------------------------------------------
# CSV unaffected
# ---------------------------------------------------------------------------


def test_csv_import_path_is_unchanged(tmp_path: Path) -> None:
    csv_path = tmp_path / "a.csv"
    csv_path.write_text("a;b\n1;2\n", encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        res = engine.sniff(csv_path)
        assert res.source_format == "csv"
        assert res.available_sheets == []
        snap = engine.load_csv(CsvImportConfig(path=csv_path, all_as_text=True))
        assert snap.total_rows == 1


# ---------------------------------------------------------------------------
# UI: wizard
# ---------------------------------------------------------------------------


def test_wizard_shows_sheet_picker_and_hides_csv_fields(qtbot: Any, tmp_path: Path) -> None:
    xlsx = _make_xlsx(tmp_path / "book.xlsx")
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        wiz = ImportWizardDialog(engine, xlsx)
        qtbot.addWidget(wiz)
        wiz.show()
        assert wiz.sheet_group.isVisible()
        assert not wiz.encoding_combo.isVisible()
        assert not wiz.delimiter_combo.isVisible()
        assert not wiz.advanced_repair_button.isVisible()
        assert [wiz.sheet_combo.itemText(i) for i in range(wiz.sheet_combo.count())] == [
            "Kunden", "Zweit",
        ]
        assert wiz.preview_table.columnCount() == 5

        wiz.sheet_combo.setCurrentIndex(1)  # live preview of the second sheet
        assert wiz.preview_table.columnCount() == 2
        assert wiz.preview_table.item(0, 0).text() == "zwei"

        cfg = wiz.get_config()
        assert cfg.source_format == "spreadsheet"
        assert cfg.sheet_name == "Zweit"


def test_wizard_csv_keeps_csv_controls(qtbot: Any, tmp_path: Path) -> None:
    csv_path = tmp_path / "a.csv"
    csv_path.write_text("a;b\n1;2\n", encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        wiz = ImportWizardDialog(engine, csv_path)
        qtbot.addWidget(wiz)
        wiz.show()
        assert wiz.encoding_combo.isVisible()
        assert not wiz.sheet_group.isVisible()
        cfg = wiz.get_config()
        assert cfg.source_format == "auto"
        assert cfg.sheet_name is None


# ---------------------------------------------------------------------------
# UI: main window (save protection, persistent open folder, drag & drop)
# ---------------------------------------------------------------------------


def _load_into_window(qtbot: Any, win: MainWindow, cfg: CsvImportConfig) -> None:
    win.load_csv_config(cfg, open_mode="normal")
    qtbot.waitUntil(
        lambda: win.table_model.snapshot is not None and not win._active_tasks, timeout=8000
    )


def test_save_never_overwrites_spreadsheet_and_offers_csv(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xlsx = _make_xlsx(tmp_path / "book.xlsx")
    original = xlsx.read_bytes()
    cfg_path = tmp_path / "cfg.json"
    engine = CsvEngine(temp_root=tmp_path / "t")
    win = MainWindow(engine=engine, confirm_unsaved_on_close=False, config_path=cfg_path)
    qtbot.addWidget(win)
    _load_into_window(qtbot, win, CsvImportConfig(path=xlsx, all_as_text=True))
    assert win._source_is_non_csv is True

    seen: dict[str, Any] = {}

    def _fake_dialog(self: MainWindow, **kwargs: Any) -> bool:
        seen["default"] = self._current_file.with_name(f"{self._current_file.stem}.csv")
        return True

    called = {"export_csv": 0}
    monkeypatch.setattr(MainWindow, "export_file_dialog", _fake_dialog)
    monkeypatch.setattr(
        MainWindow, "export_csv_config",
        lambda *a, **k: called.__setitem__("export_csv", called["export_csv"] + 1),
    )
    assert win.save_current_file() is True
    assert called["export_csv"] == 0  # no direct export onto the .xlsx
    assert seen["default"].name == "book.csv"
    assert xlsx.read_bytes() == original
    win.close()
    engine.close()


def test_export_default_name_is_stem_csv_and_flag_resets(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xlsx = _make_xlsx(tmp_path / "book.xlsx")
    engine = CsvEngine(temp_root=tmp_path / "t")
    win = MainWindow(
        engine=engine, confirm_unsaved_on_close=False, config_path=tmp_path / "cfg.json"
    )
    qtbot.addWidget(win)
    _load_into_window(qtbot, win, CsvImportConfig(path=xlsx, all_as_text=True))

    captured: dict[str, Any] = {}

    class _FakeDialog:
        class DialogCode:
            Accepted = 1
        defaults_saved = type("S", (), {"connect": lambda *_a, **_k: None})()

        def __init__(self, *a: Any, **kw: Any) -> None:
            captured["default_path"] = kw["default_path"]

        def exec(self) -> int:
            return 0

    import csv_editor.ui.main_window as mw

    monkeypatch.setattr(mw, "ExportDialog", _FakeDialog)
    win.export_file_dialog()
    assert captured["default_path"] == tmp_path / "book.csv"

    # Real export to a CSV target clears the protection flag
    target = tmp_path / "book.csv"
    win.export_csv_config(CsvExportConfig(path=target))
    qtbot.waitUntil(lambda: not win._active_tasks, timeout=8000)
    assert target.is_file()
    assert win._source_is_non_csv is False
    assert win._current_file == target
    win.close()
    engine.close()


def test_open_dir_persists_across_restarts_with_home_fallback(
    qtbot: Any, tmp_path: Path
) -> None:
    folder = tmp_path / "data folder"
    folder.mkdir()
    xlsx = _make_xlsx(folder / "book.xlsx")
    cfg_path = tmp_path / "cfg.json"

    engine = CsvEngine(temp_root=tmp_path / "t1")
    win = MainWindow(engine=engine, confirm_unsaved_on_close=False, config_path=cfg_path)
    qtbot.addWidget(win)
    _load_into_window(qtbot, win, CsvImportConfig(path=xlsx, all_as_text=True))
    assert load_user_config(cfg_path).last_open_dir == str(folder.resolve())
    win.close()
    engine.close()

    # "Restart": a new window restores the folder
    engine2 = CsvEngine(temp_root=tmp_path / "t2")
    win2 = MainWindow(engine=engine2, confirm_unsaved_on_close=False, config_path=cfg_path)
    qtbot.addWidget(win2)
    assert win2._get_open_start_dir() == str(folder.resolve())
    win2.close()
    engine2.close()

    # Folder removed -> safe fallback to the home directory
    xlsx.unlink()
    folder.rmdir()
    engine3 = CsvEngine(temp_root=tmp_path / "t3")
    win3 = MainWindow(engine=engine3, confirm_unsaved_on_close=False, config_path=cfg_path)
    qtbot.addWidget(win3)
    assert win3._get_open_start_dir() == str(Path.home())
    win3.close()
    engine3.close()


def test_user_config_last_open_dir_roundtrip_and_garbage(tmp_path: Path) -> None:
    p = tmp_path / "c.json"
    save_user_config(UserConfig(last_open_dir="C:/some/where"), path=p)
    assert load_user_config(p).last_open_dir == "C:/some/where"
    p.write_text(json.dumps({"last_open_dir": 5}), encoding="utf-8")
    assert load_user_config(p).last_open_dir == ""
    assert UserConfig.from_dict({}).last_open_dir == ""


def test_drag_enter_accepts_spreadsheet_extensions(qtbot: Any, tmp_path: Path) -> None:
    from PySide6.QtCore import QMimeData, QPoint, Qt, QUrl
    from PySide6.QtGui import QDragEnterEvent

    engine = CsvEngine(temp_root=tmp_path / "t")
    win = MainWindow(engine=engine, confirm_unsaved_on_close=False, config_path=tmp_path / "c.json")
    qtbot.addWidget(win)
    for name, expected in (("a.xlsx", True), ("a.ods", True), ("a.xls", True),
                           ("a.xlsb", True), ("a.png", False)):
        f = tmp_path / name
        f.write_bytes(b"x")
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(f))])
        ev = QDragEnterEvent(
            QPoint(1, 1), Qt.DropAction.CopyAction, mime,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        ev.ignore()
        win.dragEnterEvent(ev)
        assert ev.isAccepted() is expected, name
    win.close()
    engine.close()


def test_open_wizard_corrupt_spreadsheet_shows_error_without_crash(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = tmp_path / "broken.xlsx"
    bad.write_bytes(b"not a zip")
    shown: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(lambda _parent, title, text: shown.append((title, text))),
    )
    engine = CsvEngine(temp_root=tmp_path / "t")
    win = MainWindow(engine=engine, confirm_unsaved_on_close=False, config_path=tmp_path / "c.json")
    qtbot.addWidget(win)
    win.open_csv_with_wizard(bad)
    assert len(shown) == 1
    assert "broken.xlsx" in shown[0][1]
    win.close()
    engine.close()
