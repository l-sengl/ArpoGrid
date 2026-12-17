"""Tests for Phase 36: streaming `.json` / `.jsonl` / `.ndjson` import."""

from __future__ import annotations

import json
import tracemalloc
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("ijson")

from PySide6.QtWidgets import QMessageBox  # noqa: E402

from csv_editor.engine.csv_engine import CsvEngine  # noqa: E402
from csv_editor.engine.importers import (  # noqa: E402
    detect_source_format,
    is_non_csv_source,
)
from csv_editor.engine.importers import json_importer as jmod  # noqa: E402
from csv_editor.engine.types import (  # noqa: E402
    BATCH_SIZE,
    CancelToken,
    CsvImportConfig,
    OperationCancelledError,
)
from csv_editor.i18n import t  # noqa: E402
from csv_editor.ui.dialogs.import_wizard import ImportWizardDialog  # noqa: E402
from csv_editor.ui.main_window import MainWindow, _looks_like_recipe_file  # noqa: E402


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
# Detection
# ---------------------------------------------------------------------------


def test_detect_source_format_json(tmp_path: Path) -> None:
    for ext in (".json", ".JSONL", ".ndjson"):
        assert detect_source_format(tmp_path / f"a{ext}") == "json"
        assert is_non_csv_source(tmp_path / f"a{ext}")
    assert detect_source_format(tmp_path / "a.json", "csv") == "csv"


def test_config_defaults_backward_compatible(tmp_path: Path) -> None:
    cfg = CsvImportConfig(path=tmp_path / "x.csv")
    assert cfg.json_array_path is None
    assert cfg.json_flatten is True
    assert cfg.json_flatten_depth == 0


def test_layout_detection(tmp_path: Path) -> None:
    nd = _write(tmp_path / "a.json", '{"a":1}\n{"a":2}\n')
    assert jmod.detect_layout(nd).kind == "ndjson"
    arr = _write(tmp_path / "b.json", '[{"a":1},\n{"a":2}]')
    lay = jmod.detect_layout(arr)
    assert (lay.kind, lay.array_path) == ("json", "")
    doc = {"meta": {"n": 1}, "data": {"items": [{"a": 1}]}}
    nested = _write(tmp_path / "c.json", json.dumps(doc))
    lay = jmod.detect_layout(nested)
    assert lay.array_path == "data.items"
    assert "data.items" in lay.available_paths and "$" in lay.available_paths
    pretty = _write(tmp_path / "d.json", json.dumps({"records": [{"a": 1}]}, indent=2))
    assert jmod.detect_layout(pretty).array_path == "records"


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


def test_ndjson_import_flatten_and_text(tmp_path: Path) -> None:
    p = _write(
        tmp_path / "d.jsonl",
        '{"id": 1, "code": "000123", "customer": {"name": "Ann", "address": {"city": "Wien"}},'
        ' "tags": ["a", "b"], "ok": true}\n'
        '{"id": 2, "code": "7", "customer": {"name": "Bob"}, "ok": false, "extra": 1.5}\n',
    )
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        _load(engine, p, all_as_text=True)
        assert _cols(engine) == [
            "id", "code", "customer.name", "customer.address.city", "tags", "ok", "extra",
        ]
        rows = _rows(engine)
        assert rows[0] == ["1", "000123", "Ann", "Wien", '["a","b"]', "true", ""]
        assert rows[1] == ["2", "7", "Bob", "", "", "false", "1.5"]


def test_json_array_schema_drift_and_no_flatten(tmp_path: Path) -> None:
    data = [{"a": 1}, {"a": 2, "b": {"c": 3}}, {"z": None}]
    p = _write(tmp_path / "d.json", json.dumps(data))
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        _load(engine, p, all_as_text=True)
        assert _cols(engine) == ["a", "b.c", "z"]
        assert _rows(engine)[1][1] == "3"
        _load(engine, p, json_flatten=False, all_as_text=True)
        assert _cols(engine) == ["a", "b", "z"]
        assert _rows(engine)[1][1] == '{"c":3}'


def test_flatten_depth_limit(tmp_path: Path) -> None:
    p = _write(tmp_path / "d.json", json.dumps([{"a": {"b": {"c": 1}}}]))
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        _load(engine, p, json_flatten_depth=2)
        assert _cols(engine) == ["a.b"]
        assert _rows(engine)[0][0] == '{"c":1}'


def test_nested_array_path_and_explicit_path(tmp_path: Path) -> None:
    doc = {"meta": 1, "data": {"items": [{"k": 1}, {"k": 2}]}, "other": [{"x": "y"}]}
    p = _write(tmp_path / "d.json", json.dumps(doc))
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        _load(engine, p)
        assert _cols(engine) == ["k"] and len(_rows(engine)) == 2
        _load(engine, p, json_array_path="other")
        assert _cols(engine) == ["x"]
        _load(engine, p, json_array_path="$")  # whole object as one record
        assert len(_rows(engine)) == 1 and "meta" in _cols(engine)


def test_single_object_becomes_one_row(tmp_path: Path) -> None:
    p = _write(tmp_path / "d.json", json.dumps({"name": "x", "geo": {"lat": 1.5}}))
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        _load(engine, p, all_as_text=True)
        assert _cols(engine) == ["name", "geo.lat"]
        assert _rows(engine) == [["x", "1.5"]]


def test_utf8_bom_utf16_and_invalid_bytes(tmp_path: Path) -> None:
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        body = json.dumps([{"n": "\u00e4"}], ensure_ascii=False)
        bom = _write(tmp_path / "bom.json", "\ufeff" + body)
        _load(engine, bom)
        assert _rows(engine) == [["\u00e4"]]
        body16 = json.dumps([{"n": "\u00f6"}], ensure_ascii=False)
        u16 = _write(tmp_path / "u16.json", body16, "utf-16")
        _load(engine, u16)
        assert _rows(engine) == [["\u00f6"]]
        bad = tmp_path / "bad.jsonl"
        bad.write_bytes(b'{"n": "a\xffb"}\n{"n": "ok"}\n')
        _load(engine, bad)
        assert _rows(engine)[0] == ["a\ufffdb"] and _rows(engine)[1] == ["ok"]


def test_ndjson_broken_lines_are_skipped_and_reported(tmp_path: Path) -> None:
    p = _write(tmp_path / "d.ndjson", '{"a":1}\nnot json\n{"a":3}\n\n{"a":\n')
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        _load(engine, p, all_as_text=True)
        assert _rows(engine) == [["1"], ["3"]]
        assert engine.last_import_diagnostics.skipped_record_count == 2


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("", "json_empty"),
        ("   \n ", "json_empty"),
        ("hello world", "json_invalid"),
        ("[1, 2", None),
        ('{"a": [1, 2, 3]}', None),
        ("[]", "json_no_records"),
        ('{"a": [{"x": 1}, {"x": 2},]}', None),
        ("42", "json_invalid"),
    ],
)
def test_defective_or_non_tabular_json_gives_clear_error(
    tmp_path: Path, text: str, key: str | None
) -> None:
    p = _write(tmp_path / "d.json", text)
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        try:
            engine.load_csv(CsvImportConfig(path=p))
        except jmod.JsonImportError as exc:
            if key is not None:
                assert str(exc) == t(f"engine.importer.{key}", name=p.name)
            assert str(exc)
        except Exception as exc:  # noqa: BLE001
            pytest.fail(f"unexpected exception type {type(exc)}: {exc}")


def test_truncated_json_raises_localized_error(tmp_path: Path) -> None:
    p = _write(tmp_path / "d.json", '[{"a": 1}, {"a": 2}, {"a"')
    with CsvEngine(temp_root=tmp_path / "t") as engine, pytest.raises(jmod.JsonImportError):
        engine.load_csv(CsvImportConfig(path=p))


def test_sniff_preview_and_paths(tmp_path: Path) -> None:
    doc = {"data": {"items": [{"id": i, "u": {"n": f"x{i}"}} for i in range(250)]}}
    p = _write(tmp_path / "d.json", json.dumps(doc))
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        res = engine.sniff(p)
        assert res.source_format == "json" and res.json_layout == "json"
        assert res.detected_config.json_array_path == "data.items"
        assert res.preview_headers == ["id", "u.n"]
        assert len(res.preview_rows) == 100
        flat_off = engine.sniff(p, override=CsvImportConfig(path=p, json_flatten=False))
        assert flat_off.preview_headers == ["id", "u"]
        nd = _write(tmp_path / "n.jsonl", '{"a":1}\n{"a":2}\n')
        res_nd = engine.sniff(nd)
        assert res_nd.json_layout == "ndjson" and res_nd.available_json_paths == []


def test_cancel_during_import(tmp_path: Path) -> None:
    p = tmp_path / "big.jsonl"
    with p.open("w", encoding="utf-8") as fh:
        for i in range(20_000):
            fh.write(json.dumps({"i": i}) + "\n")
    token = CancelToken()
    token.cancel()
    with CsvEngine(temp_root=tmp_path / "t") as engine, pytest.raises(OperationCancelledError):
        engine.load_csv(CsvImportConfig(path=p), cancel=token)


def test_recipe_serialization_roundtrip(tmp_path: Path) -> None:
    from csv_editor.engine._columns import serialize_import_config

    cfg = CsvImportConfig(
        path=tmp_path / "a.json", source_format="json", json_array_path="data.items",
        json_flatten=False, json_flatten_depth=3,
    )
    data = serialize_import_config(cfg)
    assert data["json_array_path"] == "data.items"
    assert data["json_flatten"] is False and data["json_flatten_depth"] == 3
    assert "json_flatten" not in serialize_import_config(CsvImportConfig(path=cfg.path))


# ---------------------------------------------------------------------------
# Streaming / memory with > 100k records
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["ndjson", "array"])
def test_streaming_import_over_100k_records(tmp_path: Path, kind: str) -> None:
    n = 140_000
    assert n > 2 * BATCH_SIZE
    p = tmp_path / ("big.jsonl" if kind == "ndjson" else "big.json")
    with p.open("w", encoding="utf-8") as fh:
        if kind == "array":
            fh.write("[\n")
        for i in range(n):
            rec = {"id": i, "name": f"user-{i}", "geo": {"lat": i % 90}}
            if i == n - 1:
                rec["late_key"] = "drift"  # appears only in the very last record
            sep = ",\n" if kind == "array" and i < n - 1 else "\n"
            fh.write(json.dumps(rec) + (sep if kind == "array" else "\n"))
        if kind == "array":
            fh.write("]\n")

    with CsvEngine(temp_root=tmp_path / "t") as engine:
        tracemalloc.start()
        try:
            engine.load_csv(CsvImportConfig(path=p))
            _cur, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        snap = engine.current_snapshot
        assert snap.total_rows == n
        assert _cols(engine) == ["id", "name", "geo.lat", "late_key"]
        last = engine.fetch_page(n - 5, 5)
        ids = [c.col_id for c in snap.columns]
        assert last[ids[0]][-1] == str(n - 1) or last[ids[0]][-1] == n - 1
        assert last[ids[3]][-1] == "drift"
        assert last[ids[3]][0] in ("", None)
        # Python-side peak must stay far below the materialised table (~tens of MB).
        assert peak < 160 * 1024 * 1024


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


def test_wizard_json_controls_and_live_preview(qtbot: Any, tmp_path: Path) -> None:
    doc = {"data": {"items": [{"id": 1, "u": {"n": "a"}}]}, "other": [{"q": 1, "r": 2, "s": 3}]}
    p = _write(tmp_path / "d.json", json.dumps(doc))
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        wiz = ImportWizardDialog(engine, p, config_path=tmp_path / "cfg.json")
        qtbot.addWidget(wiz)
        wiz.show()
        assert wiz.json_group.isVisible()
        assert not wiz.encoding_combo.isVisible()
        assert not wiz.sheet_group.isVisible()
        assert not wiz.advanced_repair_button.isVisible()
        assert wiz.preview_table.columnCount() == 2
        assert wiz.get_config().json_array_path == "data.items"
        assert wiz.get_config().source_format == "json"

        wiz.json_flatten_check.setChecked(False)  # live preview refresh
        heads = [wiz.preview_table.horizontalHeaderItem(i).text() for i in range(2)]
        assert [h.split(": ")[1].split(" [")[0] for h in heads] == ["id", "u"]
        wiz.json_flatten_check.setChecked(True)

        wiz.json_path_combo.setCurrentText("other")
        wiz.json_path_combo.lineEdit().editingFinished.emit()
        assert wiz.preview_table.columnCount() == 3
        assert wiz.get_config().json_array_path == "other"


def test_wizard_ndjson_disables_path(qtbot: Any, tmp_path: Path) -> None:
    p = _write(tmp_path / "d.ndjson", '{"a":1}\n{"a":2}\n')
    with CsvEngine(temp_root=tmp_path / "t") as engine:
        wiz = ImportWizardDialog(engine, p, config_path=tmp_path / "cfg.json")
        qtbot.addWidget(wiz)
        wiz.show()
        assert not wiz.json_path_combo.isEnabled()
        assert wiz.get_config().json_array_path is None
        assert wiz.preview_table.columnCount() == 1


def test_save_never_overwrites_json_source(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = _write(tmp_path / "data.json", json.dumps([{"a": 1}, {"a": 2}]))
    original = p.read_bytes()
    engine = CsvEngine(temp_root=tmp_path / "t")
    win = MainWindow(
        engine=engine, confirm_unsaved_on_close=False, config_path=tmp_path / "cfg.json"
    )
    qtbot.addWidget(win)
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
    assert seen["name"] == "data.csv"
    assert p.read_bytes() == original
    win.close()
    engine.close()


def test_recipe_files_are_not_mistaken_for_data(tmp_path: Path) -> None:
    recipe = _write(tmp_path / "x.csvrecipe.json", '{"version": 1, "steps": []}')
    assert _looks_like_recipe_file(recipe)
    plain_recipe = _write(tmp_path / "r.json", '{"version": 1, "steps": [], "name": "n"}')
    assert _looks_like_recipe_file(plain_recipe)
    data = _write(tmp_path / "data.json", '[{"a": 1}]')
    assert not _looks_like_recipe_file(data)


def test_locales_in_sync_for_json_keys() -> None:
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
    for k, v in fe.items():
        if "json" in k:
            assert sorted(__import__("re").findall(r"\{[^}]*\}", v)) == sorted(
                __import__("re").findall(r"\{[^}]*\}", fd[k])
            )
