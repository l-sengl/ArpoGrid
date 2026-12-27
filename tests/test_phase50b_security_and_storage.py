"""Phase 50b security & storage hardening tests."""

from __future__ import annotations

import io
import json
import os
import stat
import time
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pytest

from csv_editor.engine import _arrow_utils, _polars_bootstrap, exporter, file_lock
from csv_editor.engine._expression_ops import (
    build_polars_expr_from_text,
    preview_expression_op,
    validate_safe_expr_ast,
)
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.importers import json_importer, spreadsheet
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    ColumnRef,
    CsvExportConfig,
    CsvImportConfig,
    TableSnapshot,
)

# ---------------------------------------------------------------------------
# 1. _polars_bootstrap: OSError fallback must NEVER rmtree base_root
# ---------------------------------------------------------------------------


def test_polars_bootstrap_oserror_fallback_never_deletes_base_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If mkdir_private fails, base_root is never stored in _BOOTSTRAP_SPILL_DIR or deleted."""
    base_root = tmp_path / "fake_system_temp"
    base_root.mkdir()
    sentinel = base_root / "do_not_delete.txt"
    sentinel.write_text("precious", encoding="utf-8")

    monkeypatch.setattr(_polars_bootstrap, "_BOOTSTRAP_SPILL_DIR", None)
    monkeypatch.setattr(_polars_bootstrap, "_ATEXIT_REGISTERED", False)
    atexit_calls: list[object] = []
    monkeypatch.setattr(_polars_bootstrap.atexit, "register", lambda fn: atexit_calls.append(fn))

    def _boom(_path: Path) -> None:
        raise OSError("permission denied")

    monkeypatch.setattr(_polars_bootstrap, "mkdir_private", _boom)

    env = _polars_bootstrap.bootstrap_polars_ooc_env(
        config_path=tmp_path / "missing_cfg.json",
        temp_root=base_root,
        force=True,
    )
    assert env["POLARS_TEMP_DIR"] == str(base_root)
    assert _polars_bootstrap._BOOTSTRAP_SPILL_DIR is None  # noqa: SLF001
    assert atexit_calls == []

    # Calling cleanup must leave base_root and its contents 100% untouched
    _polars_bootstrap._cleanup_bootstrap_spill_dir()  # noqa: SLF001
    assert base_root.exists()
    assert sentinel.read_text(encoding="utf-8") == "precious"

    # Defense-in-depth: even if _BOOTSTRAP_SPILL_DIR were forcibly pointed at base_root,
    # _cleanup_bootstrap_spill_dir refuses to rmtree any dir without the private prefix.
    monkeypatch.setattr(_polars_bootstrap, "_BOOTSTRAP_SPILL_DIR", base_root)
    _polars_bootstrap._cleanup_bootstrap_spill_dir()  # noqa: SLF001
    assert base_root.exists()
    assert sentinel.read_text(encoding="utf-8") == "precious"


def test_polars_bootstrap_success_creates_and_cleans_only_private_subdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On success, only the private arpogrid_polars_ooc_* subdir is registered and cleaned."""
    base_root = tmp_path / "sys_tmp"
    base_root.mkdir()
    sentinel = base_root / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")

    monkeypatch.setattr(_polars_bootstrap, "_BOOTSTRAP_SPILL_DIR", None)
    monkeypatch.setattr(_polars_bootstrap, "_ATEXIT_REGISTERED", False)
    atexit_calls: list[object] = []
    monkeypatch.setattr(_polars_bootstrap.atexit, "register", lambda fn: atexit_calls.append(fn))

    env = _polars_bootstrap.bootstrap_polars_ooc_env(
        config_path=tmp_path / "missing_cfg.json",
        temp_root=base_root,
        force=True,
    )
    spill_dir = Path(env["POLARS_TEMP_DIR"])
    assert spill_dir.parent.resolve() == base_root.resolve()
    assert spill_dir.name.startswith("arpogrid_polars_ooc_")
    assert spill_dir.is_dir()
    assert len(atexit_calls) == 1

    _polars_bootstrap._cleanup_bootstrap_spill_dir()  # noqa: SLF001
    assert not spill_dir.exists()
    assert base_root.exists()
    assert sentinel.exists()


# ---------------------------------------------------------------------------
# 2. Polars Expression Sandbox: block deserialize/meta/serialize/show_graph/rolling_map
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "malicious_expr",
    [
        'pl.lit(1).deserialize("evil.bin")',
        'pl.lit(1).meta.serialize("out.bin")',
        'pl.lit(1).meta.show_graph()',
        'pl.lit(1).meta.root_names()',
        'c("a").rolling_map(sum, window_size=2)',
        'c("a").map_batches(lambda x: x)',
        'c("a").map_groups(sum)',
        'c("a").pipe(str)',
        'c("a").pipe_with_dtype(str)',
        'c("a").name.map(str)',
        'c("a").inspect()',
        'pl.lit(1).ext.storage()',
    ],
)
def test_polars_sandbox_blocks_dangerous_expr_attributes(
    malicious_expr: str, tmp_path: Path
) -> None:
    """AST validation, Polars builder, and dialog preview all reject dangerous Expr attributes."""
    with pytest.raises(ValueError):
        validate_safe_expr_ast(malicious_expr)

    cols = (ColumnRef("c0", "a", None, "c0", pl.Int64()),)
    with pytest.raises(ValueError):
        build_polars_expr_from_text(malicious_expr, cols)

    # Also verify live preview path rejects the expression before any evaluation
    with TempStore(temp_root=tmp_path / "tmp") as store:
        ipc = store.next_path("b")
        schema = pa.schema([pa.field("c0", pa.int64())])
        with store.create_writer(ipc, schema) as w:
            w.write_batch(
                pa.RecordBatch.from_arrays([pa.array([1, 2], type=pa.int64())], schema=schema)
            )
        snap = TableSnapshot(
            description="t",
            physical_row_count=2,
            columns=(ColumnRef("c0", "a", ipc, "c0", pl.Int64()),),
            base_row_ids_path=None,
            total_rows=2,
            view_row_ids_path=None,
            visible_rows=2,
        )
        with pytest.raises(ValueError):
            preview_expression_op(
                snap,
                malicious_expr,
                "polars",
                None,
                5,
                EditOverlay(),
                store,
            )


def test_polars_sandbox_allows_legitimate_expressions() -> None:
    """Legitimate Polars expressions remain permitted after sandbox hardening."""
    cols = (
        ColumnRef("c0", "a", None, "c0", pl.Int64()),
        ColumnRef("c1", "name", None, "c1", pl.String()),
    )
    expr1, used1 = build_polars_expr_from_text(
        'pl.when(c("a") > 0).then(c("a") * 2).otherwise(0)', cols
    )
    assert isinstance(expr1, pl.Expr)
    assert used1 == ("c0",)

    expr2, used2 = build_polars_expr_from_text('c("name").str.to_uppercase()', cols)
    assert isinstance(expr2, pl.Expr)
    assert used2 == ("c1",)


# ---------------------------------------------------------------------------
# 3. Bucketed Spill Export GC-Pinning & TempStore.release_unreferenced Race
# ---------------------------------------------------------------------------


def test_bucketed_spill_export_survives_concurrent_tempstore_gc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """export_bkt_*.arrow buckets are pinned across Pass 1 -> Pass 2 against concurrent GC."""
    batch_size = 64
    num_batches = 4
    n_rows = batch_size * num_batches  # 256 rows across 4 spilled batches

    with TempStore(temp_root=tmp_path / "tmp", memory_mode="eco") as store:
        ipc_path = store.next_path("base")
        schema = pa.schema([pa.field("c0", pa.int64()), pa.field("c1", pa.string())])
        with store.create_writer(ipc_path, schema, force_disk=True) as w:
            for b in range(num_batches):
                start = b * batch_size
                w.write_batch(
                    pa.RecordBatch.from_arrays(
                        [
                            pa.array(range(start, start + batch_size), type=pa.int64()),
                            pa.array(
                                [f"row_{i}" for i in range(start, start + batch_size)],
                                type=pa.string(),
                            ),
                        ],
                        schema=schema,
                    )
                )

        # Reverse order across batches so _export_bucketed_spill_passes scatters across all 4
        rev_ids = np.arange(n_rows - 1, -1, -1, dtype=np.uint32)
        row_ids_path, total = _arrow_utils.write_row_id_chunks(
            [rev_ids], store, prefix="view_rows"
        )
        assert total == n_rows

        cols = (
            ColumnRef("c0", "id", ipc_path, "c0", pl.Int64()),
            ColumnRef("c1", "label", ipc_path, "c1", pl.String()),
        )
        snap = TableSnapshot(
            description="sorted",
            physical_row_count=n_rows,
            columns=cols,
            base_row_ids_path=None,
            total_rows=n_rows,
            view_row_ids_path=row_ids_path,
            visible_rows=n_rows,
        )

        # Force bucketed spill export to trigger even for small batch_size=64
        monkeypatch.setattr(exporter, "BATCH_SIZE", batch_size)
        monkeypatch.setattr(exporter, "_should_use_bucketed_spill_export", lambda *a, **kw: True)

        # Trigger aggressive GC with ONLY snapshot paths referenced every time open_reader is
        # called on an export bucket (simulating a concurrent GC between Pass 1 and Pass 2).
        gc_runs = 0
        orig_open_reader = store.open_reader
        snapshot_refs = {ipc_path, row_ids_path}

        def _gc_then_open(path: Path):
            nonlocal gc_runs
            if "export_bkt_" in Path(path).name:
                gc_runs += 1
                removed = store.release_unreferenced(snapshot_refs)
                assert Path(path).resolve() not in removed
            return orig_open_reader(path)

        monkeypatch.setattr(store, "open_reader", _gc_then_open)

        out_csv = tmp_path / "bucketed_out.csv"
        exporter.export_snapshot_to_csv(
            snap,
            CsvExportConfig(path=out_csv, delimiter=";", line_terminator="\n"),
            store,
            only_visible=True,
            batch_size=batch_size,
        )
        assert gc_runs == num_batches
        lines = out_csv.read_text(encoding="utf-8").splitlines()
        assert lines[0] == "id;label"
        assert len(lines) == n_rows + 1
        assert lines[1] == f"{n_rows - 1};row_{n_rows - 1}"
        assert lines[-1] == "0;row_0"


def test_csv_engine_export_csv_uses_staging_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CsvEngine.export_csv runs inside _staging_op() so TempStore has an active staging scope."""
    csv_path = tmp_path / "src.csv"
    csv_path.write_text("a;b\n1;x\n2;y\n", encoding="utf-8")

    seen_active_scope = False
    orig_export = exporter.export_snapshot_to_csv

    def _spy_export(*args, **kwargs):
        nonlocal seen_active_scope
        store: TempStore = kwargs["temp_store"]
        seen_active_scope = store.active_staging_scope() is not None
        return orig_export(*args, **kwargs)

    monkeypatch.setattr(exporter, "export_snapshot_to_csv", _spy_export)

    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        eng.export_csv(CsvExportConfig(path=tmp_path / "out.csv", delimiter=";"))
        assert seen_active_scope is True


@pytest.mark.parametrize("protection_kind", ["protected", "active_writer", "spilling", "in_memory"])
def test_tempstore_release_unreferenced_rechecks_state_after_lock_reacquire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protection_kind: str
) -> None:
    """Paths re-protected/re-used while release_unreferenced releases _lock are never unlinked."""
    with TempStore(temp_root=tmp_path / "tmp", memory_mode="eco") as store:
        p = store.next_path("raced")
        schema = pa.schema([pa.field("c0", pa.int64())])
        with store.create_writer(p, schema, force_disk=True) as w:
            w.write_batch(
                pa.RecordBatch.from_arrays([pa.array([1, 2, 3], type=pa.int64())], schema=schema)
            )
        # Open reader so release_unreferenced enters _close_reader_entry outside _lock
        _ = store.open_reader(p)
        resolved = p.resolve()
        orig_close = store._close_reader_entry  # noqa: SLF001

        def _hook_close(entry, *, unlink_on_defer: bool = False) -> bool:
            res = orig_close(entry, unlink_on_defer=unlink_on_defer)
            # Simulate another thread protecting / reusing `resolved` during lock release gap
            with store._lock:  # noqa: SLF001
                if protection_kind == "protected":
                    store._protected_paths[resolved] = 1  # noqa: SLF001
                elif protection_kind == "active_writer":
                    store._active_writers.add(resolved)  # noqa: SLF001
                elif protection_kind == "spilling":
                    store._spilling_paths.add(resolved)  # noqa: SLF001
                elif protection_kind == "in_memory":
                    store._in_memory_files[resolved] = (schema, [], 0, None)  # type: ignore[assignment] # noqa: SLF001
            return res

        monkeypatch.setattr(store, "_close_reader_entry", _hook_close)
        try:
            removed = store.release_unreferenced(set())
            assert resolved not in removed
            assert resolved.exists()
        finally:
            with store._lock:  # noqa: SLF001
                store._protected_paths.pop(resolved, None)  # noqa: SLF001
                store._active_writers.discard(resolved)  # noqa: SLF001
                store._spilling_paths.discard(resolved)  # noqa: SLF001
                store._in_memory_files.pop(resolved, None)  # noqa: SLF001


# ---------------------------------------------------------------------------
# 4. Cooperative File-Lock: Heartbeat TOCTOU & Symlink lstat
# ---------------------------------------------------------------------------


def test_file_lock_heartbeat_never_overwrites_taken_over_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After standby/takeover, old owner's refresh_heartbeat never clobbers the new owner's lock."""
    csv_path = tmp_path / "shared.csv"
    csv_path.write_text("a\n1\n", encoding="utf-8")

    mgr_a = file_lock.DocumentLockManager()
    mgr_b = file_lock.DocumentLockManager()
    try:
        res_a = mgr_a.acquire(csv_path)
        assert res_a.acquired and res_a.lock_path is not None
        lpath = res_a.lock_path

        # Simulate Manager A's lock going stale (e.g. laptop standby)
        stale_data = json.loads(lpath.read_text(encoding="utf-8"))
        stale_data["heartbeat_at"] = time.time() - 600.0
        lpath.write_text(json.dumps(stale_data), encoding="utf-8")

        # 1) Manager B legitimately takes over stale lock
        res_b = mgr_b.acquire(csv_path, stale_heartbeat_seconds=300.0)
        assert res_b.acquired
        b_info_before = file_lock._read_lock_info(lpath)  # noqa: SLF001
        assert b_info_before is not None
        assert b_info_before.token == mgr_b._token  # noqa: SLF001

        # Manager A wakes up and calls refresh_heartbeat -> must NOT overwrite Manager B's lock
        mgr_a.refresh_heartbeat()
        assert not mgr_a.is_holding_lock
        b_info_after = file_lock._read_lock_info(lpath)  # noqa: SLF001
        assert b_info_after is not None
        assert b_info_after.token == b_info_before.token

        # 2) Simulate takeover guard held concurrently while owner calls refresh_heartbeat
        guard = file_lock._takeover_guard_path(lpath)  # noqa: SLF001
        guard.write_text("other:1", encoding="utf-8")
        try:
            write_called = False
            orig_write = file_lock._write_lock_file_atomic  # noqa: SLF001

            def _spy_write(*args, **kwargs):
                nonlocal write_called
                write_called = True
                return orig_write(*args, **kwargs)

            monkeypatch.setattr(file_lock, "_write_lock_file_atomic", _spy_write)
            mgr_b.refresh_heartbeat()
            assert write_called is False
        finally:
            guard.unlink(missing_ok=True)
    finally:
        mgr_a.release()
        mgr_b.release()


def test_file_lock_is_lock_stale_uses_lstat_and_does_not_follow_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_is_lock_stale uses os.lstat and never follows a symlink to an old target file."""
    target = tmp_path / "old_target.txt"
    target.write_text("old", encoding="utf-8")
    old_ts = time.time() - 86_400 * 365
    os.utime(target, (old_ts, old_ts))

    lpath = tmp_path / ".~csv_editor.doc.csv.lock#"

    # Verify via mocked os.lstat returning S_IFLNK (works even without Windows symlink privileges)
    lstat_called = False

    class _FakeSymlinkStat:
        st_mode = stat.S_IFLNK | 0o777
        st_mtime = old_ts

    def _fake_lstat(p):
        nonlocal lstat_called
        lstat_called = True
        return _FakeSymlinkStat()

    monkeypatch.setattr(file_lock.os, "lstat", _fake_lstat)
    assert (
        file_lock._is_lock_stale(  # noqa: SLF001
            None,
            lpath,
            local_hostname="host",
            stale_heartbeat_seconds=300.0,
        )
        is False
    )
    assert lstat_called is True

    # Also test with an actual OS symlink if the platform/privileges allow creating one
    monkeypatch.undo()
    try:
        lpath.symlink_to(target)
    except OSError:
        return
    assert (
        file_lock._is_lock_stale(  # noqa: SLF001
            None,
            lpath,
            local_hostname="host",
            stale_heartbeat_seconds=300.0,
        )
        is False
    )


# ---------------------------------------------------------------------------
# 5. Spreadsheet & JSON Importer Hardening
# ---------------------------------------------------------------------------


def _build_minimal_xlsx_bytes(
    sheet_path: str,
    sheet_xml: str,
    *,
    rels_target: str | None = None,
    preamble: bytes = b"",
) -> bytes:
    """Build a minimal OOXML .xlsx archive in memory with configurable sheet path & preamble."""
    if rels_target is None:
        rels_target = (
            sheet_path[len("xl/") :] if sheet_path.startswith("xl/") else f"/{sheet_path}"
        )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" '
            'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            f'<Override PartName="/{sheet_path}" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            "</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
            'officeDocument" Target="xl/workbook.xml"/>'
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
            f'Target="{rels_target}"/>'
            "</Relationships>",
        )
        zf.writestr(sheet_path, sheet_xml)
    return preamble + buf.getvalue()


def _build_raw_ods_bytes(content_xml: str, *, preamble: bytes = b"") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/vnd.oasis.opendocument.spreadsheet")
        zf.writestr(
            "META-INF/manifest.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<manifest:manifest '
            'xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0">'
            '<manifest:file-entry manifest:full-path="/" '
            'manifest:media-type="application/vnd.oasis.opendocument.spreadsheet"/>'
            '<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>'
            "</manifest:manifest>",
        )
        zf.writestr("content.xml", content_xml)
    return preamble + buf.getvalue()


def test_spreadsheet_zip_preamble_and_custom_worksheet_xml_bombs_blocked(tmp_path: Path) -> None:
    """ZIP-preamble bombs and alternative/custom worksheet XML paths are blocked."""
    dim_bomb_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<dimension ref="A1:XFD1048576"/>'
        "<sheetData/>"
        "</worksheet>"
    )
    sparse_bomb_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        '<row r="1"><c r="A1"><v>1</v></c></row>'
        '<row r="1048576"><c r="XFD1048576"><v>2</v></c></row>'
        "</sheetData>"
        "</worksheet>"
    )

    # 1) ZIP preamble before PK\x03\x04
    p_preamble = tmp_path / "preamble_bomb.xlsx"
    p_preamble.write_bytes(
        _build_minimal_xlsx_bytes(
            "xl/worksheets/sheet1.xml",
            dim_bomb_xml,
            preamble=b"SFX_PREAMBLE_BYTES_BEFORE_ZIP_HEADER_1234567890",
        )
    )
    with pytest.raises(spreadsheet.SpreadsheetImportError):
        spreadsheet._validate_zip_spreadsheet_safety(p_preamble)  # noqa: SLF001

    # 2) Custom worksheet XML name under xl/worksheets/
    p_custom = tmp_path / "custom_name_bomb.xlsx"
    p_custom.write_bytes(
        _build_minimal_xlsx_bytes("xl/worksheets/custom_report.xml", dim_bomb_xml)
    )
    with pytest.raises(spreadsheet.SpreadsheetImportError):
        spreadsheet._validate_zip_spreadsheet_safety(p_custom)  # noqa: SLF001

    # 3) Worksheet XML outside xl/worksheets/ (without <dimension>, sparse coordinates)
    p_alt_dir = tmp_path / "alt_dir_sparse_bomb.xlsx"
    p_alt_dir.write_bytes(
        _build_minimal_xlsx_bytes(
            "custom/data_tab.xml",
            sparse_bomb_xml,
            rels_target="/custom/data_tab.xml",
        )
    )
    with pytest.raises(spreadsheet.SpreadsheetImportError):
        spreadsheet._validate_zip_spreadsheet_safety(p_alt_dir)  # noqa: SLF001


def test_ods_repeat_bombs_blocked_while_legitimate_trailing_padding_allowed(tmp_path: Path) -> None:
    """ODS number-rows/columns-repeated bombs are rejected; normal LibreOffice padding passes."""
    ods_hdr = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<office:document-content '
        'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
        "<office:body><office:spreadsheet>"
    )
    ods_ftr = "</office:spreadsheet></office:body></office:document-content>"

    # 1) Dense repeated non-empty cells bomb (1,000,000 x 100 = 100M > 50M)
    dense_bomb = tmp_path / "ods_dense_bomb.ods"
    dense_bomb.write_bytes(
        _build_raw_ods_bytes(
            ods_hdr
            + '<table:table table:name="Bomb">'
            + '<table:table-row table:number-rows-repeated="1000000">'
            + '<table:table-cell table:number-columns-repeated="100" office:value-type="string">'
            + "<text:p>x</text:p></table:table-cell>"
            + "</table:table-row></table:table>"
            + ods_ftr
        )
    )
    with pytest.raises(spreadsheet.SpreadsheetImportError):
        spreadsheet._validate_zip_spreadsheet_safety(dense_bomb)  # noqa: SLF001

    # 2) Sparse empty-prefix repeat bomb (1M empty rows, then 1 cell at col 100 -> 101M grid)
    sparse_bomb = tmp_path / "ods_sparse_bomb.ods"
    sparse_bomb.write_bytes(
        _build_raw_ods_bytes(
            ods_hdr
            + '<table:table table:name="SparseBomb">'
            + '<table:table-row table:number-rows-repeated="1000000">'
            + "<table:table-cell/></table:table-row>"
            + "<table:table-row>"
            + '<table:table-cell table:number-columns-repeated="100"/>'
            + '<table:table-cell office:value-type="string">'
            + "<text:p>boom</text:p></table:table-cell>"
            + "</table:table-row></table:table>"
            + ods_ftr
        )
    )
    with pytest.raises(spreadsheet.SpreadsheetImportError):
        spreadsheet._validate_zip_spreadsheet_safety(sparse_bomb)  # noqa: SLF001

    # 3) Extreme empty repeat count (> 2M rows)
    huge_empty_bomb = tmp_path / "ods_huge_empty.ods"
    huge_empty_bomb.write_bytes(
        _build_raw_ods_bytes(
            ods_hdr
            + '<table:table table:name="Huge">'
            + '<table:table-row table:number-rows-repeated="99999999">'
            + "<table:table-cell/></table:table-row></table:table>"
            + ods_ftr
        )
    )
    with pytest.raises(spreadsheet.SpreadsheetImportError):
        spreadsheet._validate_zip_spreadsheet_safety(huge_empty_bomb)  # noqa: SLF001

    # 4) Legitimate LibreOffice Calc ODS with normal trailing empty padding still imports cleanly
    legit_ods = tmp_path / "ods_legit_padding.ods"
    legit_ods.write_bytes(
        _build_raw_ods_bytes(
            ods_hdr
            + '<table:table table:name="Daten">'
            + "<table:table-row>"
            + '<table:table-cell office:value-type="string"><text:p>id</text:p></table:table-cell>'
            + '<table:table-cell office:value-type="string"><text:p>val</text:p></table:table-cell>'
            + '<table:table-cell table:number-columns-repeated="1022"/>'
            + "</table:table-row>"
            + "<table:table-row>"
            + '<table:table-cell office:value-type="float" office:value="42">'
            + "<text:p>42</text:p></table:table-cell>"
            + '<table:table-cell office:value-type="string"><text:p>ok</text:p></table:table-cell>'
            + '<table:table-cell table:number-columns-repeated="1022"/>'
            + "</table:table-row>"
            + '<table:table-row table:number-rows-repeated="1048574">'
            + '<table:table-cell table:number-columns-repeated="1024"/>'
            + "</table:table-row>"
            + "</table:table>"
            + ods_ftr
        )
    )
    with CsvEngine(temp_root=tmp_path / "tmp_ods") as eng:
        snap = eng.load_csv(CsvImportConfig(path=legit_ods, all_as_text=True))
        assert snap.total_rows == 1
        assert [c.name for c in snap.columns] == ["id", "val"]
        assert eng.fetch_page(0, 1, [c.col_id for c in snap.columns]) == {
            snap.columns[0].col_id: ["42"],
            snap.columns[1].col_id: ["ok"],
        }


def test_spreadsheet_leading_col_shift_retry_clears_stale_unparsable_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_LeadingColShiftError retry clears unparsable_overrides_out so pass 1 cannot leak."""
    # Fake workbook/sheet where rows 0..4 start at col 1 (col 1 has 'bad' for integer override on
    # column index 0 in pass 1), and row 5 shifts left to col 0 (so col 0 is all valid ints in
    # pass 2, while 'bad' moved to col 1 which is auto/text!).
    monkeypatch.setattr(spreadsheet, "_LEADING_COL_PROBE_ROWS", 2)

    class _FakeSheet:
        height = 6
        width = 2

        def iter_rows(self):
            yield [None, "num"]
            yield [None, "bad_in_pass1"]
            yield [None, "2"]
            yield [None, "3"]
            yield ["10", "4"]
            yield ["20", "5"]

    class _FakeWorkbook:
        sheet_names = ["S1"]

        def get_sheet_by_name(self, _name: str):
            return _FakeSheet()

        def close(self) -> None:
            pass

    monkeypatch.setattr(spreadsheet, "_open_workbook", lambda _p: _FakeWorkbook())

    fake_path = tmp_path / "shifted.xlsx"
    fake_path.write_bytes(b"")
    overrides: dict[str, dict[int, str]] = {}
    with TempStore(temp_root=tmp_path / "tmp") as store:
        snap = spreadsheet.import_spreadsheet_to_ipc(
            CsvImportConfig(
                path=fake_path,
                has_header=True,
                all_as_text=False,
                column_types={0: "integer"},
                source_format="spreadsheet",
                sheet_name="S1",
            ),
            store,
            unparsable_overrides_out=overrides,
        )
        assert len(snap.columns) == 2
        # In pass 2, col 0 has only "" / "10" / "20" (all valid or empty ints!) —
        # stale "bad_in_pass1" from pass 1 MUST NOT linger in overrides!
        assert overrides == {}


def test_json_integer_overflow_retry_clears_stale_unparsable_overrides(
    tmp_path: Path,
) -> None:
    """_JsonIntegerOverflowError retry clears unparsable_overrides_out before pass 2."""
    # Record 0 has unparsable integer "oops" in col 0 ("a"); record 1 triggers >64-bit integer
    # overflow in ijson(use_float=True) on col 1 ("big").
    json_path = tmp_path / "overflow_retry.json"
    json_path.write_text(
        '[{"a": "oops", "big": 1}, {"a": "42", "big": 99999999999999999999999999999999}]\n',
        encoding="utf-8",
    )
    overrides: dict[str, dict[int, str]] = {"stale_col": {99: "stale_val"}}
    with TempStore(temp_root=tmp_path / "tmp") as store:
        snap = json_importer.import_json_to_ipc(
            CsvImportConfig(
                path=json_path,
                all_as_text=False,
                column_types={0: "integer"},
                source_format="json",
            ),
            store,
            unparsable_overrides_out=overrides,
        )
        assert snap.total_rows == 2
        # Stale entry from before/during pass 1 must have been cleared on retry
        assert "stale_col" not in overrides
        assert overrides == {snap.columns[0].col_id: {0: "oops"}}


@pytest.mark.parametrize("padding_before", [False, True])
def test_ooxml_sparse_matrix_bomb_over_2mib_without_dimension_blocked(
    tmp_path: Path, padding_before: bool
) -> None:
    """Worksheet XMLs >2 MiB without <dimension> must still be scanned for sparse bombs."""
    xlsx_path = tmp_path / f"bomb_over_2mb_{padding_before}.xlsx"
    pad = " " * 2_100_000
    body = (
        '<sheetData>'
        '<row r="1"><c r="A1"><v>1</v></c></row>'
        '<row r="1048576"><c r="XFD1048576"><v>2</v></c></row>'
        '</sheetData>'
    )
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        + (f"<!--{pad}-->{body}" if padding_before else f"{body}<!--{pad}-->")
        + "</worksheet>"
    )
    with zipfile.ZipFile(xlsx_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)

    with pytest.raises(spreadsheet.SpreadsheetImportError):
        spreadsheet._validate_zip_spreadsheet_safety(xlsx_path)  # noqa: SLF001
