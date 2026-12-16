"""Phase 2 tests: CsvEngine, streaming exporter, fetch_page, Undo/Redo GC, and Viewport GUI."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pytest
from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtWidgets import QHeaderView

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import (
    INSERTED_ROW_BIT,
    MAX_UNDO_STEPS,
    CancelToken,
    ColumnRef,
    CsvExportConfig,
    CsvImportConfig,
    OperationCancelledError,
)
from csv_editor.ui.dialogs.export_dialog import ExportDialog
from csv_editor.ui.dialogs.import_wizard import ImportWizardDialog
from csv_editor.ui.main_window import ROW_HEIGHT_PX, MainWindow
from csv_editor.ui.table_model import MAX_CACHED_PAGES, VirtualCsvTableModel
from csv_editor.ui.workers import ProgressDialog, TaskWorker


def _write_uint32_ipc(path: Path, row_ids: list[int]) -> Path:
    schema = pa.schema([pa.field("row_id", pa.uint32())])
    batch = pa.RecordBatch.from_arrays([pa.array(row_ids, type=pa.uint32())], schema=schema)
    out = pa.OSFile(str(path), "wb")
    try:
        writer = pa_ipc.new_file(out, schema, options=pa_ipc.IpcWriteOptions(compression=None))
        writer.write_batch(batch)
        writer.close()
    finally:
        out.close()
    return path


def _write_sidecar_ipc(path: Path, col_name: str, values: list[str]) -> Path:
    schema = pa.schema([pa.field(col_name, pa.string())])
    batch = pa.RecordBatch.from_arrays([pa.array(values, type=pa.string())], schema=schema)
    out = pa.OSFile(str(path), "wb")
    try:
        writer = pa_ipc.new_file(out, schema, options=pa_ipc.IpcWriteOptions(compression=None))
        writer.write_batch(batch)
        writer.close()
    finally:
        out.close()
    return path


# ---------------------------------------------------------------------------
# Engine: fetch_page, Export, Row Masks, Overlay, Cancellation
# ---------------------------------------------------------------------------


def test_fetch_page_eof_and_pure_python_types(tmp_csv_dir: Path, tmp_path: Path) -> None:
    csv_path = tmp_csv_dir / "sample.csv"
    lines = ["id;name;price"] + [f"{i};Item_{i};{i * 1.5:.2f}" for i in range(150)]
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        assert snap.total_rows == 150
        assert snap.visible_rows == 150
        assert engine.get_cell_formula(0, snap.columns[0].col_id) is None

        # Normal page
        page = engine.fetch_page(0, 10)
        assert len(page[snap.columns[0].col_id]) == 10
        assert page[snap.columns[0].col_id][0] == 0
        assert page[snap.columns[1].col_id][9] == "Item_9"

        # Verify pure Python lists & scalars (never live PyArrow objects)
        for vals in page.values():
            assert type(vals) is list
            for v in vals:
                assert not isinstance(v, (pa.Array, pa.ChunkedArray, pa.Scalar, pa.Buffer))

        # Partial page at EOF (rows 145..149 -> only 5 rows, not 20)
        eof_page = engine.fetch_page(145, 20)
        assert len(eof_page[snap.columns[0].col_id]) == 5
        assert eof_page[snap.columns[0].col_id] == [145, 146, 147, 148, 149]

        # Beyond EOF -> empty lists for each requested column
        beyond = engine.fetch_page(150, 10)
        assert all(v == [] for v in beyond.values())
        assert set(beyond.keys()) == {c.col_id for c in snap.columns}

        # Column subset
        sub = engine.fetch_page(148, 5, col_ids=[snap.columns[1].col_id])
        assert list(sub.keys()) == [snap.columns[1].col_id]
        assert sub[snap.columns[1].col_id] == ["Item_148", "Item_149"]


def test_export_csv_dialects_encodings_and_eol(tmp_csv_dir: Path, tmp_path: Path) -> None:
    csv_path = tmp_csv_dir / "source.csv"
    csv_path.write_text(
        'code;text;note\n001;"Hallo, Welt";Ümlaut € 😀\n002;"Zeile1\nZeile2";OK\n',
        encoding="utf-8",
        newline="\n",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))

        # 1. Comma + LF + UTF-8
        out_lf = tmp_csv_dir / "out_lf.csv"
        progress_events: list[int] = []
        engine.export_csv(
            CsvExportConfig(
                path=out_lf,
                encoding="utf-8",
                delimiter=",",
                quote_char='"',
                line_terminator="\n",
                include_header=True,
            ),
            progress=lambda pct, _msg: progress_events.append(pct),
        )
        raw_lf = out_lf.read_bytes()
        assert b"\r\n" not in raw_lf
        assert b'001,"Hallo, Welt",'.decode("utf-8").encode("utf-8") in raw_lf
        assert progress_events[-1] == 100

        # 2. Tab + CR + cp1252 (Phase 34d: strict by default; explicit opt-out replaces emoji)
        out_cp1252 = tmp_csv_dir / "out_cp1252.tsv"
        with pytest.raises(UnicodeEncodeError):
            engine.export_csv(
                CsvExportConfig(
                    path=out_cp1252,
                    encoding="cp1252",
                    delimiter="\t",
                    quote_char="'",
                    line_terminator="\r",
                    include_header=False,
                )
            )
        assert not out_cp1252.exists()

        engine.export_csv(
            CsvExportConfig(
                path=out_cp1252,
                encoding="cp1252",
                delimiter="\t",
                quote_char="'",
                line_terminator="\r",
                include_header=False,
                strict_encoding=False,
            )
        )
        decoded = out_cp1252.read_bytes().decode("cp1252")
        assert "\r" in decoded
        assert "code\ttext\tnote" not in decoded
        assert "Ümlaut € ?" in decoded


def test_export_respects_row_masks_only_visible_and_overlay(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = tmp_csv_dir / "rows.csv"
    csv_path.write_text(
        "id;val\n0;A\n1;B\n2;C\n3;D\n4;E\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))

        # Simulate deleted row 1 + an inserted synthetic row at the end in base_row_ids
        inserted_id = INSERTED_ROW_BIT | 0
        base_ids_path = _write_uint32_ipc(
            engine._temp_store.next_path("rows"),
            [0, 2, 3, 4, inserted_id],
        )
        # Simulate an active filter showing only physical rows [4, 2, inserted_id]
        view_ids_path = _write_uint32_ipc(
            engine._temp_store.next_path("rows"),
            [4, 2, inserted_id],
        )

        overlay = {
            snap0.columns[1].col_id: {
                2: "C_EDITED",
                inserted_id: "NEW_ROW",
            }
        }
        snap1 = replace(
            snap0,
            description="Filter + Edit",
            base_row_ids_path=base_ids_path,
            total_rows=5,
            view_row_ids_path=view_ids_path,
            visible_rows=3,
            overlay_version=1,
        )
        engine._push_snapshot(snap1, overlay=overlay)

        # fetch_page uses view_row_ids + overlay
        page = engine.fetch_page(0, 10)
        assert page[snap0.columns[1].col_id] == ["E", "C_EDITED", "NEW_ROW"]

        # Export only_visible=True -> 3 rows in view order
        out_vis = tmp_csv_dir / "vis.csv"
        engine.export_csv(
            CsvExportConfig(path=out_vis, delimiter=";", line_terminator="\n"),
            only_visible=True,
        )
        assert out_vis.read_text(encoding="utf-8").splitlines() == [
            "id;val",
            "4;E",
            "2;C_EDITED",
            ";NEW_ROW",
        ]

        # Export only_visible=False -> all 5 base rows with overlay applied
        out_all = tmp_csv_dir / "all.csv"
        engine.export_csv(
            CsvExportConfig(path=out_all, delimiter=";", line_terminator="\n"),
            only_visible=False,
        )
        assert out_all.read_text(encoding="utf-8").splitlines() == [
            "id;val",
            "0;A",
            "2;C_EDITED",
            "3;D",
            "4;E",
            ";NEW_ROW",
        ]


def test_export_cancellation_removes_partial_file(tmp_csv_dir: Path, tmp_path: Path) -> None:
    csv_path = tmp_csv_dir / "cancel.csv"
    csv_path.write_text("a;b\n1;2\n3;4\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        token = CancelToken()
        token.cancel()
        out_path = tmp_csv_dir / "aborted.csv"

        with pytest.raises(OperationCancelledError):
            engine.export_csv(CsvExportConfig(path=out_path), cancel=token)

        assert not out_path.exists()


# ---------------------------------------------------------------------------
# Engine: Undo/Redo & TempStore Garbage Collection
# ---------------------------------------------------------------------------


def test_undo_redo_and_temp_store_gc_at_max_steps(tmp_csv_dir: Path, tmp_path: Path) -> None:
    csv_path = tmp_csv_dir / "gc.csv"
    csv_path.write_text("k;v\n1;init\n2;init\n", encoding="utf-8")

    engine = CsvEngine(temp_root=tmp_path / "temp")
    session_dir = engine._temp_store.session_dir
    try:
        base_snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        assert not engine.can_undo()
        assert not engine.can_redo()

        with pytest.raises(RuntimeError):
            engine.undo()

        sidecar_paths: list[Path] = []
        # Push MAX_UNDO_STEPS + 5 snapshots, each replacing column 1 with a new sidecar
        total_pushes = MAX_UNDO_STEPS + 5
        for step in range(1, total_pushes + 1):
            sc_path = _write_sidecar_ipc(
                engine._temp_store.next_path("sidecar"),
                "c1",
                [f"v{step}_0", f"v{step}_1"],
            )
            sidecar_paths.append(sc_path)
            # Open reader to verify Windows-safe handle closing before unlink!
            engine._temp_store.open_reader(sc_path)

            new_cols = (
                base_snap.columns[0],
                ColumnRef(
                    col_id="c1",
                    name="v",
                    ipc_path=sc_path,
                    physical_name="c1",
                    dtype=pl.String(),
                ),
            )
            snap = replace(base_snap, description=f"Step {step}", columns=new_cols)
            engine._push_snapshot(snap)

        # Undo stack must be capped at MAX_UNDO_STEPS
        assert len(engine._undo_stack) == MAX_UNDO_STEPS

        # Earliest sidecars that fell off the undo stack MUST be deleted from disk
        # Snapshot 0 (base) + sidecars 0..3 (steps 1..4) fell off the stack of 25
        for evicted_path in sidecar_paths[:4]:
            assert not evicted_path.exists()

        # Most recent sidecar must still exist and be readable
        assert sidecar_paths[-1].exists()
        assert engine.fetch_page(0, 2)["c1"] == [f"v{total_pushes}_0", f"v{total_pushes}_1"]

        # Undo 2 steps, then verify redo works
        u1 = engine.undo()
        assert u1.description == f"Step {total_pushes - 1}"
        assert engine.can_redo()
        r1 = engine.redo()
        assert r1.description == f"Step {total_pushes}"
        assert not engine.can_redo()

        # Undo 1 step and branch with a new snapshot -> discarded redo sidecar must be GC'd
        engine.undo()
        discarded_redo_file = sidecar_paths[-1]
        assert discarded_redo_file.exists()

        branch_sc = _write_sidecar_ipc(
            engine._temp_store.next_path("sidecar"),
            "c1",
            ["branch_0", "branch_1"],
        )
        branch_snap = replace(
            base_snap,
            description="Branch",
            columns=(
                base_snap.columns[0],
                ColumnRef(
                    col_id="c1",
                    name="v",
                    ipc_path=branch_sc,
                    physical_name="c1",
                    dtype=pl.String(),
                ),
            ),
        )
        engine._push_snapshot(branch_snap)

        assert not engine.can_redo()
        assert not discarded_redo_file.exists()
        assert branch_sc.exists()
    finally:
        engine.close()

    assert not session_dir.exists()


# ---------------------------------------------------------------------------
# UI Tests (VirtualCsvTableModel, Workers, Dialogs, MainWindow)
# ---------------------------------------------------------------------------


def test_virtual_table_model_headers_async_fetch_and_lru_eviction(
    qtbot: Any, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    csv_path = tmp_csv_dir / "grid.csv"
    # 200 rows with page_size=16 -> 13 pages (tests LRU eviction beyond 8 pages!)
    lines = ["first;second"] + [f"r{i};val_{i}" for i in range(200)]
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        model = VirtualCsvTableModel(
            engine,
            page_size=16,
            max_cached_pages=MAX_CACHED_PAGES,
            debounce_ms=0,
        )
        model.set_snapshot(snap)

        # Calc-style headers
        assert model.headerData(0, Qt.Orientation.Horizontal) == "A: first"
        assert model.headerData(1, Qt.Orientation.Horizontal) == "B: second"
        assert model.headerData(0, Qt.Orientation.Vertical) == "1"
        assert model.data_row_count == 200
        assert model.data_col_count == 2
        assert model.rowCount() == 210
        assert model.columnCount() == 12

        # Wait for page 0 async fetch triggered by set_snapshot
        qtbot.waitUntil(lambda: model.data(model.index(0, 0)) == "r0", timeout=3000)
        assert model.data(model.index(15, 1)) == "val_15"

        # Cache miss on last page returns "" immediately, then loads asynchronously
        last_idx = model.index(199, 1)
        assert model.data(last_idx) == ""
        qtbot.waitUntil(lambda: model.data(last_idx) == "val_199", timeout=3000)

        # Load > MAX_CACHED_PAGES distinct pages and verify LRU cap is strictly enforced
        for p in range(12):
            row = p * 16
            idx = model.index(row, 0)
            model.data(idx)
            qtbot.waitUntil(lambda i=idx, r=row: model.data(i) == f"r{r}", timeout=3000)

        assert len(model.cached_page_indices) <= MAX_CACHED_PAGES
        QThreadPool.globalInstance().waitForDone(2000)


def test_task_worker_and_progress_dialog_cancel(qtbot: Any) -> None:
    token = CancelToken()
    dlg = ProgressDialog("Test", "Läuft...", token, modal=False)
    qtbot.addWidget(dlg)

    cancelled_flag: list[bool] = []

    def _work(cancel: CancelToken, progress: Any) -> str:
        progress(10, "Schritt 1")
        while not cancel.is_cancelled:
            cancel.raise_if_cancelled()
        cancel.raise_if_cancelled()
        return "done"

    worker = TaskWorker(_work, cancel_token=token)
    worker.signals.progress.connect(dlg.update_progress)
    worker.signals.cancelled.connect(lambda: cancelled_flag.append(True))
    worker.signals.cancelled.connect(dlg.mark_finished)

    QThreadPool.globalInstance().start(worker)
    dlg.request_cancel()
    assert token.is_cancelled
    assert not dlg.cancel_button.isEnabled()

    qtbot.waitUntil(lambda: len(cancelled_flag) == 1, timeout=3000)
    QThreadPool.globalInstance().waitForDone(2000)


def test_import_wizard_export_dialog_and_main_window(
    qtbot: Any, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    csv_path = tmp_csv_dir / "wizard.csv"
    csv_path.write_text("col_a;col_b\n001;Alpha\n002;Beta\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        # ImportWizardDialog live preview
        wizard = ImportWizardDialog(engine, csv_path)
        qtbot.addWidget(wizard)
        assert wizard.preview_table.columnCount() == 2
        assert wizard.preview_table.rowCount() == 2

        wizard.has_header_check.setChecked(False)
        assert wizard.preview_table.rowCount() == 3

        wizard.all_as_text_check.setChecked(True)
        cfg = wizard.get_config()
        assert cfg.all_as_text is True
        assert cfg.has_header is False
        assert cfg.delimiter == ";"

        # ExportDialog config
        out_path = tmp_csv_dir / "exported.csv"
        exp_dlg = ExportDialog(default_path=out_path, has_active_filters=True)
        qtbot.addWidget(exp_dlg)
        assert exp_dlg.only_visible() is False
        exp_cfg = exp_dlg.get_config()
        assert exp_cfg.path == out_path
        assert exp_cfg.delimiter == ";"
        assert exp_cfg.line_terminator == "\r\n"

        # MainWindow fixed row height & status bar
        win = MainWindow(engine=engine)
        qtbot.addWidget(win)
        vheader = win.table_view.verticalHeader()
        assert vheader.sectionResizeMode(0) == QHeaderView.ResizeMode.Fixed
        assert vheader.defaultSectionSize() == ROW_HEIGHT_PX
        assert "RAM:" in win.ram_label.text()

        # Load via engine and refresh model
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        win.table_model.set_snapshot(snap)
        win._update_ui_state()
        assert "2" in win.row_count_label.text()
        QThreadPool.globalInstance().waitForDone(2000)


def test_ui_layer_has_no_pyarrow_imports() -> None:
    ui_dir = Path(__file__).resolve().parents[1] / "src" / "csv_editor" / "ui"
    for py_file in ui_dir.rglob("*.py"):
        source = py_file.read_text(encoding="utf-8")
        assert "import pyarrow" not in source, f"Forbidden pyarrow import in {py_file}"
        assert "from pyarrow" not in source, f"Forbidden pyarrow import in {py_file}"

