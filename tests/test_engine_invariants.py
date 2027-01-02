"""Phase 33 tests: Architecture hygiene, combined state invariants, and failure recovery.

Covers:
1. Architectural invariants (no private cross-module imports in `src/csv_editor/engine/`,
   no circular imports, Qt-free engine, pyarrow-free UI, TempStore encapsulation).
2. Combined Undo/Redo + Filter + Sort + Row/Cell Delete + EditOverlay + Nulls/Mixed Types
   across both `eco` (disk-spilled) and `auto` (RAM-first) profiles.
3. Cooperative cancellation (`CancelToken`) and simulated write-failure (`OSError`) recovery:
   aborted or failed operations must never corrupt `current_snapshot`, leak pinned snapshots,
   or leave orphaned files in `TempStore`.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from csv_editor.engine.csv_engine import (
    CsvEngine,
    _build_number_series_fn,
    _build_series_fn,
)
from csv_editor.engine.temp_store import ManagedIpcWriter, TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    MAX_UNDO_STEPS,
    OVERLAY_PROMOTION_THRESHOLD,
    CancelToken,
    CsvExportConfig,
    CsvImportConfig,
    FilterCondition,
    MemoryMode,
    OperationCancelledError,
    SortSpec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "src" / "csv_editor" / "engine"
UI_DIR = REPO_ROOT / "src" / "csv_editor" / "ui"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_mixed_csv(path: Path) -> Path:
    rows = [
        "id;category;amount;label",
        "1;A;10;alpha",
        "2;B;;beta",
        "3;A;30;gamma",
        "4;C;20;delta",
        "5;B;10;alpha",
        "6;;50;epsilon",
        "7;A;40;",
        "8;C;30;zeta",
        "9;B;25;eta",
        "10;A;15;theta",
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _tracked_temp_paths(engine: CsvEngine) -> set[Path]:
    with engine._temp_store._lock:  # noqa: SLF001
        return set(engine._temp_store._tracked_files)  # noqa: SLF001


def _disk_arrow_files(engine: CsvEngine) -> set[Path]:
    sdir = engine._temp_store.session_dir  # noqa: SLF001
    if not sdir.exists():
        return set()
    return {p.resolve() for p in sdir.glob("*.arrow")}


def _assert_engine_invariants(engine: CsvEngine, export_dir: Path | None = None) -> None:
    """Assert structural, TempStore, pinning, and readability invariants on `engine`."""
    snap = engine.current_snapshot
    assert 0 <= snap.visible_rows <= snap.total_rows
    assert engine._pinned_snapshots == []  # noqa: SLF001

    # Every active_filter / active_sort col_id MUST exist in snapshot.columns (Phase 34b invariant)
    valid_col_ids = {c.col_id for c in snap.columns}
    for flt in snap.active_filters:
        assert flt.col_id in valid_col_ids, f"Orphaned active_filter col_id: {flt.col_id!r}"
    for srt in snap.active_sorts:
        assert srt.col_id in valid_col_ids, f"Orphaned active_sort col_id: {srt.col_id!r}"

    # All tracked TempStore paths must be referenced by current/undo/redo snapshots (no orphans)
    referenced = {p.resolve() for p in engine._collect_referenced_paths()}  # noqa: SLF001
    tracked = _tracked_temp_paths(engine)
    orphans = tracked - referenced
    assert not orphans, f"Orphaned TempStore files detected: {orphans}"

    disk_files = _disk_arrow_files(engine)
    untracked_disk = disk_files - referenced
    assert not untracked_disk, f"Orphaned .arrow files on disk: {untracked_disk}"

    # Viewport read must match `visible_rows` and every column in `snap.columns`
    page = engine.fetch_page(0, snap.visible_rows + 5)
    assert set(page.keys()) == {c.col_id for c in snap.columns}
    for cid, vals in page.items():
        assert len(vals) == snap.visible_rows, f"Row count mismatch for {cid}"

    if export_dir is not None and snap.columns:
        out_vis = export_dir / "vis_check.csv"
        engine.export_csv(
            CsvExportConfig(path=out_vis, delimiter=";", line_terminator="\n"),
            only_visible=True,
        )
        assert out_vis.exists()


# ---------------------------------------------------------------------------
# 1. Architectural Hygiene & Contract Guard Tests
# ---------------------------------------------------------------------------


def test_engine_architecture_hygiene_no_private_cross_imports_or_cycles() -> None:
    """Enforce Phase 33 modularity laws across `src/csv_editor/`."""
    # 1. Zero private `_...` symbol imports across engine modules
    private_cross_imports: list[str] = []
    for py_file in sorted(ENGINE_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith("csv_editor") and node.module != "csv_editor.engine":
                    priv = [a.name for a in node.names if a.name.startswith("_")]
                    if priv:
                        private_cross_imports.append(
                            f"{py_file.name}: from {node.module} import {priv}"
                        )
    assert private_cross_imports == [], f"Private cross-module imports: {private_cross_imports}"

    # 2. Zero top-level circular imports within `src/csv_editor/engine/`
    graph: dict[str, set[str]] = {}
    for py_file in sorted(ENGINE_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        deps: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "csv_editor.engine":
                    for alias in node.names:
                        if (ENGINE_DIR / f"{alias.name}.py").exists():
                            deps.add(alias.name)
                elif node.module.startswith("csv_editor.engine."):
                    deps.add(node.module.split(".")[-1])
        graph[py_file.stem] = deps

    state: dict[str, int] = {}
    cycles: list[list[str]] = []

    def _dfs(u: str, path: list[str]) -> None:
        state[u] = 1
        for v in sorted(graph.get(u, ())):
            if state.get(v) == 1:
                cycles.append([*path, v])
            elif state.get(v, 0) == 0:
                _dfs(v, [*path, v])
        state[u] = 2

    for mod in sorted(graph):
        if state.get(mod, 0) == 0:
            _dfs(mod, [mod])
    assert cycles == [], f"Circular engine imports detected: {cycles}"

    # 3. Engine & i18n must stay 100% PySide6-free; UI must stay 100% pyarrow-free
    for py_file in [*sorted(ENGINE_DIR.glob("*.py")), REPO_ROOT / "src" / "csv_editor" / "i18n.py"]:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("PySide6"), f"PySide6 in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("PySide6"), f"PySide6 in {py_file}"

    for py_file in sorted(UI_DIR.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("pyarrow"), f"pyarrow in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("pyarrow"), f"pyarrow in {py_file}"

    # 4. Direct pa.OSFile / pa.ipc.new_file / pa.ipc.open_file restricted to temp_store.py
    for py_file in sorted(ENGINE_DIR.glob("*.py")):
        if py_file.name == "temp_store.py":
            continue
        text = py_file.read_text(encoding="utf-8")
        assert "pa.OSFile(" not in text, f"Direct pa.OSFile in {py_file.name}"
        assert "ipc.new_file(" not in text, f"Direct ipc.new_file in {py_file.name}"
        assert "ipc.open_file(" not in text, f"Direct ipc.open_file in {py_file.name}"

    # 5. Facade modularity & backwards-compatible re-exports intact
    facade_lines = (ENGINE_DIR / "csv_engine.py").read_text(encoding="utf-8").splitlines()
    assert len(facade_lines) <= 1_150, f"csv_engine.py grew too large: {len(facade_lines)} lines"
    assert callable(_build_number_series_fn)
    assert callable(_build_series_fn)
    for mod_name in ("_arrow_utils.py", "_autofill.py", "_columns.py", "_editing.py"):
        assert (ENGINE_DIR / mod_name).is_file(), f"Missing extracted module {mod_name}"


# ---------------------------------------------------------------------------
# 2. Combined Undo/Redo + Filter + Sort + Delete + Overlay + Nulls/Mixed Types
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("memory_mode", ["eco", "auto"])
def test_combined_undo_redo_filter_sort_delete_overlay_nulls_and_mixed_types(
    tmp_path: Path, memory_mode: MemoryMode
) -> None:
    """Exercise chained operations with nulls, mixed types, formulas, and full Undo/Redo."""
    csv_path = _write_mixed_csv(tmp_path / "mixed.csv")
    export_dir = tmp_path / "exports"
    export_dir.mkdir()

    checkpoints: list[tuple[int, int, tuple[str, ...], dict[str, list[Any]], int]] = []

    def _record_checkpoint(engine: CsvEngine) -> None:
        _assert_engine_invariants(engine, export_dir=export_dir)
        snap = engine.current_snapshot
        page = engine.fetch_page(0, snap.visible_rows)
        col_names = tuple(c.name for c in snap.columns)
        recipe_len = len(engine.get_active_recipe().steps)
        checkpoints.append((snap.total_rows, snap.visible_rows, col_names, page, recipe_len))

    with CsvEngine(temp_root=tmp_path / "temp", memory_mode=memory_mode) as engine:
        s0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        c_id, c_cat, c_amt, c_lbl = (c.col_id for c in s0.columns)
        _record_checkpoint(engine)

        # 1. Mixed-type overlay edits (string + None in numeric column) + literal '=' text
        engine.set_cells(
            [
                (0, c_amt, "not_a_number"),
                (2, c_amt, None),
                (3, c_lbl, "=A4*10"),
            ]
        )
        assert engine.fetch_page(0, 4, [c_amt, c_lbl])[c_amt][:3] == ["not_a_number", None, None]
        assert engine.fetch_page(3, 1, [c_lbl])[c_lbl] == ["=A4*10"]
        _record_checkpoint(engine)

        # 2. Insert synthetic rows and edit them
        engine.insert_rows(1, count=2)
        _record_checkpoint(engine)
        engine.set_cells([(1, c_cat, "A"), (1, c_amt, 99), (2, c_cat, None), (2, c_lbl, "ins")])
        _record_checkpoint(engine)

        # 3. Filter + multi-column Sort (with nulls & mixed types in amount!)
        engine.apply_filters_and_sort(
            filters=[FilterCondition(col_id=c_cat, op="not_empty")],
            sorts=[
                SortSpec(col_id=c_cat, descending=False, nulls_last=True),
                SortSpec(col_id=c_amt, descending=True, nulls_last=True),
            ],
        )
        _record_checkpoint(engine)

        # 4. Edit a cell while filtered & sorted (must stick to its physical row ID)
        engine.set_cells([(0, c_lbl, "edited_in_filtered_view")])
        _record_checkpoint(engine)

        # 5. Delete visual rows while filtered & sorted
        engine.delete_visual_rows([slice(1, 3)])
        _record_checkpoint(engine)

        # 6. Delete cells & shift up + left while filtered & sorted
        engine.delete_cells_shift(slice(0, 1), [c_lbl], direction="up")
        _record_checkpoint(engine)
        engine.delete_cells_shift(slice(0, 2), [c_amt], direction="left")
        _record_checkpoint(engine)

        # 7. Auto-fill series + column duplicate/rename/reorder
        engine.auto_fill(slice(0, 1), slice(0, 4), [c_id])
        _record_checkpoint(engine)
        s_dup = engine.duplicate_column(c_lbl, new_name="lbl_copy")
        dup_id = next(c.col_id for c in s_dup.columns if c.name == "lbl_copy")
        _record_checkpoint(engine)
        engine.rename_column(dup_id, "lbl_renamed")
        _record_checkpoint(engine)
        engine.reorder_columns([dup_id, c_id, c_cat, c_amt, c_lbl])
        _record_checkpoint(engine)

        # 8. Phantom-grid materialization + TSV paste extending rows & cols
        cur_v = engine.current_snapshot.visible_rows
        cur_c = len(engine.current_snapshot.columns)
        engine.materialize_and_set_cells([(cur_v + 1, cur_c + 1, "phantom_val")])
        _record_checkpoint(engine)
        engine.paste_tsv_block(
            engine.current_snapshot.visible_rows - 1,
            0,
            '"multi\nline"\tpasted_b\nnew_row_a\tnew_row_b\n',
        )
        _record_checkpoint(engine)

        # 9. Deduplicate while filtered & clear filters/sorts
        engine.deduplicate([c_cat], keep="first")
        _record_checkpoint(engine)
        engine.apply_filters_and_sort([], [])
        _record_checkpoint(engine)

        # 10. Walk ALL the way back with Undo and verify exact equality at every checkpoint
        for idx in range(len(checkpoints) - 2, -1, -1):
            assert engine.can_undo()
            engine.undo()
            _assert_engine_invariants(engine)
            exp_tot, exp_vis, exp_names, exp_page, exp_rec = checkpoints[idx]
            snap = engine.current_snapshot
            assert snap.total_rows == exp_tot
            assert snap.visible_rows == exp_vis
            assert tuple(c.name for c in snap.columns) == exp_names
            assert engine.fetch_page(0, snap.visible_rows) == exp_page
            assert len(engine.get_active_recipe().steps) == exp_rec

        assert not engine.can_undo()

        # 11. Walk ALL the way forward with Redo and verify exact equality at every checkpoint
        for idx in range(1, len(checkpoints)):
            assert engine.can_redo()
            engine.redo()
            _assert_engine_invariants(engine)
            exp_tot, exp_vis, exp_names, exp_page, exp_rec = checkpoints[idx]
            snap = engine.current_snapshot
            assert snap.total_rows == exp_tot
            assert snap.visible_rows == exp_vis
            assert tuple(c.name for c in snap.columns) == exp_names
            assert engine.fetch_page(0, snap.visible_rows) == exp_page
            assert len(engine.get_active_recipe().steps) == exp_rec

        assert not engine.can_redo()


# ---------------------------------------------------------------------------
# 3. Cancellation & Simulated Write-Failure Recovery Tests
# ---------------------------------------------------------------------------


def test_cancelled_operations_leave_snapshot_and_temp_store_clean(tmp_path: Path) -> None:
    """Every cancellable operation must roll back cleanly with zero leaked temp files."""
    csv_path = tmp_path / "cancel_cases.csv"
    with open(csv_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("id;grp;val\n")
        for i in range(400):
            fh.write(f"{i};G{i % 4};{i * 3}\n")

    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="eco") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        c_id, c_grp, c_val = (c.col_id for c in snap0.columns)
        # Put engine into a filtered + edited state so multi-pass row-ID writes are exercised
        engine.set_cells([(0, c_val, "=A1+1")])
        snap_base = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_grp, op="in_set", value={"G0", "G1"})],
            [SortSpec(col_id=c_id, descending=True)],
        )
        base_page = engine.fetch_page(0, snap_base.visible_rows)
        base_tracked = _tracked_temp_paths(engine)
        base_disk = _disk_arrow_files(engine)

        def _assert_clean_abort(op_name: str, fn: Any) -> None:
            with pytest.raises(OperationCancelledError):
                fn()
            assert engine.current_snapshot == snap_base, f"{op_name} mutated snapshot!"
            assert engine.fetch_page(0, snap_base.visible_rows) == base_page
            assert engine._pinned_snapshots == [], f"{op_name} leaked pinned snapshot!"  # noqa: SLF001
            assert _tracked_temp_paths(engine) == base_tracked, (
                f"{op_name} leaked tracked files: {_tracked_temp_paths(engine) - base_tracked}"
            )
            assert _disk_arrow_files(engine) == base_disk, (
                f"{op_name} leaked disk files: {_disk_arrow_files(engine) - base_disk}"
            )

        # Cancel mid-operation via progress callback (e.g. during 2nd pass of filtered delete!)
        def _make_mid_cancel(trigger_pct: int) -> tuple[CancelToken, Any]:
            tok = CancelToken()

            def _cb(pct: int, _msg: str) -> None:
                if pct >= trigger_pct:
                    tok.cancel()

            return tok, _cb

        # 1. Pre-cancelled materialize_and_set_cells / materialize_and_fill_selection
        tok = CancelToken()
        tok.cancel()
        _assert_clean_abort(
            "materialize_and_set_cells",
            lambda: engine.materialize_and_set_cells(
                [(snap_base.visible_rows + 5, 5, "x")], cancel=tok
            ),
        )
        _assert_clean_abort(
            "materialize_and_fill_selection",
            lambda: engine.materialize_and_fill_selection(
                slice(0, snap_base.visible_rows + 5), [0, 4], "fill", cancel=tok
            ),
        )

        # 2. Mid-progress cancel on filtered delete_visual_rows (after new_view_path written!)
        tok_del, cb_del = _make_mid_cancel(50)
        _assert_clean_abort(
            "delete_visual_rows_pass2",
            lambda: engine.delete_visual_rows([slice(0, 10)], cancel=tok_del, progress=cb_del),
        )

        # 3. Mid-progress cancel on auto_fill extending phantom rows
        tok_af, cb_af = _make_mid_cancel(0)
        _assert_clean_abort(
            "auto_fill_phantom",
            lambda: engine.auto_fill(
                slice(0, 1),
                slice(0, snap_base.visible_rows + 10),
                [c_id, c_val],
                cancel=tok_af,
                progress=cb_af,
            ),
        )

        # 4. Mid-progress cancel on paste_tsv_block extending rows
        tok_p, cb_p = _make_mid_cancel(5)
        big_tsv = "\n".join(f"p{i}\tG0\t{i}" for i in range(50))
        _assert_clean_abort(
            "paste_tsv_block",
            lambda: engine.paste_tsv_block(
                snap_base.visible_rows - 5, 0, big_tsv, cancel=tok_p, progress=cb_p
            ),
        )

        # 5. Mid-progress cancel on delete_cells_shift, fill_selection, transform_text, replace_all
        tok_sh = CancelToken()
        tok_sh.cancel()
        _assert_clean_abort(
            "delete_cells_shift_left",
            lambda: engine.delete_cells_shift(slice(0, 20), [c_grp], "left", cancel=tok_sh),
        )
        _assert_clean_abort(
            "fill_selection",
            lambda: engine.fill_selection(slice(0, 50), [c_grp, c_val], "Z", cancel=tok_sh),
        )
        _assert_clean_abort(
            "transform_text",
            lambda: engine.transform_text([c_grp], "lower", cancel=tok_sh),
        )
        _assert_clean_abort(
            "replace_all",
            lambda: engine.replace_all("G", "X", [c_grp], cancel=tok_sh),
        )
        _assert_clean_abort(
            "delete_filtered_rows",
            lambda: engine.delete_filtered_rows(cancel=tok_sh),
        )
        _assert_clean_abort(
            "delete_every_nth_row",
            lambda: engine.delete_every_nth_row(2, cancel=tok_sh),
        )
        _assert_clean_abort(
            "deduplicate",
            lambda: engine.deduplicate([c_grp], cancel=tok_sh),
        )
        _assert_clean_abort(
            "apply_expression_column",
            lambda: engine.apply_expression_column("calc", None, "=A1*2", "calc", cancel=tok_sh),
        )


def test_simulated_write_failures_leave_zero_orphans_and_engine_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulated disk write errors mid-operation must roll back every partial file."""
    csv_path = tmp_path / "fail_recovery.csv"
    # > 20,000 rows so vertical identity-row shift takes the multi-column sidecar streaming path
    n_rows = 22_000
    with open(csv_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("a;b;c\n")
        for i in range(n_rows):
            fh.write(f"{i};{i + 1};row_{i}\n")

    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="eco") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        c_a, c_b, c_c = (c.col_id for c in snap0.columns)
        orig_create_writer = TempStore.create_writer

        def _fail_on_nth_writer(fail_at: int) -> None:
            counter = {"n": 0}

            def _wrapped(
                self_store: TempStore, path: Path, schema: Any, *, force_disk: bool = False
            ) -> ManagedIpcWriter:
                counter["n"] += 1
                writer = orig_create_writer(self_store, path, schema, force_disk=force_disk)
                if counter["n"] == fail_at:

                    def _boom(_batch: Any) -> None:
                        raise OSError("Simulated disk full")

                    monkeypatch.setattr(writer, "write_batch", _boom)
                return writer

            monkeypatch.setattr(TempStore, "create_writer", _wrapped)

        # Case 1: Multi-column vertical identity-row `delete_cells_shift` fails on 2nd column
        # -> 1st column's completed sidecar MUST be cleaned up on rollback!
        tracked_before = _tracked_temp_paths(engine)
        disk_before = _disk_arrow_files(engine)
        _fail_on_nth_writer(fail_at=2)
        with pytest.raises(OSError, match="Simulated disk full"):
            engine.delete_cells_shift(slice(0, 5), [c_a, c_b], direction="up")
        monkeypatch.setattr(TempStore, "create_writer", orig_create_writer)
        assert engine.current_snapshot == snap0
        assert _tracked_temp_paths(engine) == tracked_before
        assert _disk_arrow_files(engine) == disk_before

        # Case 2: Filtered `insert_rows`, `delete_visual_rows`, `materialize_and_set_cells`
        # fail on 2nd row-ID write (after `new_view_path` succeeded!) -> zero orphans!
        snap_filt = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_a, op="lt", value=500)], []
        )
        tracked_f = _tracked_temp_paths(engine)
        disk_f = _disk_arrow_files(engine)

        for label, op in [
            ("insert_rows_filtered", lambda: engine.insert_rows(0, count=3)),
            ("delete_visual_rows_filtered", lambda: engine.delete_visual_rows([slice(0, 5)])),
            (
                "materialize_and_set_cells_filtered",
                lambda: engine.materialize_and_set_cells([(snap_filt.visible_rows + 2, 4, "v")]),
            ),
            (
                "paste_tsv_filtered",
                lambda: engine.paste_tsv_block(
                    snap_filt.visible_rows - 1, 0, "1\t2\t3\n4\t5\t6\n7\t8\t9\n"
                ),
            ),
        ]:
            _fail_on_nth_writer(fail_at=2)
            with pytest.raises(OSError, match="Simulated disk full"):
                op()
            monkeypatch.setattr(TempStore, "create_writer", orig_create_writer)
            assert engine.current_snapshot == snap_filt, f"{label} corrupted snapshot!"
            assert _tracked_temp_paths(engine) == tracked_f, f"{label} leaked TempStore paths!"
            assert _disk_arrow_files(engine) == disk_f, f"{label} leaked disk files!"

        # Engine remains 100% healthy and usable after repeated write failures
        snap_ok = engine.set_cells([(0, c_c, "recovered_ok")])
        assert engine.fetch_page(0, 1, [c_c])[c_c] == ["recovered_ok"]
        assert snap_ok.visible_rows == snap_filt.visible_rows
        _assert_engine_invariants(engine)


def test_pinned_snapshot_survives_undo_gc_overflow_and_releases_after_unpin(
    tmp_path: Path,
) -> None:
    """A pinned snapshot's IPC files must not be GC'd even after > MAX_UNDO_STEPS commits."""
    csv_path = _write_mixed_csv(tmp_path / "pin_gc.csv")
    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="eco") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        c_lbl = snap0.columns[3].col_id

        with engine._pin_snapshot() as (pinned_snap, _ov):  # noqa: SLF001
            # Push > MAX_UNDO_STEPS sidecar-producing ops so `snap0` falls off `_undo_stack`
            for i in range(MAX_UNDO_STEPS + 3):
                engine.transform_text([c_lbl], "upper" if i % 2 == 0 else "lower")
            # Pinned snapshot's base IPC must still be readable despite falling off Undo stack
            pinned_ipc = pinned_snap.columns[3].ipc_path
            assert pinned_ipc is not None
            reader = engine._temp_store.open_reader(pinned_ipc)  # noqa: SLF001
            assert reader.num_record_batches >= 1

        # Trigger GC via one more commit now that `snap0` is unpinned
        engine.transform_text([c_lbl], "trim")
        _assert_engine_invariants(engine)
        assert BATCH_SIZE == 65_536
        assert OVERLAY_PROMOTION_THRESHOLD == 100_000
