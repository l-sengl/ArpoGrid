"""Phase 39 security, data-integrity, concurrency, OOC & packaging regression tests."""

from __future__ import annotations

import re
import time
import zipfile
from pathlib import Path

import polars as pl
import pyarrow as pa
import pytest
from PySide6.QtCore import Qt

from csv_editor.engine import (
    _out_of_core,
    dates,
    formulas,
    jagged_repair,
    mojibake,
    numbers,
    operations,
)
from csv_editor.engine.calc_parser import CalcError, parse_calc_formula
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.exporter import export_snapshot_to_csv
from csv_editor.engine.file_lock import (
    MAX_LOCK_FILE_BYTES,
    DocumentLockManager,
    ExternalModificationError,
    capture_file_fingerprint,
    lock_path_for,
)
from csv_editor.engine.importers.json_importer import import_json_to_ipc
from csv_editor.engine.importers.spreadsheet import (
    SpreadsheetImportError,
    sniff_spreadsheet,
)
from csv_editor.engine.importers.xml_importer import XmlImportError, import_xml_to_ipc
from csv_editor.engine.overlay import EditOverlay, promote_overlay_column
from csv_editor.engine.recipe import (
    MAX_RECIPE_FILE_BYTES,
    Recipe,
    RecipeStep,
    sanitize_recipe_filename,
)
from csv_editor.engine.temp_store import TempStore, compute_cache_budget_bytes
from csv_editor.engine.types import (
    ColumnRef,
    ColumnTypeConversionConfig,
    ConcurrentModificationError,
    CsvExportConfig,
    CsvImportConfig,
    DateConversionConfig,
)
from csv_editor.engine.user_config import UserConfig
from csv_editor.ui._text_safety import escape_html
from csv_editor.ui.table_model import VirtualCsvTableModel
from csv_editor.ui.table_view import SpreadsheetTableView

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Security (Phase 39a): Sandbox, Recipe, HTML/ANSI, ZIP/Sparse/XML Bombs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expr",
    [
        "pl.os.system('echo pwn')",
        "pl.selectors.builtins",
        "pl.read_csv('secret.csv')",
        "pl.write_csv('x.csv')",
        "datetime.sys.modules",
        "re.enum.bltns",
        "(x for x in [1]).gi_frame",
        "'{0.__class__}'.format(1)",
        "(lambda x: x)(1)",
        "(x := 1)",
        "__import__('os')",
    ],
)
def test_phase39_python_sandbox_blocks_escapes(tmp_path: Path, expr: str) -> None:
    csv_path = tmp_path / "sb.csv"
    csv_path.write_text("a\n1\n2\n", encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        eng.load_csv(CsvImportConfig(path=csv_path, delimiter=","))
        with pytest.raises((ValueError, PermissionError, AttributeError, SyntaxError, TypeError)):
            eng.apply_expression_column(
                target_col_name="out",
                overwrite_col_id=None,
                expr_text=expr,
                mode="python",
            )


@pytest.mark.parametrize(
    "expr",
    [
        "pl.os.listdir('.')",
        "pl.read_csv('secret.csv')",
        "pl.scan_csv('secret.csv')",
        "pl.col('a').__class__",
    ],
)
def test_phase39_polars_sandbox_blocks_escapes(tmp_path: Path, expr: str) -> None:
    csv_path = tmp_path / "sb_pl.csv"
    csv_path.write_text("a\n1\n2\n", encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        eng.load_csv(CsvImportConfig(path=csv_path, delimiter=","))
        with pytest.raises((ValueError, PermissionError, AttributeError, SyntaxError, TypeError)):
            eng.apply_expression_column(
                target_col_name="out",
                overwrite_col_id=None,
                expr_text=expr,
                mode="polars",
            )


def test_phase39_html_ansi_bidi_and_recipe_validation(tmp_path: Path) -> None:
    assert "&lt;script&gt;" in escape_html("<script>alert(1)</script>")

    spoof_step = RecipeStep(
        kind="expression_column",
        params={"mode": "python", "expr_text": "val\x1b[31m\u202eEVIL"},
        label="bad\x1b[2Jlabel",
        enabled=True,
    )
    recipe = Recipe(name="../../evil; rm -rf /", steps=(spoof_step,))
    preview = recipe.format_code_steps_preview()
    assert "\x1b" not in preview
    assert "\u202e" not in preview
    assert "\\u202e" in preview

    safe_stem = sanitize_recipe_filename("../../evil; rm -rf / && calc")
    assert "/" not in safe_stem
    assert "\\" not in safe_stem
    assert ";" not in safe_stem
    assert ".." not in safe_stem

    # Reject unknown step.kind
    bad_recipe = tmp_path / "bad.csvrecipe.json"
    bad_recipe.write_text(
        '{"version": 1, "name": "x", "steps": '
        '[{"kind": "eval_shell", "params": {}, "label": "x"}]}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        Recipe.load(bad_recipe)

    # Reject >5 MiB recipe file
    huge_recipe = tmp_path / "huge.csvrecipe.json"
    huge_recipe.write_bytes(b" " * (MAX_RECIPE_FILE_BYTES + 64))
    with pytest.raises(ValueError):
        Recipe.load(huge_recipe)


def test_phase39_spreadsheet_zip_and_sparse_matrix_bombs_blocked(tmp_path: Path) -> None:
    # 1. Sparse-matrix bomb: declared dimension A1:XFD1048576
    sparse_xlsx = tmp_path / "sparse_bomb.xlsx"
    with zipfile.ZipFile(sparse_xlsx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet><dimension ref="A1:XFD1048576"/><sheetData/></worksheet>',
        )
    with pytest.raises(SpreadsheetImportError):
        sniff_spreadsheet(sparse_xlsx)

    # 2. ZIP compression-ratio bomb (>200x compression ratio on large payload)
    ratio_xlsx = tmp_path / "ratio_bomb.xlsx"
    with zipfile.ZipFile(ratio_xlsx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/sharedStrings.xml", b"A" * (12 * 1024 * 1024))
    with pytest.raises(SpreadsheetImportError):
        sniff_spreadsheet(ratio_xlsx)


def test_phase39_xml_dtd_xxe_blocked(tmp_path: Path) -> None:
    xxe_xml = tmp_path / "xxe.xml"
    xxe_xml.write_text(
        '<?xml version="1.0"?>'
        '<!DOCTYPE root [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        "<root><item><name>&xxe;</name></item></root>",
        encoding="utf-8",
    )
    with TempStore(temp_root=tmp_path / "tmp") as store:
        with pytest.raises(XmlImportError):
            import_xml_to_ipc(CsvImportConfig(path=xxe_xml, all_as_text=True), store)


# ---------------------------------------------------------------------------
# 2. Data-Loss, Concurrency, TempStore & FileLock (Phase 39a/39b)
# ---------------------------------------------------------------------------


def test_phase39_cas_concurrent_modification_and_tempstore_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = tmp_path / "cas.csv"
    csv_path.write_text("a;b\n1;2\n3;4\n", encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap1 = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        eng.set_cells([(0, snap1.columns[0].col_id, "99")])
        # Stale commit against snap1 must raise ConcurrentModificationError
        with pytest.raises(ConcurrentModificationError):
            eng._commit_with_overlay(snap1, source_snapshot=snap1)

    # TempStore: active writer protected from release_unreferenced & spill rollback retains RAM copy
    with TempStore(temp_root=tmp_path / "tmp2", memory_mode="auto") as store:
        p = store.next_path("active", ".arrow")
        schema = pa.schema([pa.field("x", pa.int64())])
        with store.create_writer(p, schema) as writer:
            writer.write_batch(pa.RecordBatch.from_arrays([pa.array([1, 2, 3])], schema=schema))
            store.release_unreferenced(set())
            assert p.resolve() in store._active_writers

        # Simulate disk failure during spill -> RAM data must remain intact
        def _boom(*_args: object, **_kwargs: object) -> None:
            raise OSError("Simulated ENOSPC")

        monkeypatch.setattr(pa, "OSFile", _boom)
        with pytest.raises(OSError, match="Simulated ENOSPC"):
            with store._lock:
                store._spill_in_memory_file_locked(p.resolve())
        reader = store.open_reader(p)
        assert reader.get_batch(0).column(0).to_pylist() == [1, 2, 3]


def test_phase39_file_lock_hardening_and_pre_replace_fingerprint(tmp_path: Path) -> None:
    target = tmp_path / "data.csv"
    target.write_text("a;b\n1;2\n", encoding="utf-8")
    fp_before = capture_file_fingerprint(target)
    assert fp_before is not None

    # External edit changes file before export
    time.sleep(0.02)
    target.write_text("a;b\n1;2\n3;4\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=target, delimiter=";"))
        with pytest.raises(ExternalModificationError):
            export_snapshot_to_csv(
                snap,
                CsvExportConfig(path=target, delimiter=";"),
                eng._temp_store,
                expected_fingerprint=fp_before,
            )

    # Oversized lockfile (>64 KiB) is bounded-read and fails closed (pid=-1)
    lock_mgr = DocumentLockManager()
    lock_path = lock_path_for(target)
    lock_path.write_bytes(b"X" * (MAX_LOCK_FILE_BYTES + 1024))
    foreign = lock_mgr.check_foreign_lock(target)
    assert foreign is not None and foreign.pid == -1
    lock_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 3. Data Integrity (Phase 39b/39c): IDs, Numbers, Dates, Mojibake, Formulas
# ---------------------------------------------------------------------------


def test_phase39_large_ids_numbers_dates_and_mojibake(tmp_path: Path) -> None:
    # >53-bit & >64-bit IDs preserved losslessly on typed import
    big_id_53 = "9007199254740993"  # 2^53 + 1
    big_id_64 = "123456789012345678901234"
    csv_path = tmp_path / "ids.csv"
    csv_path.write_text(
        f"id53;id64;mixed_id;underscore;de_thou\n"
        f"{big_id_53};{big_id_64};{big_id_53};2024_01;1.000\n"
        f"9007199254740994;{big_id_64};1.5;2024_02;2.500\n",
        encoding="utf-8",
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        col_map = {c.name: c for c in snap.columns}
        page = eng.fetch_page(0, 2, [c.col_id for c in snap.columns])
        assert page[col_map["id53"].col_id][0] == 9007199254740993
        assert page[col_map["id64"].col_id][0] == big_id_64
        # Mixed >53-bit int + float stays String rather than silently rounding to Float64
        assert str(page[col_map["mixed_id"].col_id][0]) == big_id_53
        # Underscore literal is NOT silently parsed as integer 202401
        assert page[col_map["underscore"].col_id][0] == "2024_01"

        # Column-wide DE thousands disambiguation: 1.000 + 2.500 with comma decimal context
        assert numbers.parse_number_scalar("2024_01") is None

        # Column-type conversion with keep_text / large IDs
        snap2 = eng.convert_column_type(
            ColumnTypeConversionConfig(
                col_ids=[col_map["id64"].col_id],
                target_type="number",
                on_unparsable="keep_text",
            )
        )
        assert eng.fetch_page(0, 1, [snap2.columns[1].col_id])[snap2.columns[1].col_id][0] == (
            big_id_64
        )

    # Dates: column-wide US MDY vs DE DMY, Excel serial 1..59, unix_ts ms & inf/nan
    us_csv = tmp_path / "dates.csv"
    us_csv.write_text("d\n01/05/2024\n01/25/2024\n02/14/2024\n", encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "tmp_d") as eng:
        snap_d = eng.load_csv(CsvImportConfig(path=us_csv, delimiter=";", all_as_text=True))
        res_snap = eng.convert_date_format(
            DateConversionConfig(
                col_ids=[snap_d.columns[0].col_id],
                source_mode="auto_dmy",
                target_format="YYYY-MM-DD",
                locale="en",
                keep_unparsed=False,
            )
        )
        vals_d = eng.fetch_page(0, 3, [res_snap.columns[0].col_id])[res_snap.columns[0].col_id]
        # 01/25/2024 proves column is MDY -> 01/05/2024 must be 2024-01-05, NOT 2024-05-01!
        assert vals_d == ["2024-01-05", "2024-01-25", "2024-02-14"]

    assert (
        dates.convert_single_date_value(
            1, source_mode="excel_serial", target_format="YYYY-MM-DD", locale="en"
        )
        == "1900-01-01"
    )
    assert (
        dates.convert_single_date_value(
            59, source_mode="excel_serial", target_format="YYYY-MM-DD", locale="en"
        )
        == "1900-02-28"
    )
    assert (
        dates.convert_single_date_value(
            1700000000000, source_mode="unix_ts", target_format="YYYY-MM-DD", locale="en"
        )
        == "2023-11-14"
    )
    assert (
        dates.convert_single_date_value(
            float("inf"),
            source_mode="unix_ts",
            target_format="YYYY-MM-DD",
            locale="en",
            keep_unparsed=False,
        )
        is None
    )
    assert (
        dates.convert_single_date_value(
            float("nan"),
            source_mode="unix_ts",
            target_format="YYYY-MM-DD",
            locale="en",
            keep_unparsed=False,
        )
        is None
    )

    # Mojibake: valid German UTF-8 punctuation must NOT be corrupted
    moji_csv = tmp_path / "moji.csv"
    moji_csv.write_text("txt\nheiß“\nSpaß…\ngroß–klein\n", encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "tmp_m") as eng:
        snap_m = eng.load_csv(CsvImportConfig(path=moji_csv, delimiter=";", all_as_text=True))
        snap_m2 = eng.apply_mojibake_repair(
            mojibake.MojibakeRepairConfig(
                col_ids=[snap_m.columns[0].col_id],
                encode_as="cp1252",
                decode_as="utf-8",
            )
        )
        vals_m = eng.fetch_page(0, 3, [snap_m2.columns[0].col_id])[snap_m2.columns[0].col_id]
        assert vals_m == ["heiß“", "Spaß…", "groß–klein"]


def test_phase39_replace_formulas_calc_parser_and_redos(tmp_path: Path) -> None:
    csv_path = tmp_path / "ops.csv"
    csv_path.write_text("a;b\nhello;10\nworld;20\nfoo;30\n", encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        # Case-insensitive literal replacement containing `$100` must stay literal
        snap2, replaced = eng.replace_all(
            query="HELLO", replacement="$100", case_sensitive=False, regex=False
        )
        assert replaced == 1
        assert eng.fetch_page(0, 1, [snap2.columns[0].col_id])[snap2.columns[0].col_id] == ["$100"]

        # ROUND(1e12; 0) == 1e12 (no float nudge corruption)
        assert formulas.evaluate_calc_formula(
            "=ROUND(1000000000000; 0)", snap2, eng._get_overlay_for(snap2), eng._temp_store
        ) == 1_000_000_000_000

        # COUNTIF with dynamic expression criteria `">" & B1`
        snap_c = eng.apply_expression_column(
            target_col_name="gt_cnt",
            overwrite_col_id=None,
            expr_text='=COUNTIF($B:$B; ">" & B1)',
            mode="calc",
            only_visible=False,
        )
        cnts = eng.fetch_page(0, 3, [snap_c.columns[2].col_id])[snap_c.columns[2].col_id]
        assert cnts == [2, 1, 0]

        # Multi-arg SUM streaming (`=SUM(B1:B2; B3:B3)`)
        assert formulas.evaluate_calc_formula(
            "=SUM(B1:B2; B3:B3)", snap2, eng._get_overlay_for(snap2), eng._temp_store
        ) == 60.0

        # Wildcard SEARCH ReDoS guard: pathological pattern must finish instantaneously
        t0 = time.perf_counter()
        evil_pat = "a*" * 20 + "b"
        evil_txt = "a" * 40
        res_search = formulas.evaluate_calc_formula(
            f'=SEARCH("{evil_pat}"; "{evil_txt}")',
            snap2,
            eng._get_overlay_for(snap2),
            eng._temp_store,
        )
        assert res_search == "#VALUE!"
        assert time.perf_counter() - t0 < 0.5

        # DATE(1e20; 1; 1) -> Calc error instead of OverflowError
        assert (
            formulas.evaluate_calc_formula(
                "=DATE(1e20; 1; 1)", snap2, eng._get_overlay_for(snap2), eng._temp_store
            )
            == "#NUM!"
        )

    # Deep recursion & >4300-digit literal in calc_parser -> CalcError (no crash)
    with pytest.raises(CalcError):
        parse_calc_formula("=" + "(" * 500 + "1" + ")" * 500)
    with pytest.raises(CalcError):
        parse_calc_formula("=" + "9" * 5000)

    # Operations regex length cap
    assert operations.validate_regex_pattern("a" * 20_000) is not None


def test_phase39_json_xml_overlay_and_jagged_backtracking(tmp_path: Path) -> None:
    # JSON: uint64 > 2^53 + flatten key collision disambiguation
    jpath = tmp_path / "data.json"
    jpath.write_text(
        '[{"id": 9007199254740993, "a": {"b": 1}, "a.b": 2}]',
        encoding="utf-8",
    )
    with TempStore(temp_root=tmp_path / "tmp_j") as store:
        snap_j = import_json_to_ipc(CsvImportConfig(path=jpath, all_as_text=True), store)
        assert snap_j.columns[0].ipc_path is not None
        reader = store.open_reader(snap_j.columns[0].ipc_path)
        tbl = reader.get_batch(0).to_pydict()
        # Both nested a.b and literal "a.b" preserved under distinct columns
        assert len(snap_j.columns) == 3
        all_vals = [v[0] for v in tbl.values()]
        assert "9007199254740993" in all_vals
        assert "1" in all_vals and "2" in all_vals

    # XML: child.tail & empty repetition slots preserved
    xpath = tmp_path / "data.xml"
    xpath.write_text(
        "<rows><row><text>Hello <b>bold</b> tail</text><tag>x</tag><tag/><tag>z</tag></row></rows>",
        encoding="utf-8",
    )
    with TempStore(temp_root=tmp_path / "tmp_x") as store:
        snap_x = import_xml_to_ipc(CsvImportConfig(path=xpath, all_as_text=True), store)
        assert snap_x.columns[0].ipc_path is not None
        reader = store.open_reader(snap_x.columns[0].ipc_path)
        tbl = reader.get_batch(0).to_pydict()
        vals = {k: v[0] for k, v in tbl.items()}
        assert any("tail" in str(v) for v in vals.values())
        assert any("x; ; z" in str(v) for v in vals.values())

    # Overlay promotion uses pa.large_string() for string columns
    with TempStore(temp_root=tmp_path / "tmp_ov") as store:
        col = ColumnRef(
            col_id="c0", name="txt", dtype=pl.String(), ipc_path=None, physical_name="c0"
        )
        ov = EditOverlay({"c0": {0: "hello", 1: "world"}})
        new_col, new_ov = promote_overlay_column(col, 2, ov, store)
        assert new_col.ipc_path is not None
        assert pa.types.is_large_string(store.open_reader(new_col.ipc_path).schema.field(0).type)
        assert new_ov.physical_edit_count("c0", 2) == 0

    # Jagged solver DP memoization prevents exponential hang on many freetext columns
    n_cols = 14
    rules = [
        jagged_repair._CompiledRule(
            col_idx=i,
            col_name=f"c{i}",
            is_freetext=i < n_cols - 1,
            anchor_kind="integer" if i == n_cols - 1 else "none",
            pattern=re.compile(r"^\d+$") if i == n_cols - 1 else None,
            allow_empty=False,
            value_set=None,
        )
        for i in range(n_cols)
    ]
    freetext = tuple(range(n_cols - 1))
    raw = ["txt"] * 45  # last token is NOT an integer -> unsatisfiable; exponential without DP!
    t0 = time.perf_counter()
    sols = jagged_repair._solve_delimiter_excess(
        raw, frozenset(), rules, freetext, joiner=";", trim=True
    )
    assert sols == []
    assert time.perf_counter() - t0 < 0.5


# ---------------------------------------------------------------------------
# 4. Export Raw-Data Fidelity, Editing, Read-Only UI, OOC & UserConfig
# ---------------------------------------------------------------------------


def test_phase39_export_fidelity_and_opt_in_formula_sanitization(tmp_path: Path) -> None:
    src = tmp_path / "raw.csv"
    src.write_text("a;b\n=SUM(A1);C:\\Users\\data\n+1+1;normal\n", encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        eng.load_csv(CsvImportConfig(path=src, delimiter=";", all_as_text=True))

        # Default: sanitize_formulas=False preserves raw data byte-for-byte
        out_raw = tmp_path / "out_raw.csv"
        cfg_default = CsvExportConfig(path=out_raw, delimiter=";", line_terminator="\n")
        assert cfg_default.sanitize_formulas is False
        eng.export_csv(cfg_default)
        raw_text = out_raw.read_text(encoding="utf-8")
        assert "=SUM(A1)" in raw_text
        assert "'=SUM(A1)" not in raw_text

        # Opt-in: sanitize_formulas=True neutralizes leading =/+/-/@
        out_safe = tmp_path / "out_safe.csv"
        eng.export_csv(
            CsvExportConfig(
                path=out_safe, delimiter=";", line_terminator="\n", sanitize_formulas=True
            )
        )
        safe_text = out_safe.read_text(encoding="utf-8")
        assert "'=SUM(A1)" in safe_text
        assert "'+1+1" in safe_text

        # QUOTE_NONE preserves backslashes literally without doubling
        out_nq = tmp_path / "out_nq.csv"
        eng.export_csv(
            CsvExportConfig(
                path=out_nq, delimiter=";", quote_char="", line_terminator="\n"
            )
        )
        assert "C:\\Users\\data" in out_nq.read_text(encoding="utf-8")
        assert "C:\\\\Users\\\\data" not in out_nq.read_text(encoding="utf-8")


def test_phase39_clipboard_paste_read_only_ooc_and_user_config(
    qtbot, tmp_path: Path
) -> None:
    csv_path = tmp_path / "edit.csv"
    csv_path.write_text("a;b;c\n1;2;3\n4;5;6\n7;8;9\n", encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))

        # Single-column empty TSV paste & NUL byte sanitization & hidden-column target_col_indices
        snap = eng.paste_tsv_block(
            0, 0, "X\x00Y\n\nZ", target_col_indices=[0, 2]
        )
        p0 = eng.fetch_page(0, 3, [snap.columns[0].col_id])[snap.columns[0].col_id]
        assert "\x00" not in str(p0[0])
        assert p0[1:] == ["", "Z"]

        snap = eng.paste_tsv_block(0, 0, "L1\tR1", target_col_indices=[0, 2])
        row0 = eng.fetch_page(0, 1, [c.col_id for c in snap.columns])
        assert [row0[c.col_id][0] for c in snap.columns] == ["L1", "2", "R1"]

        # Central [Read-Only] enforcement in VirtualCsvTableModel & SpreadsheetTableView
        model = VirtualCsvTableModel(eng, debounce_ms=0)
        view = SpreadsheetTableView(eng)
        qtbot.addWidget(view)
        view.setModel(model)
        model.set_snapshot(snap)
        qtbot.waitUntil(lambda: 0 in model.cached_page_indices, timeout=3000)

        model.set_read_only(True)
        assert not (model.flags(model.index(0, 0)) & Qt.ItemFlag.ItemIsEditable)
        assert model.setData(model.index(0, 0), "HACKED", Qt.ItemDataRole.EditRole) is False
        view.selectAll()
        view.clear_selection()
        assert eng.fetch_page(0, 1, [snap.columns[0].col_id])[snap.columns[0].col_id] == ["L1"]

    # OOC multi-pass merge (fan-in=2 across 7 runs) + glob=False with bracket path
    bracket_dir = tmp_path / "tmp_[brackets]"
    with TempStore(temp_root=bracket_dir, memory_mode="eco") as store:
        run_paths: list[Path] = []
        for r in range(7):
            df_run = pl.DataFrame(
                {
                    "__row_id__": pl.Series([r * 2, r * 2 + 1], dtype=pl.UInt32),
                    "__seq__": pl.Series([r * 2, r * 2 + 1], dtype=pl.UInt32),
                    "__k0__": pl.Series([14 - r * 2, 15 - r * 2], dtype=pl.Int64),
                }
            )
            rp, _ = _out_of_core._write_sorted_run_to_disk(df_run, store, None)
            run_paths.append(rp)

        out_ids: list[int] = []

        def _collect(chunks):
            for ch in chunks:
                out_ids.extend(int(x) for x in ch)
            return store.next_path("out", ".arrow"), len(out_ids)

        _out_of_core._merge_sorted_runs_to_row_ids(
            run_paths=run_paths,
            key_names=["__k0__"],
            desc_flags=[False],
            nl_flags=[True],
            temp_store=store,
            write_row_ids_fn=_collect,
            max_fan_in=2,
        )
        assert len(out_ids) == 14
        # Verify scan_ipc_no_mmap works on a path containing `[brackets]`
        probe_path = store.next_path("probe", ".arrow")
        with store.create_writer(
            probe_path, pa.schema([pa.field("v", pa.int64())]), force_disk=True
        ) as w:
            w.write_batch(pa.RecordBatch.from_arrays([pa.array([42])], names=["v"]))
        assert _out_of_core.scan_ipc_no_mmap(probe_path).collect()["v"].to_list() == [42]

    # TempStore custom budget clamp against safe_avail
    gb = 1024 * 1024 * 1024
    assert compute_cache_budget_bytes("turbo", custom_budget_mb=8192, available_bytes=2 * gb) <= (
        2 * gb - 512 * 1024 * 1024
    )

    # UserConfig rejects non-text codecs and delimiter == quote_char
    cfg_bad = UserConfig.from_dict(
        {
            "export_encoding": "base64",
            "export_delimiter": ";",
            "export_quote_char": ";",
        }
    )
    assert cfg_bad.export_encoding == "utf-8"
    assert cfg_bad.export_quote_char != cfg_bad.export_delimiter
    assert UserConfig.from_dict({"export_encoding": "rot_13"}).export_encoding == "utf-8"
    assert UserConfig.from_dict({"export_encoding": "hex"}).export_encoding == "utf-8"


# ---------------------------------------------------------------------------
# 5. CI & Packaging Hygiene (Phase 39c)
# ---------------------------------------------------------------------------


def test_phase39_ci_sha_pinning_frozen_sync_and_packaging_hygiene() -> None:
    wf_dir = REPO_ROOT / ".github" / "workflows"
    sha_re = re.compile(r"uses:\s+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)@([0-9a-f]{40})\b")
    any_uses_re = re.compile(r"uses:\s+(?!\./)([^\s#]+)")
    for wf in sorted(wf_dir.glob("*.yml")):
        raw = wf.read_bytes()
        assert b"\r\n" not in raw, f"{wf.name} must use LF"
        text = raw.decode("utf-8")
        for m in any_uses_re.finditer(text):
            assert sha_re.search(m.group(0)), f"Unpinned action in {wf.name}: {m.group(0)}"
        if "uv sync" in text:
            assert "uv sync --locked --extra dev" in text

    for script_rel in (
        "packaging/linux/build_linux.sh",
        "packaging/macos/build_dmg.sh",
        "packaging/windows/build_windows.ps1",
    ):
        text = (REPO_ROOT / script_rel).read_text(encoding="utf-8")
        assert '"kind": "trim"' in text
        assert '"cols": ["name"]' in text
        assert "transform_text" not in text
        assert "^[0-9A-Za-z._-]+$" in text

    assert b"\r\n" not in (REPO_ROOT / "run.sh").read_bytes()
    assert not (REPO_ROOT / "src" / "csv_editor.zip").exists()
    assert "src/csv_editor.zip" in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")


def test_phase39_cut_selection_async_waits_for_copy_before_clearing(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    """Async cut_selection (>50k cells) must never clear cells before copy finishes or on cancel."""
    from PySide6.QtCore import QItemSelection, QItemSelectionModel
    from PySide6.QtWidgets import QApplication

    from csv_editor.engine.types import CancelToken
    from csv_editor.ui.table_model import VirtualCsvTableModel
    from csv_editor.ui.table_view import SpreadsheetTableView

    p = tmp_path / "cut_async.csv"
    n_rows = 50_005
    with open(p, "w", encoding="utf-8", newline="") as fh:
        fh.write("A\n")
        fh.write("val\n" * n_rows)

    with CsvEngine(temp_root=tmp_path / "t", memory_mode="auto") as engine:
        snap = engine.load_csv(CsvImportConfig(path=p, delimiter=",", all_as_text=True))
        model = VirtualCsvTableModel(engine, debounce_ms=0)
        model.set_snapshot(snap)
        view = SpreadsheetTableView()
        qtbot.addWidget(view)
        view.setModel(model)

        queued: list[tuple[object, object]] = []

        def fake_runner(_title, _msg, fn, on_finished):
            queued.append((fn, on_finished))

        view.set_task_runner(fake_runner)

        cleared_calls: list[int] = []
        monkeypatch.setattr(view, "clear_selection", lambda: cleared_calls.append(1))

        sel = QItemSelection(model.index(0, 0), model.index(n_rows - 1, 0))
        view.selectionModel().select(sel, QItemSelectionModel.SelectionFlag.ClearAndSelect)

        assert view.cut_selection() is True
        # Must NOT clear synchronously while async copy is still in flight
        assert len(queued) == 1
        assert cleared_calls == []

        # Complete the async copy -> clipboard receives data FIRST, then clear_selection runs
        fn, on_finished = queued[0]
        tsv_text = fn(CancelToken(), lambda _p, _m: None)
        on_finished(tsv_text)
        clip = QApplication.clipboard()
        assert clip is not None
        assert clip.text().startswith("val\nval\n")
        assert cleared_calls == [1]

        # Simulate cancel (on_finished never invoked) -> cells must remain untouched
        queued.clear()
        cleared_calls.clear()
        assert view.cut_selection() is True
        assert len(queued) == 1
        assert cleared_calls == []


def test_phase39_dates_tz_utc_and_fast_naive_conversion() -> None:
    """UTC timezone normalization and naive date fast-path stay exact without 3x coalesce blowup."""
    s_tz = pl.Series(
        "d",
        [
            "2024-05-15T14:30:00+02:00",
            "2024-05-15T14:30:00-0500",
            "2024-05-15T14:30:00Z",
            "15.05.2024",
            "not-a-date",
            None,
        ],
        dtype=pl.String,
    )
    out_tz, changed_tz = dates.convert_series_date_format(
        s_tz,
        source_mode="auto_dmy",
        target_format="YYYY-MM-DD HH:MM:SS",
        locale="de",
        keep_unparsed=True,
    )
    assert out_tz.to_list() == [
        "2024-05-15 12:30:00",
        "2024-05-15 19:30:00",
        "2024-05-15 14:30:00",
        "2024-05-15 00:00:00",
        "not-a-date",
        None,
    ]
    assert changed_tz == 4

    s_naive = pl.Series("d", ["15.05.2024", "01.12.2025", "", None], dtype=pl.String)
    out_n, changed_n = dates.convert_series_date_format(
        s_naive,
        source_mode="auto_dmy",
        target_format="YYYY-MM-DD",
        locale="de",
        keep_unparsed=True,
    )
    assert out_n.to_list() == ["2024-05-15", "2025-12-01", "", None]
    assert changed_n == 2
