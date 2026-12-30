"""Phase 34 tests: Batch-1+ jagged import protection, Weg 1 grid repair, Weg 2 solver & UI.

Covers:
1. Batch-1+ lossless dynamic overhang sidecars (> 70,000 rows, multi-batch widening, Eco & Auto).
2. Weg 1A grid actions (collapse selected cells & trim overlong rows to header width + Undo/Redo).
3. Weg 1B grid action (merge next *unfiltered* base row under active filter + overwrite protection).
4. Weg 2 streaming solver against all 4 `tests/fixtures/jagged_*.csv` fixtures AND a deterministic
   > 70,000-row synthetic generator with ground-truth verification, two-stage Date/Time regex
   presets, genuine empty cells `;;` vs short rows, 2 free-text columns + anchors, and Yellow/Red
   conflict honesty.
5. Warning popup (DE + EN), persistent "Don't show again" (`UserConfig` + `SettingsDialog`),
   `ImportWizardDialog` jump, `JaggedRepairDialog` live validation & preview, and cell context menu.
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from PySide6.QtCore import QItemSelection, QItemSelectionModel
from PySide6.QtWidgets import QAbstractItemView, QDialog, QHeaderView, QMessageBox

from csv_editor import i18n
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.importer import import_csv_to_ipc
from csv_editor.engine.jagged_repair import (
    CLEAN_SAMPLE_MAX_ROWS,
    PREVIEW_CACHE_MAX_ROWS,
    ColumnRepairRule,
    JaggedRepairConfig,
    MergeOverwriteConflictError,
    compile_anchor_rule,
    date_pattern_to_regex,
    load_raw_csv_preview_cache,
    preview_jagged_repair,
    summarize_clean_sample_columns,
)
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    CancelToken,
    CsvExportConfig,
    CsvImportConfig,
    FilterCondition,
    ImportDiagnostics,
    MemoryMode,
    OperationCancelledError,
    SortSpec,
)
from csv_editor.engine.user_config import UserConfig, load_user_config
from csv_editor.ui.dialogs.import_wizard import ImportWizardDialog
from csv_editor.ui.dialogs.jagged_repair_dialog import (
    CollapseOverlongDialog,
    JaggedRepairDialog,
)
from csv_editor.ui.dialogs.settings_dialog import SettingsDialog
from csv_editor.ui.main_window import MainWindow

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
FIX_DELIMITERS = FIXTURES_DIR / "jagged_unquoted_delimiters.csv"
FIX_NEWLINES = FIXTURES_DIR / "jagged_unquoted_newlines.csv"
FIX_MIXED = FIXTURES_DIR / "jagged_mixed_freitext_regex.csv"
FIX_AMBIGUOUS = FIXTURES_DIR / "jagged_ambiguous_conflict.csv"


def _fetch_all_rows(engine: CsvEngine) -> list[list[Any]]:
    snap = engine.current_snapshot
    page = engine.fetch_page(0, snap.visible_rows)
    col_ids = [c.col_id for c in snap.columns]
    return [[page[cid][r] for cid in col_ids] for r in range(snap.visible_rows)]


def _generate_synthetic_jagged_csv(
    path: Path,
    total_logical_rows: int = 70_200,
    seed: int = 34_001,
) -> tuple[list[list[str]], set[int]]:
    """Deterministic generator producing a >70k-row CSV with injected jagged defects + truth.

    Schema: `ID;Name;Beschreibung;Datum;Notiz;Kategorie` (6 cols; col 2 & col 4 are free-text).
    Injects:
    - Unquoted `;` in Beschreibung, Notiz, and BOTH simultaneously
    - Unquoted `\\n` (1-line and 2-line splits) in Beschreibung and Notiz
    - Combined `;` + `\\n` + `;` in the same record
    - Intact rows with genuinely empty trailing cells `;;`
    - Unsolvable rows past Batch 1 (row >= 68,000) with invalid date & extra overhang fields
    """
    rng = random.Random(seed)
    truth: list[list[str]] = []
    unsolvable_ids: set[int] = set()

    chunks: list[str] = ["ID;Name;Beschreibung;Datum;Notiz;Kategorie\n"]
    for i in range(total_logical_rows):
        row_id = str(100_000 + i)
        name = f"Kunde_{i % 500}"
        day = (i % 28) + 1
        month = (i % 12) + 1
        datum = f"{day:02d}.{month:02d}.2026"
        kat = "P" if (i % 2 == 0) else "G"

        # Inject 4 deliberately unsolvable rows past Batch 1 (68,000+) with overhang fields
        if i in (68_000, 68_250, 69_000, 69_500):
            unsolvable_ids.add(i)
            raw_line = f"{row_id};{name};Defekt;kein_datum;Notiz;XYZ;OVERHANG_1;OVERHANG_2"
            chunks.append(raw_line + "\n")
            truth.append([row_id, name, "Defekt", "kein_datum", "Notiz", "XYZ"])
            continue

        # Pick deterministic pattern
        mod = i % 1000
        if mod == 7:
            # Unquoted delimiter in Beschreibung
            desc = f"Monitor; {24 + (i % 8)} Zoll; IPS"
            notiz = "Standard"
        elif mod == 19:
            # Unquoted delimiter in Notiz
            desc = "Laptop 14 Zoll"
            notiz = "Express; vor 10 Uhr; Hintereingang"
        elif mod == 31:
            # Unquoted delimiters in BOTH Beschreibung & Notiz
            desc = "Drucker; A4; Duplex"
            notiz = "Rechnung; per Mail"
        elif mod == 47:
            # Unquoted single newline in Beschreibung
            desc = f"Schreibtisch\nmit Kabelwanne {i % 9}"
            notiz = "2. OG"
        elif mod == 63:
            # Unquoted 2-line newline in Beschreibung
            desc = "Mehrzeilig\nZeile zwei\nZeile drei"
            notiz = "OK"
        elif mod == 79:
            # Unquoted newline in Notiz
            desc = "Buerostuhl"
            notiz = "Abstellgenehmigung\nGarage hinten"
        elif mod == 91:
            # Combo: unquoted delimiter + newline in Beschreibung + delimiter in Notiz
            desc = "Kombifehler; 27 Zoll\ninkl. Halterung"
            notiz = "Rueckruf; dringend"
        elif mod == 103:
            # Genuine empty optional fields (intact 6-column row!)
            desc = "Intakte Zeile leer"
            notiz = ""
            if rng.random() < 0.5:
                datum = ""
        else:
            desc = f"Artikel_{i % 200}"
            notiz = f"OK_{i % 20}"

        truth.append([row_id, name, desc, datum, notiz, kat])
        chunks.append(f"{row_id};{name};{desc};{datum};{notiz};{kat}\n")
        if len(chunks) >= 10_000:
            if not path.exists():
                path.write_text("".join(chunks), encoding="utf-8")
            else:
                with open(path, "a", encoding="utf-8", newline="") as fh:
                    fh.write("".join(chunks))
            chunks.clear()

    if chunks:
        mode = "a" if path.exists() else "w"
        with open(path, mode, encoding="utf-8", newline="") as fh:
            fh.write("".join(chunks))

    return truth, unsolvable_ids


# ---------------------------------------------------------------------------
# 1. Batch-1+ Lossless Overhang Import & Diagnostics (> 70,000 rows)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("memory_mode", ["eco", "auto"])
@pytest.mark.parametrize("all_as_text", [True, False])
def test_batch1_plus_overlong_rows_zero_data_loss(
    tmp_path: Path, memory_mode: MemoryMode, all_as_text: bool
) -> None:
    """Overlong rows starting at row 68,000 (> BATCH_SIZE) must never be truncated."""
    csv_path = tmp_path / f"batch1_overhang_{memory_mode}_{all_as_text}.csv"
    total_rows = 70_200
    assert total_rows > BATCH_SIZE

    with open(csv_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("ID;Name;Desc;Amount\n")
        buf: list[str] = []
        for i in range(total_rows):
            if i == 68_000:
                buf.append(f"{i};LateWide;Part1;Part2;EXTRA_A;EXTRA_B\n")
            elif i == 68_500:
                buf.append(f"{i};TooShort\n")
            elif i == 69_500:
                buf.append(f"{i};EvenWider;P1;P2;E1;E2;E3\n")
            else:
                buf.append(f"{i};User{i % 10};Item{i % 5};{i * 1.5:.2f}\n")
            if len(buf) >= 10_000:
                fh.write("".join(buf))
                buf.clear()
        if buf:
            fh.write("".join(buf))

    cfg = CsvImportConfig(
        path=csv_path,
        encoding="utf-8",
        delimiter=";",
        has_header=True,
        all_as_text=all_as_text,
    )
    with CsvEngine(temp_root=tmp_path / "temp", memory_mode=memory_mode) as engine:
        snap = engine.load_csv(cfg)
        assert snap.total_rows == total_rows
        assert len(snap.columns) == 7

        # Base columns 0..3 stay in base IPC; overhang columns 4..6 are separate dynamic sidecars
        base_ipc = snap.columns[0].ipc_path
        assert base_ipc is not None
        assert all(c.ipc_path == base_ipc for c in snap.columns[:4])
        for oh_col in snap.columns[4:]:
            assert oh_col.ipc_path is not None
            assert oh_col.ipc_path != base_ipc

        diag = engine.last_import_diagnostics
        assert (
            diag.header_col_count,
            diag.max_col_count,
            diag.too_long_row_count,
            diag.too_short_row_count,
        ) == (4, 7, 2, 1)
        assert diag.has_integrity_warnings is False
        assert diag.has_oversized_cells is False
        assert diag.has_jagged_rows
        assert diag.jagged_row_count == 3

        # Row 0 (Batch 0) has None in all dynamic overhang columns
        cids = [c.col_id for c in snap.columns]
        p0 = engine.fetch_page(0, 1, cids)
        assert [p0[c][0] for c in cids[4:]] == [None, None, None]

        # Row 68,000 retains both extra fields losslessly
        p68000 = engine.fetch_page(68_000, 1, cids)
        assert [p68000[c][0] for c in cids[2:]] == ["Part1", "Part2", "EXTRA_A", "EXTRA_B", None]

        # Row 68,500 (short) has None for missing fields
        p68500 = engine.fetch_page(68_500, 1, cids)
        assert [p68500[c][0] for c in cids[2:]] == [None, None, None, None, None]

        # Row 69,500 retains all 3 extra fields losslessly
        p69500 = engine.fetch_page(69_500, 1, cids)
        assert [p69500[c][0] for c in cids[4:]] == ["E1", "E2", "E3"]

        # Export preserves Batch 1+ overhang cells completely
        out_csv = tmp_path / "roundtrip.csv"
        engine.export_csv(
            CsvExportConfig(path=out_csv, delimiter=";", line_terminator="\n"),
        )
        lines = out_csv.read_text(encoding="utf-8").splitlines()
        assert len(lines) == total_rows + 1
        assert "EXTRA_A;EXTRA_B;" in lines[68_001]
        assert "E1;E2;E3" in lines[69_501]


def test_multibatch_overhang_growth_widening_and_cancel_cleanup(tmp_path: Path) -> None:
    """Overhang columns growing across Batches 1 -> 2 -> 3 widen cleanly & clean up on cancel."""
    csv_path = tmp_path / "multibatch_oh.csv"
    lines = ["A;B"]
    for i in range(400):
        if i == 150:
            # Batch 1 introduces col 2 as numeric int ("42")
            lines.append(f"{i};b{i};42")
        elif i == 250:
            # Batch 2 widens col 2 to string AND introduces col 3 ("extra_b2")
            lines.append(f"{i};b{i};not_an_int;extra_b2")
        else:
            lines.append(f"{i};b{i}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cfg = CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False)
    with TempStore(temp_root=tmp_path / "ts", memory_mode="eco") as store:
        diags: list[ImportDiagnostics] = []
        snap = import_csv_to_ipc(
            cfg, store, batch_size=100, memory_mode="eco", diagnostics_out=diags
        )
        assert snap.total_rows == 400
        assert len(snap.columns) == 4
        assert snap.columns[2].dtype == pl.String()
        assert (
            diags[0].header_col_count,
            diags[0].max_col_count,
            diags[0].too_long_row_count,
            diags[0].too_short_row_count,
        ) == (2, 4, 2, 0)
        assert diags[0].has_integrity_warnings is False

        # Verify cancellation cleans up every created overhang file
        tok = CancelToken()

        def _cancel_late(pct: int, _msg: str) -> None:
            if pct >= 50:
                tok.cancel()

        tracked_before = set(store._tracked_files)  # noqa: SLF001
        with pytest.raises(OperationCancelledError):
            import_csv_to_ipc(
                cfg, store, cancel=tok, progress=_cancel_late, batch_size=100, memory_mode="eco"
            )
        assert set(store._tracked_files) == tracked_before  # noqa: SLF001


# ---------------------------------------------------------------------------
# 2. Weg 1A: Collapse Selected Cells & Trim Overlong Rows to Header Width
# ---------------------------------------------------------------------------


def test_weg1a_collapse_selection_and_trim_to_header_width_with_undo(tmp_path: Path) -> None:
    """Weg 1A collapses selected cells OR trims overlong rows & drops empty overhang cols."""
    cfg = CsvImportConfig(path=FIX_DELIMITERS, delimiter=";", all_as_text=True)
    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="eco") as engine:
        snap0 = engine.load_csv(cfg)
        assert len(snap0.columns) == 9
        diag0 = engine.last_import_diagnostics
        assert (
            diag0.header_col_count,
            diag0.max_col_count,
            diag0.too_long_row_count,
            diag0.too_short_row_count,
        ) == (6, 9, 5, 0)
        assert diag0.has_integrity_warnings is False

        # Mode 1: Collapse selected cells C..D on row 1 (ID=1002: Monitor; 27 Zoll)
        snap1, mod1, dropped1 = engine.collapse_cells_and_shift_left(
            mode="selection",
            start_col_idx=2,
            end_col_idx=3,
            row_ranges=[slice(1, 2)],
            joiner=";",
            drop_empty_overhang_cols=False,
        )
        assert mod1 == 1
        assert dropped1 == 0
        row1 = _fetch_all_rows(engine)[1]
        assert row1[:6] == ["1002", "Ben Schulz", "Monitor; 27 Zoll", "13.01.2026", "G", "319.00"]
        assert row1[6:] == [None, None, None]

        # Undo restores original split
        engine.undo()
        assert _fetch_all_rows(engine)[1][:7] == [
            "1002", "Ben Schulz", "Monitor", " 27 Zoll", "13.01.2026", "G", "319.00"
        ]

        # Mode 2: Trim ALL overlong rows starting at col 2 (Beschreibung) to header width 6
        snap2, mod2, dropped2 = engine.collapse_cells_and_shift_left(
            mode="to_target_width",
            start_col_idx=2,
            target_col_count=6,
            scope="all",
            joiner=";",
            drop_empty_overhang_cols=True,
        )
        assert mod2 == 5
        assert dropped2 == 3
        assert len(snap2.columns) == 6
        rows = _fetch_all_rows(engine)
        assert rows[0] == [
            "1001", "Anna Weber", "Buerostuhl ergonomisch", "12.01.2026", "P", "249.90"
        ]
        assert rows[1] == ["1002", "Ben Schulz", "Monitor; 27 Zoll", "13.01.2026", "G", "319.00"]
        assert rows[2] == [
            "1003", "Clara Koch", "Schreibtisch; Eiche; 160x80cm; hoehenverstellbar",
            "14.01.2026", "G", "589.50",
        ]
        assert rows[3] == ["1004", "David Becker", "", "15.01.2026", "P", "45.00"]
        assert rows[5] == ["1006", "Felix Richter", "Standardmaus USB", "17.01.2026", "P", ""]
        assert rows[6] == [
            "1007", "Greta Klein", "Dockingstation; USB-C; 100W PD; HDMI",
            "18.01.2026", "G", "149.00",
        ]
        assert rows[7] == ["1008", "Hannes Wolf", "Tastatur DE", "", "P", "79.00"]
        assert rows[8] == [
            "1009", "Iris Neumann", "Headset; ANC; Bluetooth", "19.01.2026", "G", "189.00"
        ]

        # Full Undo / Redo restores 9 columns and re-applies cleanly
        engine.undo()
        assert len(engine.current_snapshot.columns) == 9
        engine.redo()
        assert len(engine.current_snapshot.columns) == 6
        assert _fetch_all_rows(engine)[2][2] == (
            "Schreibtisch; Eiche; 160x80cm; hoehenverstellbar"
        )


def test_weg1a_streaming_sidecar_path_over_20k_rows(tmp_path: Path) -> None:
    """Weg 1A >20k rows exercises single-pass 65k sidecar streaming with exact Undo/Redo."""
    csv_path = tmp_path / "over20k.csv"
    n_rows = 22_000
    with open(csv_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("ID;Desc;Price\n")
        for i in range(n_rows):
            if i % 100 == 0:
                fh.write(f"{i};PartA;PartB;{i}.00\n")
            else:
                fh.write(f"{i};Clean{i};{i}.00\n")

    cfg = CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="eco") as engine:
        snap0 = engine.load_csv(cfg)
        assert len(snap0.columns) == 4
        snap1, mod, dropped = engine.collapse_cells_and_shift_left(
            mode="to_target_width",
            start_col_idx=1,
            target_col_count=3,
            scope="all",
            joiner=";",
            drop_empty_overhang_cols=True,
        )
        assert mod == n_rows // 100
        assert dropped == 1
        assert len(snap1.columns) == 3
        cids = [c.col_id for c in snap1.columns]
        p0 = engine.fetch_page(0, 2, cids)
        assert [p0[c][0] for c in cids] == ["0", "PartA;PartB", "0.00"]
        assert [p0[c][1] for c in cids] == ["1", "Clean1", "1.00"]

        engine.undo()
        assert len(engine.current_snapshot.columns) == 4


# ---------------------------------------------------------------------------
# 3. Weg 1B: Merge Next *Unfiltered* Base Row (Under Filter + Overwrite Guard)
# ---------------------------------------------------------------------------


def test_weg1b_merge_next_unfiltered_row_while_filtered_and_overwrite_guard(
    tmp_path: Path,
) -> None:
    """Weg 1B merges physical `base_row_ids` successor even when hidden by active filter."""
    cfg = CsvImportConfig(path=FIX_NEWLINES, delimiter=";", all_as_text=True)
    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="eco") as engine:
        snap0 = engine.load_csv(cfg)
        assert snap0.total_rows == 11
        diag0 = engine.last_import_diagnostics
        assert (
            diag0.header_col_count,
            diag0.max_col_count,
            diag0.too_long_row_count,
            diag0.too_short_row_count,
        ) == (6, 6, 0, 7)
        assert diag0.has_integrity_warnings is False
        c_id = snap0.columns[0].col_id

        # Filter to rows whose ID starts with "200" -> hides all continuation rows!
        snap_filt = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_id, op="starts_with", value="200")], []
        )
        assert snap_filt.visible_rows == 7  # 2001..2007

        # Visual row 1 is ID=2002; its next *unfiltered* base row is physical row 2 (hidden!)
        preview = engine.preview_merge_next_unfiltered_row(visual_row=1, col_idx=2)
        assert preview.has_next_row is True
        assert preview.next_is_hidden_by_filter is True
        assert preview.overwrite_conflicts == ()
        assert preview.merged_cell_preview == (
            "Erste Zeile der Beschreibung\nzweite Zeile nach ungequotetem Umbruch"
        )

        # Execute merge under active filter: physical row 2 is merged & deleted, row 2003 untouched!
        snap_m1, _ = engine.merge_next_unfiltered_row(visual_row=1, col_idx=2)
        assert snap_m1.total_rows == 10
        assert snap_m1.visible_rows == 7
        vis_rows = _fetch_all_rows(engine)
        assert vis_rows[1] == [
            "2002",
            "Ben Schulz",
            "Erste Zeile der Beschreibung\nzweite Zeile nach ungequotetem Umbruch",
            "02.02.2026",
            "G",
            "250.00",
        ]
        # Visual row 2 is still intact 2003 (not swallowed!)
        assert vis_rows[2] == [
            "2003",
            "Clara Koch",
            "Leere Felder am Ende muessen intakt bleiben",
            "03.02.2026",
            "",
            "",
        ]

        # 3-line row 2004 (visual row 3): merge twice while still filtered!
        engine.merge_next_unfiltered_row(visual_row=3, col_idx=2)
        snap_m3, _ = engine.merge_next_unfiltered_row(visual_row=3, col_idx=2)
        assert snap_m3.total_rows == 8
        assert _fetch_all_rows(engine)[3] == [
            "2004",
            "David Becker",
            "Mehrzeiliger Eintrag\nTeil zwei\nTeil drei",
            "04.02.2026",
            "G",
            "410.50",
        ]

        # Overwrite protection on intact Row 2001 (visual row 0 already has Datum/Kat/Betrag!)
        prev_conflict = engine.preview_merge_next_unfiltered_row(visual_row=0, col_idx=2)
        assert prev_conflict.has_next_row is True
        assert len(prev_conflict.overwrite_conflicts) >= 1
        with pytest.raises(MergeOverwriteConflictError) as exc_info:
            engine.merge_next_unfiltered_row(visual_row=0, col_idx=2, allow_overwrite=False)
        assert len(exc_info.value.conflicts) >= 1
        assert engine.current_snapshot == snap_m3

        # Explicit allow_overwrite=True succeeds, and Undo rolls everything back cleanly!
        engine.merge_next_unfiltered_row(visual_row=0, col_idx=2, allow_overwrite=True)
        assert engine.current_snapshot.total_rows == 7
        engine.undo()
        assert engine.current_snapshot.total_rows == 8
        engine.undo()
        engine.undo()
        engine.undo()
        assert engine.current_snapshot.total_rows == 11
        assert _fetch_all_rows(engine)[1][2] == "Erste Zeile der Beschreibung"


# ---------------------------------------------------------------------------
# 4. Weg 2: Date/Time Regex Translator, All 4 Fixtures & >70k Synthetic Test
# ---------------------------------------------------------------------------


def test_date_pattern_to_regex_presets_and_validation() -> None:
    """Two-stage Date/Time Calc presets translate into exact anchored regexes."""
    cases = [
        ("TT.MM.JJJJ", ["10.03.2026", "31.12.1999"], ["32.12.2026", "10.13.2026", "kein datum"]),
        ("JJJJ-MM-TT", ["2026-03-10", "1999-12-31"], ["10.03.2026", "2026-13-01"]),
        ("MM/TT/JJJJ", ["12/31/2026", "01/05/1999"], ["31/12/2026", "abc"]),
        ("TT.MM.JJJJ HH:MM:SS", ["10.03.2026 14:30:59"], ["10.03.2026", "10.03.2026 25:00:00"]),
        ("HH:MM:SS", ["00:00:00", "23:59:59"], ["24:00:00", "12:60:00"]),
        ("ISO-8601", ["2026-03-10", "2026-03-10T14:30:00Z", "2026-03-10 08:15:30+02:00"], ["nope"]),
        ("%d.%m.%Y", ["15.01.2026"], ["2026-01-15"]),
    ]
    for pattern, good_vals, bad_vals in cases:
        rx = re.compile(date_pattern_to_regex(pattern))
        for val in good_vals:
            assert rx.match(val), f"{pattern!r} ({rx.pattern}) should match {val!r}"
        for val in bad_vals:
            assert not rx.match(val), f"{pattern!r} ({rx.pattern}) must reject {val!r}"

    # Invalid custom regex produces localized error instead of raising
    pat, err = compile_anchor_rule(
        ColumnRepairRule(col_idx=0, anchor_kind="regex", anchor_param="[unclosed")
    )
    assert pat is None
    assert err is not None


def test_weg2_fixture_unquoted_delimiters(tmp_path: Path) -> None:
    """Weg 2 repairs all unquoted delimiters in `jagged_unquoted_delimiters.csv`."""
    import_cfg = CsvImportConfig(path=FIX_DELIMITERS, delimiter=";", all_as_text=True)
    repair_cfg = JaggedRepairConfig(
        column_rules=(
            ColumnRepairRule(col_idx=0, anchor_kind="integer"),
            ColumnRepairRule(col_idx=2, is_freetext=True),
            ColumnRepairRule(col_idx=3, anchor_kind="date_time", anchor_param="TT.MM.JJJJ"),
            ColumnRepairRule(col_idx=4, anchor_kind="value_list", anchor_param="P, G"),
            ColumnRepairRule(col_idx=5, anchor_kind="decimal"),
        )
    )
    prev = preview_jagged_repair(import_cfg, repair_cfg)
    assert prev.rule_errors == {}
    assert prev.summary.repaired_count == 5
    assert prev.summary.clean_count == 5
    assert prev.summary.ambiguous_count == 0
    assert prev.summary.unresolved_count == 0

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap, summary = engine.load_csv_repaired(import_cfg, repair_cfg)
        assert snap.total_rows == 10
        assert len(snap.columns) == 6
        assert summary.repaired_count == 5
        rows = _fetch_all_rows(engine)
        assert rows[1][2] == "Monitor; 27 Zoll"
        assert rows[2][2] == "Schreibtisch; Eiche; 160x80cm; hoehenverstellbar"
        assert rows[3] == ["1004", "David Becker", "", "15.01.2026", "P", "45.00"]
        assert rows[5] == ["1006", "Felix Richter", "Standardmaus USB", "17.01.2026", "P", ""]
        assert rows[7] == ["1008", "Hannes Wolf", "Tastatur DE", "", "P", "79.00"]


def test_weg2_fixture_unquoted_newlines_preserves_empty_trailing_fields(tmp_path: Path) -> None:
    """Weg 2 joins unquoted newlines while keeping genuine empty trailing cells (`;;`) intact."""
    import_cfg = CsvImportConfig(path=FIX_NEWLINES, delimiter=";", all_as_text=True)
    repair_cfg = JaggedRepairConfig(
        column_rules=(
            ColumnRepairRule(col_idx=0, anchor_kind="integer"),
            ColumnRepairRule(col_idx=2, is_freetext=True),
            ColumnRepairRule(col_idx=3, anchor_kind="date_time", anchor_param="TT.MM.JJJJ"),
            ColumnRepairRule(col_idx=4, anchor_kind="value_list", anchor_param="P, G"),
            ColumnRepairRule(col_idx=5, anchor_kind="decimal"),
        ),
        max_lookahead=5,
    )
    prev = preview_jagged_repair(import_cfg, repair_cfg)
    assert prev.summary.repaired_count == 3
    assert prev.summary.clean_count == 4
    assert prev.summary.ambiguous_count == 0
    assert prev.summary.unresolved_count == 0

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap, _summary = engine.load_csv_repaired(import_cfg, repair_cfg)
        assert snap.total_rows == 7
        assert len(snap.columns) == 6
        rows = _fetch_all_rows(engine)
        assert rows[1] == [
            "2002", "Ben Schulz",
            "Erste Zeile der Beschreibung\nzweite Zeile nach ungequotetem Umbruch",
            "02.02.2026", "G", "250.00",
        ]
        # Genuine empty trailing cells MUST remain intact and never merge with next row!
        assert rows[2] == [
            "2003", "Clara Koch", "Leere Felder am Ende muessen intakt bleiben",
            "03.02.2026", "", "",
        ]
        assert rows[3] == [
            "2004", "David Becker", "Mehrzeiliger Eintrag\nTeil zwei\nTeil drei",
            "04.02.2026", "G", "410.50",
        ]
        assert rows[4] == [
            "2005", "Elena Hoffmann", "Echte leere Spalten am Ende", "", "", ""
        ]
        assert rows[5] == [
            "2006", "Felix Richter", "Umbruch am Anfang\nFortsetzung direkt im Text",
            "06.02.2026", "P", "89.90",
        ]


def test_weg2_fixture_mixed_two_freetext_columns_and_regex_anchors(tmp_path: Path) -> None:
    """Weg 2 solves 2 free-text cols + combo errors and marks unsolvable row 3009 Red."""
    import_cfg = CsvImportConfig(path=FIX_MIXED, delimiter=";", all_as_text=True)
    repair_cfg = JaggedRepairConfig(
        column_rules=(
            ColumnRepairRule(col_idx=0, anchor_kind="integer"),
            ColumnRepairRule(col_idx=2, is_freetext=True),
            ColumnRepairRule(col_idx=3, anchor_kind="date_time", anchor_param="TT.MM.JJJJ"),
            ColumnRepairRule(col_idx=4, is_freetext=True),
            ColumnRepairRule(col_idx=5, anchor_kind="regex", anchor_param=r"^[PG]$"),
        ),
        max_lookahead=5,
    )
    prev = preview_jagged_repair(import_cfg, repair_cfg)
    assert prev.summary.clean_count == 3
    assert prev.summary.repaired_count == 6
    assert prev.summary.ambiguous_count == 0
    assert prev.summary.unresolved_count == 1

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap, summary = engine.load_csv_repaired(import_cfg, repair_cfg)
        assert snap.total_rows == 10
        assert len(snap.columns) == 6
        assert summary.repaired_count == 6
        assert summary.unresolved_count == 1
        rows = _fetch_all_rows(engine)
        assert rows[1] == [
            "3002", "Ben Schulz", "Monitor; 27 Zoll; UHD", "11.03.2026", "Kunde ruft an", "G"
        ]
        assert rows[2] == [
            "3003", "Clara Koch", "Laptop 14 Zoll", "12.03.2026",
            "Express; bitte vor 10 Uhr; Klingel defekt", "G",
        ]
        assert rows[3] == [
            "3004", "David Becker", "Drucker; A4; Duplexdruck", "13.03.2026",
            "Rechnung getrennt; per Mail", "P",
        ]
        assert rows[4] == [
            "3005", "Elena Hoffmann", "Schreibtisch\nmit Kabelwanne",
            "14.03.2026", "2. OG links", "G",
        ]
        assert rows[5] == [
            "3006", "Felix Richter", "Buerostuhl", "15.03.2026",
            "Abstellgenehmigung\nGarage hinten", "P",
        ]
        assert rows[6] == [
            "3007", "Greta Klein", "Kombifehler; 27 Zoll\ninkl. Wandhalterung",
            "16.03.2026", "Rueckruf; dringend", "G",
        ]
        assert rows[7] == [
            "3008", "Hannes Wolf", "Intakte Zeile mit leeren Feldern", "17.03.2026", "", "P"
        ]
        # Row 3009 stays honestly unchanged (Red)
        assert rows[8] == [
            "3009", "Iris Neumann", "Unloesbare Zeile", " kein gueltiges Datum",
            " falscher Code", "XYZ",
        ]
        assert rows[9] == [
            "3010", "Jonas Schwarz", "Abschlusszeile sauber", "19.03.2026", "OK", "P"
        ]


def test_weg2_fixture_ambiguous_conflict_detection_yellow(tmp_path: Path) -> None:
    """Two adjacent free-text cols without anchor between them MUST be flagged Yellow."""
    import_cfg = CsvImportConfig(path=FIX_AMBIGUOUS, delimiter=";", all_as_text=True)
    rules = (
        ColumnRepairRule(col_idx=0, anchor_kind="integer"),
        ColumnRepairRule(col_idx=1, is_freetext=True),
        ColumnRepairRule(col_idx=2, is_freetext=True),
        ColumnRepairRule(col_idx=3, anchor_kind="value_list", anchor_param="DE, AT, CH"),
    )

    # Safe default: leave_unchanged -> preserves raw overhang columns losslessly!
    cfg_safe = JaggedRepairConfig(column_rules=rules, ambiguity_policy="leave_unchanged")
    prev = preview_jagged_repair(import_cfg, cfg_safe)
    assert prev.summary.clean_count == 2
    assert prev.summary.repaired_count == 0
    assert prev.summary.ambiguous_count == 2
    assert prev.summary.unresolved_count == 0
    assert all(it.status == "ambiguous" and it.candidate_count == 2 for it in prev.items)
    assert len(prev.items[0].alternative_rows) == 2

    with CsvEngine(temp_root=tmp_path / "t_safe") as engine:
        snap, summary = engine.load_csv_repaired(import_cfg, cfg_safe)
        assert summary.ambiguous_count == 2
        assert len(snap.columns) == 5  # Overhang preserved losslessly
        assert _fetch_all_rows(engine)[1] == ["4002", "Alpha", " Beta AG", "Werk Sued", "DE"]

    # Explicit opt-in: first_match applies first matching candidate while still counting ambiguous
    cfg_first = JaggedRepairConfig(column_rules=rules, ambiguity_policy="first_match")
    with CsvEngine(temp_root=tmp_path / "t_first") as engine:
        snap, summary = engine.load_csv_repaired(import_cfg, cfg_first)
        assert summary.ambiguous_count == 2
        assert len(snap.columns) == 4
        assert _fetch_all_rows(engine)[1][3] == "DE"


def test_weg2_synthetic_large_70k_stream_matches_ground_truth(tmp_path: Path) -> None:
    """Weg 2 streams >70,000 rows in 65k batches with exact ground-truth parity & Batch-1+ Red."""
    csv_path = tmp_path / "synth_70k.csv"
    truth, unsolvable_ids = _generate_synthetic_jagged_csv(csv_path, total_logical_rows=70_200)

    import_cfg = CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
    repair_cfg = JaggedRepairConfig(
        column_rules=(
            ColumnRepairRule(col_idx=0, anchor_kind="integer"),
            ColumnRepairRule(col_idx=2, is_freetext=True),
            ColumnRepairRule(col_idx=3, anchor_kind="date_time", anchor_param="TT.MM.JJJJ"),
            ColumnRepairRule(col_idx=4, is_freetext=True),
            ColumnRepairRule(col_idx=5, anchor_kind="value_list", anchor_param="P, G"),
        ),
        max_lookahead=5,
    )

    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="eco") as engine:
        snap, summary = engine.load_csv_repaired(import_cfg, repair_cfg)
        assert snap.total_rows == len(truth)
        assert summary.unresolved_count == len(unsolvable_ids)
        assert summary.ambiguous_count == 0
        assert summary.repaired_count > 400
        # Unsolvable rows at 68,000+ created dynamic Batch-1+ overhang sidecar columns (8 cols)
        assert len(snap.columns) == 8

        cids = [c.col_id for c in snap.columns]
        # Spot-check every defect category + Batch 1+ unsolvable overhang retention
        for check_idx in (0, 7, 19, 31, 47, 63, 79, 91, 103, 66_091, 68_000, 70_199):
            page = engine.fetch_page(check_idx, 1, cids)
            got6 = [page[c][0] for c in cids[:6]]
            assert got6 == truth[check_idx], f"Mismatch at row {check_idx}"
            if check_idx in unsolvable_ids:
                assert [page[c][0] for c in cids[6:]] == ["OVERHANG_1", "OVERHANG_2"]
            else:
                assert [page[c][0] for c in cids[6:]] == [None, None]


# ---------------------------------------------------------------------------
# 5. UI Tests: Warning Popup, Settings, ImportWizard, JaggedRepairDialog & Menu
# ---------------------------------------------------------------------------


def test_user_config_and_settings_dialog_warn_jagged_rows(qtbot, tmp_path: Path) -> None:
    """`UserConfig.warn_jagged_rows_on_import` persists cleanly and syncs with `SettingsDialog`."""
    cfg_path = tmp_path / "config.json"
    cfg = UserConfig()
    assert cfg.warn_jagged_rows_on_import is True

    dlg = SettingsDialog(current_config=cfg, config_path=cfg_path)
    qtbot.addWidget(dlg)
    assert dlg.warn_jagged_rows_check.isChecked() is True
    dlg.warn_jagged_rows_check.setChecked(False)
    updated = dlg.get_config()
    assert updated.warn_jagged_rows_on_import is False

    # Roundtrip JSON serialization
    restored = UserConfig.from_dict(updated.to_dict())
    assert restored.warn_jagged_rows_on_import is False


@pytest.mark.parametrize("lang", ["de", "en"])
def test_jagged_warning_popup_dont_show_again_and_repair_jump(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lang: str
) -> None:
    """Opening a jagged CSV shows localized popup; 'Don't show again' persists in UserConfig."""
    prev_lang = i18n.get_language()
    i18n.set_language(lang)
    try:
        cfg_path = tmp_path / f"cfg_{lang}.json"
        seen_popups: list[str] = []
        repair_jumps: list[Path] = []
        mode_flag = {"action": "dont_show"}

        def _fake_msgbox_exec(box: QMessageBox) -> int:
            seen_popups.append(box.text())
            cb = box.checkBox()
            assert cb is not None
            if mode_flag["action"] == "dont_show":
                cb.setChecked(True)
                ok_btn = box.defaultButton()
                if ok_btn is not None:
                    box.setClickedButton(ok_btn) if hasattr(box, "setClickedButton") else None
                    ok_btn.click()
            elif mode_flag["action"] == "repair":
                cb.setChecked(False)
                repair_lbl = i18n.t("dialogs.jagged_warning.repair_btn")
                for btn in box.buttons():
                    if btn.text() == repair_lbl:
                        btn.click()
                        break
            return 0

        monkeypatch.setattr(QMessageBox, "exec", _fake_msgbox_exec)

        with CsvEngine(temp_root=tmp_path / f"t_{lang}") as engine:
            win = MainWindow(
                engine=engine,
                confirm_unsaved_on_close=False,
                config_path=cfg_path,
            )
            qtbot.addWidget(win)
            monkeypatch.setattr(
                win,
                "open_jagged_repair_dialog",
                lambda cfg, **_kw: repair_jumps.append(Path(cfg.path)) or True,
            )

            # 1. Click "Repair with Advanced Import..." -> triggers repair jump, keeps warning on
            mode_flag["action"] = "repair"
            win.load_csv_config(
                CsvImportConfig(path=FIX_DELIMITERS, delimiter=";", all_as_text=True),
                open_mode="normal",
            )
            qtbot.waitUntil(lambda: len(seen_popups) == 1, timeout=5000)
            assert "5" in seen_popups[0]
            assert "6" in seen_popups[0]
            assert repair_jumps == [FIX_DELIMITERS]
            assert win.user_config.warn_jagged_rows_on_import is True

            # 2. Check "Don't show again" + OK -> persists False in UserConfig JSON
            mode_flag["action"] = "dont_show"
            win.load_csv_config(
                CsvImportConfig(path=FIX_NEWLINES, delimiter=";", all_as_text=True),
                open_mode="normal",
            )
            qtbot.waitUntil(lambda: len(seen_popups) == 2, timeout=5000)
            assert "7" in seen_popups[1]
            assert win.user_config.warn_jagged_rows_on_import is False
            assert load_user_config(cfg_path).warn_jagged_rows_on_import is False

            # 3. Loading another jagged CSV MUST NOT trigger the popup anymore
            win.load_csv_config(
                CsvImportConfig(path=FIX_DELIMITERS, delimiter=";", all_as_text=True),
                open_mode="normal",
            )
            qtbot.waitUntil(
                lambda: win.table_model.snapshot is not None
                and len(win.table_model.snapshot.columns) == 9,
                timeout=5000,
            )
            qtbot.wait(100)
            assert len(seen_popups) == 2
    finally:
        i18n.set_language(prev_lang)


def test_import_wizard_jagged_repair_dialog_and_context_menu_ui(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ImportWizard exposes Advanced Import button; JaggedRepairDialog validates & previews live."""
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        wiz = ImportWizardDialog(engine, FIX_MIXED, config_path=tmp_path / "cfg.json")
        qtbot.addWidget(wiz)
        assert wiz.advanced_repair_button.isVisible() or wiz.advanced_repair_button.text() != ""
        assert wiz.get_repair_config() is None

        # Open Weg 2 dialog directly & verify two-stage Date/Time, invalid regex guard & preview
        dlg = JaggedRepairDialog(wiz.get_config())
        qtbot.addWidget(dlg)

        # Invalid regex disables Import button & flags validation error
        dlg.set_column_rule(5, anchor_kind="regex", anchor_param="[broken")
        assert dlg.import_button is not None
        assert dlg.import_button.isEnabled() is False

        # Valid 2 free-text cols + Date/Time preset + value_list enables Import & shows Green/Red
        dlg.set_column_rule(0, anchor_kind="integer", refresh=False)
        dlg.set_column_rule(2, is_freetext=True, refresh=False)
        dlg.set_column_rule(3, anchor_kind="date_time", anchor_param="TT.MM.JJJJ", refresh=False)
        dlg.set_column_rule(4, is_freetext=True, refresh=False)
        dlg.set_column_rule(5, anchor_kind="value_list", anchor_param="P, G", refresh=True)
        assert dlg.import_button.isEnabled() is True
        assert dlg.last_preview is not None
        assert dlg.last_preview.summary.repaired_count == 6
        assert dlg.last_preview.summary.unresolved_count == 1
        assert dlg.preview_table.rowCount() == 7  # 6 green + 1 red problem rows

        # Verify CollapseOverlongDialog options
        col_dlg = CollapseOverlongDialog(
            start_col_idx=2,
            end_col_idx=3,
            start_col_name="Beschreibung",
            end_col_name="Datum",
            total_cols=9,
            default_target_cols=6,
            selected_row_count=1,
            visible_row_count=10,
            total_row_count=10,
            default_joiner=";",
        )
        qtbot.addWidget(col_dlg)
        assert col_dlg.radio_selection.isChecked() is True
        col_dlg.radio_target_width.setChecked(True)
        opts = col_dlg.get_options()
        assert opts.mode == "to_target_width"
        assert opts.target_col_count == 6
        assert opts.joiner == ";"
        assert opts.drop_empty_overhang_cols is True

        # Verify MainWindow cell context menu & Weg 1A action via mocked dialog accept
        win = MainWindow(
            engine=engine,
            confirm_unsaved_on_close=False,
            config_path=tmp_path / "cfg_mw.json",
        )
        qtbot.addWidget(win)
        win.user_config.warn_jagged_rows_on_import = False
        win.load_csv_config(
            CsvImportConfig(path=FIX_DELIMITERS, delimiter=";", all_as_text=True),
            open_mode="normal",
        )
        qtbot.waitUntil(
            lambda: win.table_model.snapshot is not None
            and len(win.table_model.snapshot.columns) == 9,
            timeout=5000,
        )

        # Context menu contains the 'Repair Row Structure' submenu with both Weg 1 actions
        menu, _callbacks = win.table_view._build_cell_context_menu(1, 2)  # noqa: SLF001
        menu_texts = [a.text() for a in menu.actions() if a.text()]
        assert i18n.t("table.menu_repair_structure") in menu_texts

        # Select cell (1, 2) and run CollapseOverlongDialog auto-accepted in target_width mode
        sel = win.table_view.selectionModel()
        assert sel is not None
        idx_c = win.table_model.index(1, 2)
        sel.select(QItemSelection(idx_c, idx_c), QItemSelectionModel.SelectionFlag.ClearAndSelect)
        win.table_view.setCurrentIndex(idx_c)

        def _auto_accept_collapse(self_dlg: CollapseOverlongDialog) -> int:
            self_dlg.radio_target_width.setChecked(True)
            return int(QDialog.DialogCode.Accepted)

        monkeypatch.setattr(CollapseOverlongDialog, "exec", _auto_accept_collapse)
        win.open_collapse_overlong_dialog()
        assert win.table_model.snapshot is not None
        assert len(win.table_model.snapshot.columns) == 6


# ---------------------------------------------------------------------------
# 6. Phase 34b Regression: Filter/Sort on Overhang Column -> Collapse Rows
# ---------------------------------------------------------------------------


def test_phase34b_filter_on_overhang_then_collapse_rows_and_undo_redo(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Filtering overhang col `c7` -> Collapse Rows dropping `c6..c8` -> further filter/sort."""
    cfg = CsvImportConfig(path=FIX_DELIMITERS, delimiter=";", all_as_text=True)
    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="eco") as engine:
        snap0 = engine.load_csv(cfg)
        assert len(snap0.columns) == 9
        c_id = snap0.columns[0].col_id
        c_kat = snap0.columns[4].col_id
        c_oh7 = snap0.columns[7].col_id  # overhang column `c7`

        # (c1) Filter ONLY on overhang col `c7` (not_empty -> 3 rows: 1003, 1007, 1009)
        snap_f = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_oh7, op="not_empty")],
            [SortSpec(col_id=c_oh7, descending=False)],
        )
        assert snap_f.visible_rows == 3

        # Collapse all overlong rows to header width 6 & drop empty overhang columns `c6..c8`
        snap_col, modified, dropped = engine.collapse_cells_and_shift_left(
            mode="to_target_width",
            start_col_idx=2,
            target_col_count=6,
            scope="all",
            joiner=";",
            drop_empty_overhang_cols=True,
        )
        assert modified == 5
        assert dropped == 3
        assert len(snap_col.columns) == 6
        assert snap_col.active_filters == ()
        assert snap_col.active_sorts == ()
        assert snap_col.view_row_ids_path is None
        assert snap_col.visible_rows == 10

        # Subsequent filtering & sorting on remaining columns must NOT raise KeyError
        snap_after = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_kat, op="equals", value="G")],
            [SortSpec(col_id=c_id, descending=True)],
        )
        assert snap_after.visible_rows == 4
        assert engine.fetch_page(0, 4, [c_id])[c_id] == ["1009", "1007", "1003", "1002"]

        # (d) Undo back to pre-collapse restores `c7`, its filter/sort, and 3 visible rows!
        engine.undo()  # undo snap_after
        snap_undone = engine.undo()  # undo collapse
        assert len(snap_undone.columns) == 9
        assert [f.col_id for f in snap_undone.active_filters] == [c_oh7]
        assert [s.col_id for s in snap_undone.active_sorts] == [c_oh7]
        assert snap_undone.visible_rows == 3

        # Redo re-applies collapse & pruned filters cleanly
        snap_redone = engine.redo()
        assert len(snap_redone.columns) == 6
        assert snap_redone.active_filters == ()
        assert snap_redone.visible_rows == 10

        # (c2) Combined filter on surviving col (`c_id` starts_with '100') + overhang `c7`
        engine.undo()  # back to 9 cols
        snap_combo = engine.apply_filters_and_sort(
            [
                FilterCondition(col_id=c_id, op="starts_with", value="100"),
                FilterCondition(col_id=c_oh7, op="not_empty"),
            ],
            [SortSpec(col_id=c_id, descending=True)],
        )
        assert snap_combo.visible_rows == 3
        snap_col2, _m2, dropped2 = engine.collapse_cells_and_shift_left(
            mode="to_target_width",
            start_col_idx=2,
            target_col_count=6,
            scope="all",
            joiner=";",
            drop_empty_overhang_cols=True,
        )
        assert dropped2 == 3
        assert [f.col_id for f in snap_col2.active_filters] == [c_id]
        assert [s.col_id for s in snap_col2.active_sorts] == [c_id]
        # Rows 1001..1009 match starts_with("100") (9 rows, sorted descending!)
        assert snap_col2.visible_rows == 9
        assert engine.fetch_page(0, 2, [c_id])[c_id] == ["1009", "1008"]

        # (UI) Verify MainWindow status bar & filter controls reset after Collapse Rows
        engine.undo()  # back to 9 cols with c7 filter
        win = MainWindow(
            engine=engine,
            confirm_unsaved_on_close=False,
            config_path=tmp_path / "cfg_34b.json",
        )
        qtbot.addWidget(win)
        snap_only_c7 = engine.apply_filters_and_sort(
            [FilterCondition(col_id=c_oh7, op="not_empty")], []
        )
        win.table_model.set_snapshot(snap_only_c7)
        assert win.action_reset_filters.isEnabled() is True

        sel = win.table_view.selectionModel()
        assert sel is not None
        idx_c = win.table_model.index(0, 2)
        sel.select(QItemSelection(idx_c, idx_c), QItemSelectionModel.SelectionFlag.ClearAndSelect)
        win.table_view.setCurrentIndex(idx_c)

        def _accept_width_collapse(self_dlg: CollapseOverlongDialog) -> int:
            self_dlg.radio_target_width.setChecked(True)
            return int(QDialog.DialogCode.Accepted)

        monkeypatch.setattr(CollapseOverlongDialog, "exec", _accept_width_collapse)
        win.open_collapse_overlong_dialog()

        assert win.table_model.snapshot is not None
        assert len(win.table_model.snapshot.columns) == 6
        assert win.table_model.snapshot.active_filters == ()
        assert win.table_model.snapshot.visible_rows == 10
        assert win.action_reset_filters.isEnabled() is False
        assert win.reset_filters_button.isVisible() is False

        # Triggering a subsequent sort directly via MainWindow must succeed cleanly
        win.sort_by_column(0, True)
        qtbot.waitUntil(
            lambda: win.table_model.snapshot is not None
            and len(win.table_model.snapshot.active_sorts) == 1
            and win.table_model.snapshot.active_sorts[0].col_id == c_id,
            timeout=5000,
        )


# ---------------------------------------------------------------------------
# 7. Weg 2 Combined M>=N Fallback, Stop-Guards & Newlines-First Strategy
# ---------------------------------------------------------------------------


def test_weg2_auto_combined_delimiter_and_newline_m_ge_n_and_stop_guard(
    tmp_path: Path,
) -> None:
    """Auto mode solves combined delimiter + newline splits even when M >= N, without swallowing."""
    csv_path = tmp_path / "combined_m_ge_n.csv"
    csv_path.write_text(
        "Datum,Vorname,Nachname,Adresse,PLZ,Telefon,Versicherung\n"
        # M0 = 8 > 7 (2 unquoted commas + 1 unquoted newline in Telefon)
        "06.09.2026,Hannes,Schulz,Hauptstr. 56, Gebaeude D,40213,0341 9610899, Zentrale\n"
        "mobil 0176 7796195,Gesetzlich\n"
        # M0 = 7 == 7 (1 unquoted comma + 1 unquoted newline in Telefon -> anchors fail on row0)
        "07.09.2026,Clara,Koch,Marktplatz 1, Eingang B,10115,030 5551234\n"
        "mobil 0170 111222,Privat\n"
        # Broken M0 = 8 (invalid PLZ 'ABCDE') followed by self-contained overlong Anna Becker:
        # Stop-Guard MUST prevent swallowing Anna into Max!
        "08.09.2026,Max,Muster,Weg 1, Block C,ABCDE,040 999,Gesetzlich\n"
        "09.09.2026,Anna,Becker,Ring 4, Hinterhaus,80331,089 12345,Privat\n"
        # Intact clean row followed by orphaned short fragment: auto mode stays conservative!
        "10.09.2026,Tim,Wolf,Allee 7,50667,0221 777,Gesetzlich\n"
        "verwaiste Zeile\n",
        encoding="utf-8",
    )

    import_cfg = CsvImportConfig(path=csv_path, delimiter=",", all_as_text=True)
    repair_cfg = JaggedRepairConfig(
        column_rules=(
            ColumnRepairRule(col_idx=0, anchor_kind="date_time", anchor_param="TT.MM.JJJJ"),
            ColumnRepairRule(col_idx=3, is_freetext=True),
            ColumnRepairRule(col_idx=4, anchor_kind="integer"),
            ColumnRepairRule(col_idx=5, is_freetext=True),
            ColumnRepairRule(
                col_idx=6, anchor_kind="value_list", anchor_param="Gesetzlich, Privat"
            ),
        ),
        max_lookahead=5,
        repair_strategy="auto",
    )

    prev = preview_jagged_repair(import_cfg, repair_cfg)
    assert prev.summary.clean_count == 1  # Tim Wolf
    assert prev.summary.repaired_count == 3  # Hannes, Clara, Anna
    assert prev.summary.ambiguous_count == 0
    assert prev.summary.unresolved_count == 2  # Max (bad PLZ) + orphaned fragment

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap, summary = engine.load_csv_repaired(import_cfg, repair_cfg)
        assert summary.repaired_count == 3
        assert summary.unresolved_count == 2
        assert snap.total_rows == 6
        rows = _fetch_all_rows(engine)
        assert rows[0][:7] == [
            "06.09.2026",
            "Hannes",
            "Schulz",
            "Hauptstr. 56, Gebaeude D",
            "40213",
            "0341 9610899, Zentrale\nmobil 0176 7796195",
            "Gesetzlich",
        ]
        assert rows[1][:7] == [
            "07.09.2026",
            "Clara",
            "Koch",
            "Marktplatz 1, Eingang B",
            "10115",
            "030 5551234\nmobil 0170 111222",
            "Privat",
        ]
        # Row 2 (Max) remained honestly unresolved without swallowing Anna
        assert rows[2][1] == "Max"
        assert rows[2][5] == "ABCDE"
        # Row 3 (Anna) was cleanly repaired on her own
        assert rows[3][:7] == [
            "09.09.2026",
            "Anna",
            "Becker",
            "Ring 4, Hinterhaus",
            "80331",
            "089 12345",
            "Privat",
        ]
        # Row 4 (Tim) remained clean; Row 5 remained orphaned
        assert rows[4][:7] == [
            "10.09.2026",
            "Tim",
            "Wolf",
            "Allee 7",
            "50667",
            "0221 777",
            "Gesetzlich",
        ]
        assert rows[5][0] == "verwaiste Zeile"


def test_weg2_newlines_first_trailing_freetext_and_typo_col0_protection(
    tmp_path: Path,
) -> None:
    """Newlines-first merges trailing free-text continuations while guarding bad-date full rows."""
    csv_path = tmp_path / "trailing_ft.csv"
    csv_path.write_text(
        "Datum;Vorname;PLZ;Notiz\n"
        # Intact M==4 line followed by 2 wrapped continuation lines in trailing free-text Notiz
        "06.09.2026;Hannes;40213;Zeile 1\n"
        "Zeile 2\n"
        "Zeile 3\n"
        # Clean Anna followed by full-width Max with typo in Datum (06.99.2026, valid PLZ 80331):
        # MUST NOT swallow Max into Anna's Notiz!
        "07.09.2026;Anna;10115;OK\n"
        "06.99.2026;Max;80331;Hallo\n"
        "08.09.2026;Lea;50667;Fertig\n",
        encoding="utf-8",
    )

    import_cfg = CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
    rules = (
        ColumnRepairRule(col_idx=0, anchor_kind="date_time", anchor_param="TT.MM.JJJJ"),
        ColumnRepairRule(col_idx=2, anchor_kind="integer"),
        ColumnRepairRule(col_idx=3, is_freetext=True),
    )

    # 1. Conservative auto mode leaves Hannes intact and flags wrapped lines as unresolved
    prev_auto = preview_jagged_repair(
        import_cfg, JaggedRepairConfig(column_rules=rules, repair_strategy="auto")
    )
    assert prev_auto.summary.clean_count == 3  # Hannes, Anna, Lea
    assert prev_auto.summary.repaired_count == 0
    assert prev_auto.summary.unresolved_count == 3  # Zeile 2, Zeile 3, Max

    # 2. Newlines-first mode bundles Zeile 1..3 into Hannes, while keeping Anna & Max separate!
    cfg_nf = JaggedRepairConfig(
        column_rules=rules, max_lookahead=5, repair_strategy="newlines_first"
    )
    prev_nf = preview_jagged_repair(import_cfg, cfg_nf)
    assert prev_nf.summary.repaired_count == 1  # Hannes (3 lines joined)
    assert prev_nf.summary.clean_count == 2  # Anna, Lea
    assert prev_nf.summary.unresolved_count == 1  # Max (bad Datum)

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap, summary = engine.load_csv_repaired(import_cfg, cfg_nf)
        assert summary.repaired_count == 1
        assert summary.unresolved_count == 1
        assert snap.total_rows == 4
        rows = _fetch_all_rows(engine)
        assert rows[0] == ["06.09.2026", "Hannes", "40213", "Zeile 1\nZeile 2\nZeile 3"]
        assert rows[1] == ["07.09.2026", "Anna", "10115", "OK"]
        assert rows[2] == ["06.99.2026", "Max", "80331", "Hallo"]
        assert rows[3] == ["08.09.2026", "Lea", "50667", "Fertig"]

    # 3. Prefix anchor in Column 3 (col_idx=2, strictly before first free-text col 3) also works!
    rules_prefix_col2 = (
        ColumnRepairRule(col_idx=2, anchor_kind="integer"),
        ColumnRepairRule(col_idx=3, is_freetext=True),
    )
    prev_prefix_col2 = preview_jagged_repair(
        import_cfg,
        JaggedRepairConfig(column_rules=rules_prefix_col2, repair_strategy="newlines_first"),
    )
    assert prev_prefix_col2.summary.repaired_count == 1  # Hannes (Zeile 1..3 merged via PLZ anchor)
    assert prev_prefix_col2.summary.clean_count == 3  # Anna, Max (no Datum anchor), Lea
    assert prev_prefix_col2.summary.unresolved_count == 0

    # 4. Programmatic fallback: anchor ONLY *after* first free-text col degrades safely to auto
    rules_anchor_after_ft = (
        ColumnRepairRule(col_idx=1, is_freetext=True),
        ColumnRepairRule(col_idx=2, anchor_kind="integer"),
        ColumnRepairRule(col_idx=3, is_freetext=True),
    )
    prev_fallback = preview_jagged_repair(
        import_cfg,
        JaggedRepairConfig(column_rules=rules_anchor_after_ft, repair_strategy="newlines_first"),
    )
    assert prev_fallback.summary.clean_count == 4
    assert prev_fallback.summary.repaired_count == 0
    assert prev_fallback.summary.unresolved_count == 2


def test_weg2_dialog_strategy_combo_gated_on_prefix_anchor(qtbot, tmp_path: Path) -> None:
    """'Line breaks first' is enabled iff an anchor exists strictly before the first free-text."""
    csv_path = tmp_path / "dlg_strat.csv"
    csv_path.write_text(
        "Vorname;Datum;PLZ;Notiz;Status\n"
        "Hannes;06.09.2026;40213;Erste Zeile;G\n"
        "Zweite Zeile\n"
        "Anna;07.09.2026;10115;OK;P\n",
        encoding="utf-8",
    )
    import_cfg = CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)

    dlg = JaggedRepairDialog(import_cfg)
    qtbot.addWidget(dlg)

    # Initially no anchors -> strategy selector is disabled and fixed to 'auto'
    assert dlg.strategy_combo.isEnabled() is False
    assert dlg.strategy_combo.currentData() == "auto"
    assert dlg.get_repair_config().repair_strategy == "auto"

    # Anchor ONLY *after* first free-text col (col 3 = free-text, col 4 = value_list) -> disabled!
    dlg.set_column_rule(3, is_freetext=True, refresh=False)
    dlg.set_column_rule(4, anchor_kind="value_list", anchor_param="G, P", refresh=True)
    assert dlg.strategy_combo.isEnabled() is False
    assert dlg.get_repair_config().repair_strategy == "auto"

    # Setting an anchor in Column 2 (col_idx=1, strictly before free-text col 3) unlocks it!
    dlg.set_column_rule(1, anchor_kind="date_time", anchor_param="TT.MM.JJJJ", refresh=True)
    assert dlg.strategy_combo.isEnabled() is True

    # Switching to 'newlines_first' works with Column 2 as the prefix anchor!
    dlg.set_repair_strategy("newlines_first", refresh=True)
    assert dlg.get_repair_config().repair_strategy == "newlines_first"

    # Marking Column 1 (col_idx=0) as free-text places free-text BEFORE col 1's anchor -> disables!
    dlg.set_column_rule(0, is_freetext=True, refresh=True)
    assert dlg.strategy_combo.isEnabled() is False
    assert dlg.strategy_combo.currentData() == "auto"
    assert dlg.get_repair_config().repair_strategy == "auto"

    # Unmarking Column 1 as free-text re-enables strategy selector immediately
    dlg.set_column_rule(0, is_freetext=False, refresh=True)
    assert dlg.strategy_combo.isEnabled() is True
    dlg.close()


def test_weg2_preview_ram_cache_cap_and_disk_overflow_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preview cache caps at 25k rows (zero disk I/O inside cap) and streams cleanly beyond it."""
    csv_path = tmp_path / "cache_overflow.csv"
    total = PREVIEW_CACHE_MAX_ROWS + 1_000  # 26,000 rows
    lines = ["Datum,Name,Adresse,PLZ,Status"]
    for i in range(total):
        if i in (100, PREVIEW_CACHE_MAX_ROWS + 500):
            lines.append(f"06.09.2026,User{i},Str. {i}, Teil B,40213,G")
        else:
            lines.append(f"06.09.2026,User{i},Str. {i},40213,G")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    import_cfg = CsvImportConfig(path=csv_path, delimiter=",", all_as_text=True)
    repair_cfg = JaggedRepairConfig(
        column_rules=(
            ColumnRepairRule(col_idx=0, anchor_kind="date_time", anchor_param="TT.MM.JJJJ"),
            ColumnRepairRule(col_idx=2, is_freetext=True),
            ColumnRepairRule(col_idx=3, anchor_kind="integer"),
            ColumnRepairRule(col_idx=4, anchor_kind="value_list", anchor_param="P, G"),
        )
    )

    cache = load_raw_csv_preview_cache(import_cfg, max_cache_rows=PREVIEW_CACHE_MAX_ROWS)
    assert cache.cached_limit == PREVIEW_CACHE_MAX_ROWS
    assert cache.eof_reached is False
    assert len(cache.rows) <= PREVIEW_CACHE_MAX_ROWS + 64
    # First jagged row is data_idx=100 (line 102) -> window starts 2 rows before at data_idx=98
    assert cache.skipped_leading_rows == 98
    assert cache.window_start_line == 100

    # 1. Within cache cap (10,000 rows): MUST NOT touch disk at all
    import csv_editor.engine.jagged_repair as jr_mod

    orig_open = jr_mod.open_raw_csv_rows

    def _forbid_disk(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Preview within 25k RAM cache must not re-read from disk!")

    monkeypatch.setattr(jr_mod, "open_raw_csv_rows", _forbid_disk)
    prev_cached = preview_jagged_repair(
        import_cfg, repair_cfg, max_scan_rows=10_000, raw_cache=cache
    )
    assert prev_cached.summary.repaired_count == 1
    assert prev_cached.summary.scan_truncated is True
    assert prev_cached.summary.window_start_line == 100
    assert prev_cached.items[0].source_line == 102

    # 2. Beyond cache cap (26,000 rows): streams cleanly from disk and catches row 25,500 too
    monkeypatch.setattr(jr_mod, "open_raw_csv_rows", orig_open)
    prev_overflow = preview_jagged_repair(
        import_cfg, repair_cfg, max_scan_rows=total, raw_cache=cache
    )
    assert prev_overflow.summary.repaired_count == 2
    assert prev_overflow.summary.unresolved_count == 0


def test_weg2_dialog_async_preview_controls_and_live_toggle(qtbot, tmp_path: Path) -> None:
    """JaggedRepairDialog runs preview asynchronously with 25k cache, spinbox cap & live toggle."""
    csv_path = tmp_path / "async_dlg.csv"
    csv_path.write_text(
        "Datum,Name,Adresse,PLZ,Status\n"
        "06.09.2026,Hannes,Hauptstr. 56, Gebaeude D,40213,G\n"
        "07.09.2026,Anna,Markt 1,10115,P\n",
        encoding="utf-8",
    )
    import_cfg = CsvImportConfig(path=csv_path, delimiter=",", all_as_text=True)

    dlg = JaggedRepairDialog(import_cfg)
    qtbot.addWidget(dlg)

    assert dlg.preview_rows_spin.minimum() == 100
    assert dlg.preview_rows_spin.maximum() == 100_000
    assert dlg.preview_rows_spin.value() == 10_000
    assert dlg.preview_rows_spin.keyboardTracking() is False
    assert dlg.live_preview_check.isChecked() is True
    assert dlg._refresh_timer.interval() >= 400  # noqa: SLF001

    # Wait for initial background preview + RAM cache to complete
    qtbot.waitUntil(
        lambda: dlg.last_preview is not None and dlg.raw_cache is not None,
        timeout=5000,
    )
    assert dlg.last_preview is not None
    assert dlg.last_preview.summary.unresolved_count == 1

    # Disable Live Preview -> editing rules must NOT schedule automatic scans
    dlg.live_preview_check.setChecked(False)
    dlg._freetext_checks[2].setChecked(True)  # noqa: SLF001
    idx_int = dlg._anchor_combos[3].findData("integer")  # noqa: SLF001
    dlg._anchor_combos[3].setCurrentIndex(idx_int)  # noqa: SLF001
    assert dlg._refresh_timer.isActive() is False  # noqa: SLF001
    assert dlg.last_preview.summary.unresolved_count == 1  # unchanged until manual refresh

    # Clicking Refresh triggers async background preview and resolves the row
    dlg.refresh_button.click()
    qtbot.waitUntil(
        lambda: dlg.last_preview is not None and dlg.last_preview.summary.repaired_count == 1,
        timeout=5000,
    )
    assert dlg.last_preview.summary.unresolved_count == 0
    dlg.close()


def test_weg2_preview_starts_two_lines_before_late_jagged_and_prioritizes_structural(
    qtbot, tmp_path: Path
) -> None:
    """Late jagged rows (>10k) are found via 2-line pre-context & never crowded out by M==N."""
    csv_path = tmp_path / "late_jagged.csv"
    lines = ["Datum;Name;PLZ;Notiz"]
    # 12,000 completely clean rows before the first jagged row
    for i in range(12_000):
        lines.append(f"06.09.2026;User{i};40213;OK")
    # Row 12,000 (M==4) + Row 12,001 (M==1 continuation!) -> first M!=N is data_idx=12,001
    lines.append("06.09.2026;Hannes;40213;Erste Zeile")
    lines.append("Fortsetzung im Freitext")
    # 150 intact M==4 rows whose PLZ fails integer anchor ('BADPLZ')
    for i in range(150):
        lines.append(f"07.09.2026;Bad{i};BADPLZ;Text")
    # Followed by 3 genuine M>N overlong rows that MUST NOT be crowded out of the 100-row preview!
    for i in range(3):
        lines.append(f"08.09.2026;Over{i};10115;Teil A; Teil B")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    import_cfg = CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
    dlg = JaggedRepairDialog(import_cfg)
    qtbot.addWidget(dlg)

    qtbot.waitUntil(
        lambda: dlg.last_preview is not None and dlg.raw_cache is not None,
        timeout=5000,
    )
    assert dlg.raw_cache is not None
    # Started 2 rows before data_idx=12,001 -> skipped 11,999 leading clean rows (keeps row 12,000!)
    assert dlg.raw_cache.skipped_leading_rows == 11_999
    assert dlg.last_preview is not None
    assert dlg.last_preview.summary.skipped_leading_rows == 11_999

    # Configure rules with newlines_first: row 12,000+12,001 merges AND all 3 overlong rows show!
    dlg.set_column_rule(0, anchor_kind="date_time", anchor_param="TT.MM.JJJJ", refresh=False)
    dlg.set_column_rule(2, anchor_kind="integer", refresh=False)
    dlg.set_column_rule(3, is_freetext=True, refresh=False)
    dlg.set_repair_strategy("newlines_first", refresh=True)

    assert dlg.last_preview is not None
    assert dlg.last_preview.summary.repaired_count == 4  # 1 newline merge + 3 delimiter repairs
    assert dlg.last_preview.summary.unresolved_count == 150  # 150 M==4 BADPLZ rows
    repaired_items = [it for it in dlg.last_preview.items if it.status == "repaired"]
    assert len(repaired_items) == 4  # ALL 4 structural repairs guaranteed in 100-item preview!
    assert len(dlg.last_preview.items) == 100
    assert "12,001" in dlg.summary_label.text() or "12.001" in dlg.summary_label.text()
    dlg.close()


# ---------------------------------------------------------------------------
# 7. Phase 51d: Revamped JaggedRepairDialog (Unaffected Sample Rows Reference)
# ---------------------------------------------------------------------------


def test_phase51d_clean_sample_extraction_skips_split_heads_and_summarizes(
    tmp_path: Path,
) -> None:
    """Unaffected sample extractor caps at 50 rows, excludes newline-split heads, and summarizes."""
    csv_path = tmp_path / "clean_samples.csv"
    lines = ["Datum;Name;Notiz;Status;Leer"]
    # Line 2: broken split head (len==5) followed by Line 3 short continuation (len==1)
    lines.append("01.09.2026;BrokenHead;Start of broken;G;")
    lines.append("continuation fragment")
    # Line 4: overlong jagged row (len==6)
    lines.append("02.09.2026;Overlong;Part A; Part B;P;")
    # Lines 5..74: 70 clean unaffected rows (more than CLEAN_SAMPLE_MAX_ROWS=50)
    for idx in range(70):
        status = "G" if idx % 2 == 0 else "P"
        lines.append(f"{(idx % 28) + 1:02d}.09.2026;User{idx};Normal text {idx};{status};")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    import_cfg = CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
    cache = load_raw_csv_preview_cache(import_cfg)

    assert len(cache.clean_sample_rows) == CLEAN_SAMPLE_MAX_ROWS
    # Broken split head (line 2), continuation (line 3), overlong row (line 4), AND the row
    # immediately following the structurally broken line 4 (line 5) must NOT be in clean samples.
    sample_lines = [ln for ln, _cells in cache.clean_sample_rows]
    assert 2 not in sample_lines
    assert 3 not in sample_lines
    assert 4 not in sample_lines
    assert 5 not in sample_lines
    assert sample_lines[0] == 6
    assert cache.clean_sample_rows[0][1] == ("02.09.2026", "User1", "Normal text 1", "P", "")

    # Column summary extracts distinct non-empty examples & accurate filled counts
    summaries = summarize_clean_sample_columns(cache.headers, cache.clean_sample_rows)
    assert len(summaries) == 5
    assert summaries[0].examples[:2] == ("02.09.2026", "03.09.2026")
    assert summaries[0].non_empty_count == CLEAN_SAMPLE_MAX_ROWS
    assert set(summaries[3].examples) == {"G", "P"}
    assert summaries[4].examples == ()
    assert summaries[4].non_empty_count == 0
    assert summaries[4].total_sample_rows == CLEAN_SAMPLE_MAX_ROWS

    # preview_jagged_repair without raw_cache also populates clean_sample_rows directly
    prev = preview_jagged_repair(import_cfg, JaggedRepairConfig(), raw_cache=None)
    assert len(prev.clean_sample_rows) == CLEAN_SAMPLE_MAX_ROWS


def test_phase51d_revamped_dialog_reference_table_column_summaries_and_ux(
    qtbot, tmp_path: Path
) -> None:
    """Revamped JaggedRepairDialog shows scrollable unaffected sample rows & column summaries."""
    csv_path = tmp_path / "revamp_ui.csv"
    lines = ["Datum;Name;Notiz;Status;Leer"]
    lines.append("06.09.2026;Hannes;Teil A; Teil B;G;")  # jagged overlong (line 2)
    lines.append("06.09.2026;Nachbar;Direkt nach Fehler;G;")  # excluded neighbor (line 3)
    lines.append("07.09.2026;Anna;<b>Safe</b>;P;")  # clean (line 4)
    lines.append("08.09.2026;Max;Alles OK;G;")  # clean (line 5)
    lines.append("09.09.2026;Lisa;Hinweis;P;")  # clean (line 6)
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    import_cfg = CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
    dlg = JaggedRepairDialog(import_cfg)
    qtbot.addWidget(dlg)

    qtbot.waitUntil(
        lambda: dlg.last_preview is not None and dlg.clean_samples_table.rowCount() == 3,
        timeout=5000,
    )

    # 1. Scrollable reference preview table (3 unaffected rows, Line + 5 data columns)
    assert dlg.main_splitter.count() == 3
    assert dlg.clean_samples_table.rowCount() == 3
    assert dlg.clean_samples_table.columnCount() == 6  # Line + 5 CSV columns
    assert (
        dlg.clean_samples_table.horizontalHeader().sectionResizeMode(1)
        == QHeaderView.ResizeMode.Interactive
    )
    assert (
        dlg.clean_samples_table.verticalScrollMode()
        == QAbstractItemView.ScrollMode.ScrollPerPixel
    )
    assert dlg.clean_samples_table.item(0, 0).text() == "4"
    assert dlg.clean_samples_table.item(0, 1).text() == "07.09.2026"
    assert dlg.clean_samples_table.item(0, 2).text() == "Anna"
    assert dlg.clean_samples_table.item(0, 3).text() == "<b>Safe</b>"
    # HTML in cell tooltip must be safely escaped
    assert "&lt;b&gt;Safe&lt;/b&gt;" in dlg.clean_samples_table.item(0, 3).toolTip()
    assert not hasattr(dlg, "clean_samples_info_label")

    # 2. Rules table shows column 6 ('Typical Values') with compact examples & empty marker
    assert dlg.rules_table.columnCount() == 7
    assert "07.09.2026" in dlg.rules_table.item(0, 6).text()
    assert dlg.rules_table.item(3, 6).text() == "P, G"
    assert dlg.rules_table.item(4, 6).text() == i18n.t("dialogs.jagged_repair.examples_empty")

    # 3. Clicking a data column in clean_samples_table selects the matching rule row
    dlg._on_clean_sample_cell_clicked(0, 4)  # col 4 in samples -> col_idx 3 ('Status')
    assert dlg.rules_table.currentRow() == 3

    # 4. Advanced options panel starts collapsed and toggles cleanly
    assert dlg.advanced_options_toggle.isChecked() is False
    assert dlg.advanced_options_panel.isVisible() is False
    dlg.advanced_options_toggle.setChecked(True)
    assert dlg.advanced_options_panel.isHidden() is False

    # 5. Invalid regex disables Import & clears problem table, but KEEPS reference rows visible!
    dlg.set_column_rule(3, anchor_kind="regex", anchor_param="[broken")
    assert dlg.import_button is not None and dlg.import_button.isEnabled() is False
    assert dlg.clean_samples_table.rowCount() == 3

    # 6. Valid repair rules produce aligned-column tooltips in preview_table
    dlg.set_column_rule(2, is_freetext=True, refresh=False)
    dlg.set_column_rule(3, anchor_kind="value_list", anchor_param="P, G", refresh=True)
    assert dlg.last_preview is not None and dlg.last_preview.summary.repaired_count == 1
    after_tip = dlg.preview_table.item(0, 3).toolTip()
    assert "A (Datum): 06.09.2026" in after_tip
    assert "C (Notiz): Teil A; Teil B" in after_tip
    dlg.close()

    # 7. All-jagged file shows graceful empty reference state; custom initial cfg auto-expands
    all_jagged_csv = tmp_path / "all_jagged.csv"
    all_jagged_csv.write_text(
        "A;B;C\n1;2;3;4\n5;6\n",
        encoding="utf-8",
    )
    dlg2 = JaggedRepairDialog(
        CsvImportConfig(path=all_jagged_csv, delimiter=";", all_as_text=True),
        initial_repair_cfg=JaggedRepairConfig(ambiguity_policy="first_match"),
    )
    qtbot.addWidget(dlg2)
    qtbot.waitUntil(lambda: dlg2.last_preview is not None, timeout=5000)
    assert dlg2.clean_samples_table.rowCount() == 0
    assert dlg2.advanced_options_toggle.isChecked() is True
    dlg2.close()


# ---------------------------------------------------------------------------
# Phase 52g: Layout, ISO-Label Cleanup, Safety Guards, Anchors, Inspector & Status Cols
# ---------------------------------------------------------------------------


def test_phase52g_layout_scroll_area_and_no_iso_ui_labels(qtbot, tmp_path: Path) -> None:
    """QScrollArea wraps content with fixed bottom buttons; no ISO/ISO-8601 UI labels."""
    from PySide6.QtWidgets import QScrollArea

    from csv_editor.engine.jagged_repair import get_anchor_date_format_presets

    # 1. Verify no technical ISO/ISO-8601 labels in date presets / source modes (DE & EN)
    for lang in ("de", "en"):
        i18n.set_language(lang)
        for label, _pat in get_anchor_date_format_presets():
            assert "ISO" not in label, f"Unexpected ISO UI label in {lang}: {label!r}"
        from csv_editor.engine.dates import get_source_mode_options

        for label, _mode in get_source_mode_options():
            assert "ISO" not in label, f"Unexpected ISO source mode label in {lang}: {label!r}"
        from csv_editor.ui.dialogs._widgets import get_import_date_target_formats

        for label, _fmt in get_import_date_target_formats():
            assert "ISO" not in label, f"Unexpected ISO import format label in {lang}: {label!r}"
    i18n.set_language("de")

    # 2. Internal "ISO-8601" alias remains 100% backward-compatible; single-digit & fractional work
    iso_rx = re.compile(date_pattern_to_regex("ISO-8601"))
    assert iso_rx.match("2026-03-10T14:30:00.123Z")
    dmy_rx = re.compile(date_pattern_to_regex("TT.MM.JJJJ"))
    assert dmy_rx.match("5.1.2026")
    assert dmy_rx.match("05.01.2026")
    assert not dmy_rx.match("32.1.2026")
    hms_rx = re.compile(date_pattern_to_regex("HH:MM:SS"))
    assert hms_rx.match("14:30:59.456")

    # 3. Dialog layout uses QScrollArea, drops hint_label & clean_samples_info_label, keeps buttons
    csv_path = tmp_path / "layout.csv"
    csv_path.write_text("A;B;C\n1;2;3\n4;5;6\n7;8;9;extra\n", encoding="utf-8")
    dlg = JaggedRepairDialog(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
    qtbot.addWidget(dlg)
    assert isinstance(dlg.scroll_area, QScrollArea)
    assert dlg.scroll_area.widgetResizable() is True
    assert not hasattr(dlg, "clean_samples_info_label")
    assert dlg.import_button is not None
    # Import button lives OUTSIDE the QScrollArea (anchored at bottom)
    assert not dlg.scroll_area.isAncestorOf(dlg.import_button)
    dlg.close()


def test_phase52g_clean_samples_excludes_overlong_and_broken_neighbors_and_checks_anchors(
    tmp_path: Path,
) -> None:
    """clean_samples skips rows adjacent to overlong/short rows and filters by active anchors."""
    csv_path = tmp_path / "neighbors.csv"
    csv_path.write_text(
        "ID;Name;Note\n"
        "101;BeforeOverlong;ok\n"  # line 2 -> followed by overlong line 3 -> EXCLUDED
        "102;Overlong;a;b\n"  # line 3 -> overlong -> EXCLUDED
        "103;AfterOverlong;ok\n"  # line 4 -> follows broken line 3 -> EXCLUDED
        "104;Clean1;ok\n"  # line 5 -> clean
        "bad_id;Clean2;ok\n"  # line 6 -> structurally clean, fails integer anchor
        "106;Clean3;ok\n",  # line 7 -> clean
        encoding="utf-8",
    )
    import_cfg = CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
    cache = load_raw_csv_preview_cache(import_cfg)
    sample_lines = [ln for ln, _r in cache.clean_sample_rows]
    assert sample_lines == [5, 6, 7]

    # When integer anchor is active on col 0, line 6 ("bad_id") is filtered out of clean samples
    prev = preview_jagged_repair(
        import_cfg,
        JaggedRepairConfig(column_rules=(ColumnRepairRule(col_idx=0, anchor_kind="integer"),)),
        raw_cache=cache,
    )
    assert [ln for ln, _r in prev.clean_sample_rows] == [5, 7]


def test_phase52g_packet_a_no_anchor_and_single_anchor_newlines_first_safety(
    tmp_path: Path,
) -> None:
    """Paket A: never blindly swallow intact M==N rows without anchor or bad 1-anchor M==N row."""
    # 1. No anchors at all: short row (M < N) followed by intact M == N row must NOT turn green!
    csv_no_anchor = tmp_path / "no_anchor.csv"
    csv_no_anchor.write_text(
        "ID;Name;Notiz\n"
        "101;ZuKurz\n"
        "102;Intakt;Vollstaendig\n",
        encoding="utf-8",
    )
    prev_na = preview_jagged_repair(
        CsvImportConfig(path=csv_no_anchor, delimiter=";", all_as_text=True),
        JaggedRepairConfig(column_rules=(ColumnRepairRule(col_idx=2, is_freetext=True),)),
    )
    assert prev_na.summary.repaired_count == 0
    assert prev_na.summary.clean_count == 1  # line 3 (102;Intakt;Vollstaendig) stays intact!
    assert prev_na.summary.unresolved_count == 1
    assert prev_na.items[0].status_code == "too_short_unmatched"

    # 2. Single prefix anchor in newlines_first: bad M == N row (`102a;Müller;Neukunde`) or
    #    repeated header (`ID;Name;Notiz`) must NOT be silently swallowed into the previous row!
    csv_one_anchor = tmp_path / "one_anchor.csv"
    csv_one_anchor.write_text(
        "ID;Name;Notiz\n"
        "101;Schmidt;Erster Kunde\n"
        "102a;Müller;Neukunde\n"
        "103;Weber;Zeile eins\n"
        "Fortsetzung ohne Semikolon\n"
        "ID;Name;Notiz\n"
        "104;Klein;Fertig\n",
        encoding="utf-8",
    )
    cfg_1a = JaggedRepairConfig(
        column_rules=(
            ColumnRepairRule(col_idx=0, anchor_kind="integer"),
            ColumnRepairRule(col_idx=2, is_freetext=True),
        ),
        repair_strategy="newlines_first",
    )
    prev_1a = preview_jagged_repair(
        CsvImportConfig(path=csv_one_anchor, delimiter=";", all_as_text=True), cfg_1a
    )
    # 101 stays clean; 102a is unresolved (anchor_failed), NOT merged into 101;
    # 103 + "Fortsetzung ohne Semikolon" IS repaired; repeated header is unresolved; 104 clean.
    assert prev_1a.summary.clean_count == 2
    assert prev_1a.summary.repaired_count == 1
    assert prev_1a.summary.unresolved_count == 2
    codes_by_line = {it.source_line: it.status_code for it in prev_1a.items}
    assert codes_by_line[3] == "anchor_failed"  # 102a;Müller;Neukunde
    assert codes_by_line[4] == "repaired_newline"  # 103 + continuation
    assert codes_by_line[6] == "anchor_failed"  # repeated header


def test_phase52g_packet_b_starts_with_literal_and_date_autorecognizer(
    qtbot, tmp_path: Path
) -> None:
    """Paket B: `starts_with` is strictly literal (incl. regex metachars) & safe date detector."""
    from csv_editor.engine.jagged_repair import detect_column_date_format

    # 1. `starts_with` with multi-prefix and regex metacharacters (`\D`, `.*`, `[a-z]`, `(foo)`)
    pat_multi, err = compile_anchor_rule(
        ColumnRepairRule(col_idx=0, anchor_kind="starts_with", anchor_param="INV-, RE-")
    )
    assert err is None and pat_multi is not None
    assert pat_multi.match("INV-2026-01")
    assert pat_multi.match("RE-99")
    assert not pat_multi.match("ORDER-1")

    for meta_prefix in (r"\D", ".*", "[a-z]", "(foo)"):
        pat, merr = compile_anchor_rule(
            ColumnRepairRule(col_idx=0, anchor_kind="starts_with", anchor_param=meta_prefix)
        )
        assert merr is None and pat is not None
        assert pat.match(f"{meta_prefix}123")
        assert not pat.match("abc123")

    # End-to-end solver check using `starts_with` with regex metacharacter `[a-z]`
    csv_sw = tmp_path / "sw.csv"
    csv_sw.write_text(
        "Code;Text;Tag\n"
        "[a-z]01;Hello; world;OK\n"
        "abc02;Should fail;OK\n",
        encoding="utf-8",
    )
    prev_sw = preview_jagged_repair(
        CsvImportConfig(path=csv_sw, delimiter=";", all_as_text=True),
        JaggedRepairConfig(
            column_rules=(
                ColumnRepairRule(col_idx=0, anchor_kind="starts_with", anchor_param="[a-z]"),
                ColumnRepairRule(col_idx=1, is_freetext=True),
                ColumnRepairRule(col_idx=2, anchor_kind="value_list", anchor_param="OK"),
            )
        ),
    )
    assert prev_sw.summary.repaired_count == 1
    assert prev_sw.summary.unresolved_count == 1
    assert prev_sw.items[1].status_code == "anchor_failed"

    # 2. Safe date auto-recognizer: 100% match, excludes 20261223, flags ambiguity without guessing
    res_dmy = detect_column_date_format(["05.01.2026", "31.12.1999", "5.3.2026"])
    assert res_dmy.matched_pattern == "TT.MM.JJJJ"
    assert res_dmy.ambiguous_patterns == ()

    res_compact = detect_column_date_format(["20261223", "20260101"])
    assert res_compact.matched_pattern is None
    assert res_compact.ambiguous_patterns == ()

    res_slash_ambig = detect_column_date_format(["01/02/2026", "05/06/2026"])
    assert res_slash_ambig.matched_pattern is None
    assert set(res_slash_ambig.ambiguous_patterns) == {"TT/MM/JJJJ", "MM/TT/JJJJ"}

    res_slash_proven = detect_column_date_format(["01/02/2026", "25/06/2026"])
    assert res_slash_proven.matched_pattern == "TT/MM/JJJJ"

    res_2digit_ambig = detect_column_date_format(["05.06.26", "10.11.25"])
    assert res_2digit_ambig.matched_pattern is None
    assert res_2digit_ambig.ambiguous_patterns == ("TT.MM.JJ",)

    # 3. Dialog integration: manually selecting `date_time` triggers auto-recognize or hint
    csv_dates = tmp_path / "dates_ui.csv"
    csv_dates.write_text(
        "IsoCol;AmbigCol;Note\n"
        "2026-03-10;01/02/2026;a\n"
        "2026-03-11;03/04/2026;b\n"
        "2026-03-12;05/06/2026;c;extra\n",
        encoding="utf-8",
    )
    dlg = JaggedRepairDialog(CsvImportConfig(path=csv_dates, delimiter=";", all_as_text=True))
    qtbot.addWidget(dlg)
    qtbot.waitUntil(
        lambda: dlg.raw_cache is not None and dlg.last_preview is not None, timeout=5000
    )

    # Manually choose `date_time` on col 0 (2026-03-10 -> auto-selects JJJJ-MM-TT)
    dt_idx = dlg._anchor_combos[0].findData("date_time")
    dlg._anchor_combos[0].setCurrentIndex(dt_idx)
    assert dlg._selected_date_pattern(0) == "JJJJ-MM-TT"

    # Manually choose `date_time` on col 1 (01/02/2026 -> shows ambiguity check hint)
    dlg._anchor_combos[1].setCurrentIndex(dt_idx)
    assert dlg._row_date_hints[1] is not None
    assert dlg._validation_labels[1].text() == i18n.t("dialogs.jagged_repair.date_ambiguous_short")
    dlg.close()


def test_phase52g_packet_c_ui_hints_allow_empty_and_newlines_first_shortcut(
    qtbot, tmp_path: Path
) -> None:
    """Paket C: sample-empty notice on anchor row, no-anchor warning & newlines_first shortcut."""
    csv_path = tmp_path / "hints.csv"
    csv_path.write_text(
        "ID;Opt;Notiz\n"
        "101;A;Erste Zeile\n"
        "102;;Zweite Zeile\n"
        "103;B;Dritte Zeile\n"
        "104;C;Zeile mit Umbruch\n"
        "Fortsetzung ohne ID\n"
        "105;D;Fertig\n",
        encoding="utf-8",
    )
    dlg = JaggedRepairDialog(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
    qtbot.addWidget(dlg)
    qtbot.waitUntil(lambda: dlg.last_preview is not None, timeout=5000)

    # Marking only free-text without any anchor displays the no-anchor warning
    dlg.set_column_rule(2, is_freetext=True, refresh=True)
    assert dlg.no_anchor_warning_label.isHidden() is False

    # Setting anchor on col 1 (which has an empty cell in sample line 3) shows empty-in-sample hint
    dlg.set_column_rule(1, anchor_kind="value_list", anchor_param="A, B, C, D", refresh=True)
    assert dlg._validation_labels[1].text() == i18n.t("dialogs.jagged_repair.valid_ok_has_empty")

    # Setting prefix anchor on col 0 with auto strategy & unresolved continuation shows nf hint
    dlg.set_column_rule(1, anchor_kind="none", refresh=False)
    dlg.set_column_rule(0, anchor_kind="integer", refresh=True)
    assert dlg.no_anchor_warning_label.isHidden() is True
    assert dlg.newlines_first_hint_widget.isHidden() is False

    # Clicking the hint button expands advanced options & switches to newlines_first asynchronously
    dlg.enable_newlines_first_btn.click()
    assert dlg.advanced_options_toggle.isChecked() is True
    assert dlg.get_repair_config().repair_strategy == "newlines_first"
    qtbot.waitUntil(
        lambda: dlg.last_preview is not None and dlg.last_preview.summary.repaired_count == 1,
        timeout=5000,
    )
    dlg.close()


def test_phase52g_packet_d_raw_inspector_seek_multiline_64kb_cap_and_cancel(
    tmp_path: Path,
) -> None:
    """Paket D: O(1) seek byte offsets stay exact across multiline quoted cells with 64 KB cap."""
    from csv_editor.engine.jagged_repair import RAW_SNIPPET_MAX_BYTES, read_raw_csv_snippet
    from csv_editor.engine.types import CancelToken, OperationCancelledError

    # 1. File with multiline quoted cell BEFORE a problem row + CRLF, TAB, NUL & invalid UTF-8
    csv_path = tmp_path / "raw_inspect.csv"
    raw_bytes = (
        b"ID;Name;Note\r\n"
        b'1;"Multi\r\nLine\r\nCell";ok\r\n'
        b"2;Tab\tVal;broken;overhang;\xff\xfe\x00end\r\n"
        b"3;After;ok\r\n"
    )
    csv_path.write_bytes(raw_bytes)
    import_cfg = CsvImportConfig(path=csv_path, delimiter=";", encoding="utf-8", all_as_text=True)

    cache = load_raw_csv_preview_cache(import_cfg)
    # Problem row is logical CSV line 3 (after header line 1 and multiline record line 2)
    off_line3 = cache.byte_offset_for_line(3)
    assert off_line3 is not None
    assert raw_bytes[off_line3:].startswith(b"2;Tab\tVal;")

    snippet = read_raw_csv_snippet(
        import_cfg, source_line=3, start_byte_offset=off_line3, context_lines_before=1
    )
    assert snippet.bytes_read <= RAW_SNIPPET_MAX_BYTES
    assert "↵[CRLF]" in snippet.visible_text
    assert "→[TAB]" in snippet.visible_text
    assert "␀[NUL]" in snippet.visible_text
    assert "\ufffd" in snippet.visible_text  # errors="replace" on 0xff 0xfe

    # 2. Hard 64 KB cap even inside a single 200 KB overlong line (never unbounded readline)
    huge_line_csv = tmp_path / "huge_line.csv"
    huge_line_csv.write_bytes(b"A;B\n" + (b"X" * 200_000) + b";tail\n")
    huge_cfg = CsvImportConfig(path=huge_line_csv, delimiter=";", all_as_text=True)
    huge_snip = read_raw_csv_snippet(huge_cfg, source_line=2, start_byte_offset=4)
    assert huge_snip.bytes_read == RAW_SNIPPET_MAX_BYTES
    assert huge_snip.truncated is True

    # 3. Cooperative cancellation works immediately
    tok = CancelToken()
    tok.cancel()
    with pytest.raises(OperationCancelledError):
        read_raw_csv_snippet(import_cfg, source_line=3, start_byte_offset=off_line3, cancel=tok)


def test_phase52g_packet_e_status_codes_and_front_helper_columns_with_collision_protection(
    tmp_path: Path,
) -> None:
    """Paket E: status codes & `_source_line`/`_repair_status` prepended at col 0 & 1."""
    # Include existing `_source_line` and `_repair_status` headers to test collision protection,
    # plus an unresolved M > N overhang row and an unresolved M < N short row!
    csv_path = tmp_path / "status_cols.csv"
    csv_path.write_text(
        "_source_line;_repair_status;Notiz;Status\n"
        "101;OK;Sauber;G\n"  # line 2 -> clean
        "102;OK;Teil A; Teil B;P\n"  # line 3 -> repaired_delimiter
        "bad;OK;A;B;C\n"  # line 4 -> unresolved M > N overhang (5 fields instead of 4)
        "104;Kurz\n",  # line 5 -> unresolved M < N short (2 fields instead of 4)
        encoding="utf-8",
    )
    import_cfg = CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
    repair_cfg = JaggedRepairConfig(
        column_rules=(
            ColumnRepairRule(col_idx=0, anchor_kind="integer"),
            ColumnRepairRule(col_idx=2, is_freetext=True),
            ColumnRepairRule(col_idx=3, anchor_kind="value_list", anchor_param="G, P"),
        ),
        include_repair_status_cols=True,
    )

    prev = preview_jagged_repair(import_cfg, repair_cfg)
    codes = {it.source_line: it.status_code for it in prev.items}
    assert codes[3] == "repaired_delimiter"
    assert codes[4] == "no_valid_split"
    assert codes[5] == "too_short_unmatched"

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap, summary = engine.load_csv_repaired(import_cfg, repair_cfg)
        col_names = [c.name for c in snap.columns]
        # Helper columns MUST be prepended at positions 0 & 1 with collision-safe names
        assert summary.status_col_names == ("_source_line_2", "_repair_status_2")
        assert col_names[0] == "_source_line_2"
        assert col_names[1] == "_repair_status_2"
        assert col_names[2:6] == ["_source_line", "_repair_status", "Notiz", "Status"]
        # Overhang from line 4 pushed to the back (col index 6), NEVER into cols 0 & 1!
        assert len(col_names) == 7

        rows = _fetch_all_rows(engine)
        assert rows[0][:2] == ["2", "clean"]
        assert rows[1][:2] == ["3", "repaired_delimiter"]
        assert rows[1][4] == "Teil A; Teil B"
        assert rows[2][:2] == ["4", "no_valid_split"]
        assert rows[2][6] == "C"  # overhang safely at the very end
        assert rows[3][:2] == ["5", "too_short_unmatched"]
        assert rows[3][2:4] == ["104", "Kurz"]
        assert rows[3][4] in ("", None)


# ---------------------------------------------------------------------------
# Phase 54: Surgical Quote Repair in Weg 2 (`strict=True`, Span Parser, `ignore_quotes`)
# ---------------------------------------------------------------------------

_PHASE54_QUOTE_MATRIX_CSV = "\n".join(
    [
        "Erwartung,ID,Datum,Kategorie,Kommentar,Betrag,Hinweis",
        "clean,1,2026-01-01,Clean,Normaler Kommentar ohne Sonderzeichen,10.00,Ref 1",
        'clean,2,2026-01-02,Clean,"Kommentar mit Komma, aber ohne Quotes",20.00,Ref 2',
        "clean,3,2026-01-03,Clean,Noch eine normale Zeile,30.00,Ref 3",
        'clean,4,2026-01-04,Clean,"Zweiter gequoteter Text, alles sauber",40.00,Ref 4',
        "clean,5,2026-01-05,Clean,Fuenfte saubere Referenzzeile,50.00,Ref 5",
        'clean,101,2026-01-10,RFC4180_Legal,"Monitor 24"" UHD, matt",299.90,Legal 101',
        'clean,102,2026-01-11,RFC4180_Legal,"Er sagte ""Hallo"" zum 24""-Monitor",19.95,Legal 102',
        'clean,103,2026-01-12,RFC4180_Legal,"""",1.00,Legal 103',
        'clean,104,2026-01-13,RFC4180_Legal,"""Zitat am Anfang, und 19""-Rack""",45.00,Legal 104',
        'clean,105,2026-01-14,RFC4180_Legal,"24""-Geraet: ""OK""",12.50,Legal 105',
        'clean,106,2026-01-15,RFC4180_Legal,"er sagte ""Hallo"", und ging fort",15.00,Legal 106',
        'clean,107,2026-01-16,RFC4180_Legal,"er sagte""Hallo,und ging fort",16.00,Legal 107',
        (
            'clean,108,2026-01-17,RFC4180_Legal,"Zeile 1: 24"" Monitor, gut\n'
            'Zeile 2: ""OK"" - geprueft",120.00,Legal 108'
        ),
        'clean,109,2026-01-18,RFC4180_Legal,"",0.00,Legal 109',
        (
            'clean,110,2026-01-19,RFC4180_Space_Before_Quote,'
            ' "Fuehrendes Leerzeichen vor Quote",42.00,Legal 110'
        ),
        'clean,111,2026-01-20,LazyQuotes_Unquoted,Monitor 24" UHD,249.00,Lazy 111',
        'clean,112,2026-01-21,LazyQuotes_Unquoted,Artikel "Spezial" 19" Rack,89.90,Lazy 112',
        'clean,113,2026-01-22,LazyQuotes_Unquoted,Rohr 2 Zoll",14.50,Lazy 113',
        (
            'ambig,114,2026-01-23,Backslash_Dialect,'
            '"Er sagte \\"Hallo\\" zum 24\\"-Geraet",55.00,Backslash 114'
        ),
        'clean,115,2026-01-24,RFC4180_Legal,"""Alpha"" vs ""Beta""",11.00,Legal 115',
        'clean,116,2026-01-25,RFC4180_Legal,"Parameter """" bedeutet leer, ok",12.00,Legal 116',
        (
            'clean,117,2026-01-26,RFC4180_Legal,"Kommentar mit ""Zitat"", und Komma",'
            '13.00,"Hinweis mit Komma, legal gequotet"'
        ),
        'clean,118,2026-01-27,RFC4180_Legal,"Pfad C:\\Temp\\""Test""",14.00,Legal 118',
        (
            'clean,119,2026-01-28,RFC4180_Legal,"Absatz 1, ""A""\n\nAbsatz 2, ""B""",15.00,'
            '"Mehrzeiliger Hinweis,\nlegal gequotet"'
        ),
        'clean,120,2026-01-29,RFC4180_Legal,"Mueller ",16.00,Legal 120',
        'clean,121,2026-01-30,RFC4180_Legal,"""Hallo""",17.00,Legal 121',
        'rep,201,2026-02-01,Broken_Quote_Comma,"er sagte "Hallo", und ging fort",10.00,Broken 201',
        'rep,202,2026-02-02,Broken_Odd_Quote_Glued,"er sagte"Hallo,und ging fort",20.00,Broken 202',
        'rep,203,2026-02-03,Broken_Odd_1_Mid,"Monitor 24" UHD, matt",30.00,Broken 203',
        'rep,204,2026-02-04,Broken_Odd_3_Mid,"Modell "X" 24" Spezial, neu",40.00,Broken 204',
        'rep,205,2026-02-05,Broken_Cafe_Mid,"Cafe "De Tuin" Amsterdam",50.00,Broken 205',
        'rep,206,2026-02-06,Broken_Quote_At_End,"Er sagte "Hallo"",60.00,Broken 206',
        'clean,207,2026-02-07,Broken_Space_After_Close,"Mueller" ,70.00,TrailingWS 207',
        (
            'rep,208,2026-02-08,Broken_Quote_Before_NL,"Er sagte "Hallo"\n'
            'und ging fort",80.00,Broken 208'
        ),
        'rep,209,2026-02-09,Broken_Odd_1_NL,"Schraube 3"\nLaenge 50mm",90.00,Broken 209',
        'ambig,213,2026-02-13,Broken_Naive_Unquoted_Wrap,"Alpha" vs "Beta",130.00,Ambig 213',
        (
            'rep,214,2026-02-14,"Kategorie, legal","er sagte "Hallo", und ging fort",'
            '140.00,"Hinweis mit Komma, legal gequotet"'
        ),
        'rep,215,2026-02-15,Broken_Quote_Direct_Comma,"Monitor 24", matt",150.00,Broken 215',
        'ambig,216,2026-02-16,Broken_Mixed_Escaping,"24"" Monitor "spezial"",160.00,Ambig 216',
        'rep,217,2026-02-17,"Cat_Space" ,"Cafe "De Tuin" Amsterdam",170.00,Combo 217',
        'ambig,218,2026-02-18,Broken_Text_After_Close,"Mueller" GmbH,180.00,Ambig 218',
        'rep,219,2026-02-19,Jagged_Two_Quoted_Fields,"Teil A","Teil B",190.00,TwoQuoted 219',
        "clean,210,2026-02-10,Clean_Before_Unclosed,Normale Zeile vor Unclosed,100.00,Clean 210",
        (
            'ambig,211,2026-02-11,Broken_Unclosed_Leading,'
            '"Monitor 24 Zoll ohne Schlussquote,110.00,Unclosed 211'
        ),
        "ambig,212,2026-02-12,Canary_After_Unclosed,Canary nach Unclosed,120.00,Canary 212",
    ]
) + "\n"


def _phase54_matrix_repair_cfg(*, ignore_quotes: bool = False) -> JaggedRepairConfig:
    return JaggedRepairConfig(
        column_rules=(
            ColumnRepairRule(col_idx=1, anchor_kind="integer"),
            ColumnRepairRule(col_idx=2, anchor_kind="date_time", anchor_param="JJJJ-MM-TT"),
            ColumnRepairRule(col_idx=4, is_freetext=True),
            ColumnRepairRule(col_idx=5, anchor_kind="decimal"),
        ),
        include_repair_status_cols=True,
        ignore_quotes=ignore_quotes,
    )


def test_phase54_full_quote_edge_matrix_preview_and_import_parity(tmp_path: Path) -> None:
    """Phase 54: Full matrix (1-5, 101-121, 201-219), sparse cache & cache-vs-import parity."""
    csv_path = tmp_path / "quote_matrix.csv"
    csv_path.write_bytes(_PHASE54_QUOTE_MATRIX_CSV.encode("utf-8"))
    import_cfg = CsvImportConfig(
        path=csv_path,
        delimiter=",",
        quote_char='"',
        encoding="utf-8",
        has_header=True,
        all_as_text=True,
        trim_whitespace=False,
    )
    repair_cfg = _phase54_matrix_repair_cfg()

    # 1. Preview cache: sparse raw_records (0 entries for clean M == N rows!)
    cache = load_raw_csv_preview_cache(import_cfg, start_at_first_jagged=False)
    assert cache.unclosed_quote_detected is True
    # Clean rows (1-5, 101-113, 115-121, 210 = 26 rows without strict error) have NO raw_records
    assert len(cache.raw_records) == 20  # 46 raw records - 26 clean M==N records = 20

    prev_cached = preview_jagged_repair(
        import_cfg, repair_cfg, raw_cache=cache, max_preview_problems=200, max_scan_rows=200
    )
    prev_stream = preview_jagged_repair(
        import_cfg, repair_cfg, raw_cache=None, max_preview_problems=200, max_scan_rows=200
    )
    assert prev_cached.summary.clean_count == 27
    assert prev_cached.summary.repaired_count == 12
    assert prev_cached.summary.ambiguous_count == 5
    assert prev_cached.summary.unresolved_count == 0
    assert prev_cached.summary.unclosed_quote_detected is True
    assert (
        prev_cached.summary.clean_count,
        prev_cached.summary.repaired_count,
        prev_cached.summary.ambiguous_count,
        prev_cached.summary.unresolved_count,
    ) == (
        prev_stream.summary.clean_count,
        prev_stream.summary.repaired_count,
        prev_stream.summary.ambiguous_count,
        prev_stream.summary.unresolved_count,
    )

    # 2. Full streaming import via CsvEngine matches preview summary and exact cell texts
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        _snap, imp_summary = engine.load_csv_repaired(import_cfg, repair_cfg)
        assert imp_summary.clean_count == 27
        assert imp_summary.repaired_count == 12
        assert imp_summary.ambiguous_count == 5
        assert imp_summary.unresolved_count == 0
        assert imp_summary.unclosed_quote_detected is True

        rows = _fetch_all_rows(engine)
        by_id = {row[3]: row for row in rows}  # col 0=_source_line, 1=_repair_status, 2=Erw, 3=ID

        # Clean RFC-4180 & LazyQuotes invariants
        assert by_id["101"][1] == "clean" and by_id["101"][6] == 'Monitor 24" UHD, matt'
        assert by_id["103"][1] == "clean" and by_id["103"][6] == '"'
        assert by_id["108"][1] == "clean" and by_id["108"][6] == (
            'Zeile 1: 24" Monitor, gut\nZeile 2: "OK" - geprueft'
        )
        assert by_id["110"][1] == "clean"
        assert by_id["110"][6] == ' "Fuehrendes Leerzeichen vor Quote"'
        assert by_id["111"][1] == "clean" and by_id["111"][6] == 'Monitor 24" UHD'
        assert by_id["113"][1] == "clean" and by_id["113"][6] == 'Rohr 2 Zoll"'
        assert by_id["118"][1] == "clean" and by_id["118"][6] == 'Pfad C:\\Temp\\"Test"'
        assert by_id["120"][1] == "clean" and by_id["120"][6] == "Mueller "
        assert by_id["121"][1] == "clean" and by_id["121"][6] == '"Hallo"'
        assert by_id["207"][1] == "clean" and by_id["207"][6] == "Mueller "
        assert by_id["210"][1] == "clean"

        # Surgical quote repairs (201-206, 208-209, 214-215, 217)
        assert by_id["201"][1] == "repaired_unescaped_quote"
        assert by_id["201"][6] == 'er sagte "Hallo", und ging fort'
        assert by_id["202"][1] == "repaired_unescaped_quote"
        assert by_id["202"][6] == 'er sagte"Hallo,und ging fort'
        assert by_id["203"][1] == "repaired_unescaped_quote"
        assert by_id["203"][6] == 'Monitor 24" UHD, matt'
        assert by_id["204"][1] == "repaired_unescaped_quote"
        assert by_id["204"][6] == 'Modell "X" 24" Spezial, neu'
        assert by_id["205"][1] == "repaired_unescaped_quote"
        assert by_id["205"][6] == 'Cafe "De Tuin" Amsterdam'
        assert by_id["206"][1] == "repaired_unescaped_quote"
        assert by_id["206"][6] == 'Er sagte "Hallo"'
        assert by_id["208"][1] == "repaired_unescaped_quote"
        assert by_id["208"][6] == 'Er sagte "Hallo"\nund ging fort'
        assert by_id["209"][1] == "repaired_unescaped_quote"
        assert by_id["209"][6] == 'Schraube 3"\nLaenge 50mm'
        assert by_id["214"][1] == "repaired_unescaped_quote"
        assert by_id["214"][5] == "Kategorie, legal"
        assert by_id["214"][6] == 'er sagte "Hallo", und ging fort'
        assert by_id["214"][8] == "Hinweis mit Komma, legal gequotet"
        assert by_id["215"][1] == "repaired_unescaped_quote"
        assert by_id["215"][6] == 'Monitor 24", matt'
        assert by_id["217"][1] == "repaired_unescaped_quote"
        assert by_id["217"][5] == "Cat_Space "
        assert by_id["217"][6] == 'Cafe "De Tuin" Amsterdam'

        # 219 guard: two cleanly quoted fields join without retaining inner quotes
        assert by_id["219"][1] == "repaired_delimiter"
        assert by_id["219"][6] == "Teil A,Teil B"

        # Honest Yellow (ambiguous_quote) on 114, 213, 216, 218, 211..212
        for amb_id in ("114", "213", "216", "218", "211"):
            assert by_id[amb_id][1] == "ambiguous_quote", f"ID {amb_id} should be ambiguous_quote"


def test_phase54_explicit_eol_cr_parity(tmp_path: Path) -> None:
    """Phase 54: Explicit `line_terminator='\\r'` preserves full parity for preview & import."""
    cr_csv = _PHASE54_QUOTE_MATRIX_CSV.replace("\n", "\r")
    csv_path = tmp_path / "quote_matrix_cr.csv"
    csv_path.write_bytes(cr_csv.encode("utf-8"))

    import_cfg = CsvImportConfig(
        path=csv_path,
        delimiter=",",
        quote_char='"',
        encoding="utf-8",
        line_terminator="\r",
        has_header=True,
        all_as_text=True,
        trim_whitespace=False,
    )
    repair_cfg = _phase54_matrix_repair_cfg()

    cache = load_raw_csv_preview_cache(import_cfg, start_at_first_jagged=False)
    prev = preview_jagged_repair(
        import_cfg, repair_cfg, raw_cache=cache, max_preview_problems=200, max_scan_rows=200
    )
    assert prev.summary.clean_count == 27
    assert prev.summary.repaired_count == 12
    assert prev.summary.ambiguous_count == 5
    assert prev.summary.unresolved_count == 0
    assert prev.summary.unclosed_quote_detected is True

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        _snap, imp_summary = engine.load_csv_repaired(import_cfg, repair_cfg)
        assert imp_summary.clean_count == 27
        assert imp_summary.repaired_count == 12
        assert imp_summary.ambiguous_count == 5
        assert imp_summary.unresolved_count == 0
        rows = _fetch_all_rows(engine)
        by_id = {row[3]: row for row in rows}
        assert by_id["205"][6] == 'Cafe "De Tuin" Amsterdam'
        assert by_id["208"][6] == 'Er sagte "Hallo"\nund ging fort'
        assert by_id["209"][6] == 'Schraube 3"\nLaenge 50mm'
        assert by_id["215"][6] == 'Monitor 24", matt'
        assert by_id["219"][6] == "Teil A,Teil B"
        assert by_id["213"][1] == "ambiguous_quote"


def test_phase54_start_at_first_jagged_finds_same_width_quote_error_and_protects_clean_samples(
    tmp_path: Path,
) -> None:
    """Phase 54: Pure Fall-2 file (M == N with quote error) triggers cache anchor & priority."""
    lines = ["ID,Text,Betrag"]
    for i in range(1, 16):
        lines.append(f"{i},Sauber {i},{i}.00")
    # Line 17 (data_idx 15): pure Fall-2 M == N broken quote (205)
    lines.append('16,"Cafe "De Tuin" Amsterdam",16.00')
    lines.append("17,Sauber 17,17.00")
    # Line 19: anchor-only failure (non-integer ID)
    lines.append("bad_id,Sauber 18,18.00")
    csv_path = tmp_path / "pure_fall2.csv"
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    import_cfg = CsvImportConfig(path=csv_path, delimiter=",", all_as_text=True)
    cache = load_raw_csv_preview_cache(
        import_cfg, start_at_first_jagged=True, context_rows_before=2
    )
    # Skipped leading rows before the 2-row context window preceding line 17
    assert cache.skipped_leading_rows == 13
    assert cache.window_start_line == 15
    assert 17 in cache.raw_records
    # Clean rows have zero entries in raw_records
    assert 15 not in cache.raw_records
    assert 16 not in cache.raw_records
    # Broken-quote line 17 and its direct neighbors must not pollute clean_sample_rows
    sample_lines = {ln for ln, _cells in cache.clean_sample_rows}
    assert 17 not in sample_lines
    assert 16 not in sample_lines

    repair_cfg = JaggedRepairConfig(
        column_rules=(
            ColumnRepairRule(col_idx=0, anchor_kind="integer"),
            ColumnRepairRule(col_idx=1, is_freetext=True),
            ColumnRepairRule(col_idx=2, anchor_kind="decimal"),
        )
    )
    # With max_preview_problems=1, quote repair (structural) MUST beat anchor_failed!
    prev = preview_jagged_repair(
        import_cfg, repair_cfg, raw_cache=cache, max_preview_problems=1, max_scan_rows=100
    )
    assert len(prev.items) == 1
    assert prev.items[0].source_line == 17
    assert prev.items[0].status_code == "repaired_unescaped_quote"
    assert prev.items[0].repaired_row == ("16", 'Cafe "De Tuin" Amsterdam', "16.00")


def test_phase54_raw_cap_and_eco_unclosed_quote_ram_guard(tmp_path: Path) -> None:
    """Phase 54: Raw record byte cap and Eco unclosed-quote RAM guard bound memory to O(1)."""
    from csv_editor.engine._jagged_quotes import QuoteStreamStats, open_weg2_strict_csv_records

    # 1. Raw-record cap: broken-quote record larger than max_raw_record_bytes yields raw_rec=None
    big_csv = tmp_path / "big_broken.csv"
    big_text = "A" * 3000
    big_csv.write_text(f'ID,Text\n1,"{big_text} "inner" tail"\n2,ok\n', encoding="utf-8")
    big_cfg = CsvImportConfig(path=big_csv, delimiter=",", all_as_text=True)
    stats1 = QuoteStreamStats()
    with open_weg2_strict_csv_records(
        big_cfg,
        expected_col_count_ref=[2],
        quote_stats=stats1,
        max_raw_record_bytes=1024,
    ) as reader:
        recs = list(reader)
    assert len(recs) == 3
    assert recs[1][3] is True  # had_quote_error
    assert recs[1][2] is None  # capped -> None (never unbounded RAM)
    assert recs[2][0] == ["2", "ok"] and recs[2][2] is None and recs[2][3] is False

    # 2. Eco unclosed-quote RAM guard: unclosed quote followed by many lines triggers guard early
    unclosed_csv = tmp_path / "eco_unclosed.csv"
    body = ['ID,Text', '1,"never closed quote'] + [f"{i},{'X' * 200}" for i in range(2, 60)]
    unclosed_csv.write_text("\n".join(body) + "\n", encoding="utf-8")
    unclosed_cfg = CsvImportConfig(path=unclosed_csv, delimiter=",", all_as_text=True)
    stats2 = QuoteStreamStats()
    with open_weg2_strict_csv_records(
        unclosed_cfg,
        expected_col_count_ref=[2],
        quote_stats=stats2,
        max_raw_record_bytes=1024,
        max_unclosed_record_bytes=2048,
    ) as reader:
        recs2 = list(reader)
    assert stats2.unclosed_quote_detected is True
    # Guard stopped buffering well before EOF and recovered subsequent clean rows
    assert len(recs2) > 5
    assert recs2[-1][0][0] == "59"


def test_phase54_ignore_quotes_opt_in_separates_211_212_and_dialog_cache_invalidation(
    tmp_path: Path, qtbot
) -> None:
    """Phase 54: `ignore_quotes=True` separates 211/212 and dialog invalidates `_raw_cache`."""
    csv_path = tmp_path / "unclosed_211_212.csv"
    csv_path.write_text(
        "ID,Datum,Kommentar,Betrag\n"
        "210,2026-02-10,Sauber vor Unclosed,100.00\n"
        '211,2026-02-11,"Monitor 24 Zoll ohne Schlussquote,110.00\n'
        "212,2026-02-12,Canary nach Unclosed,120.00\n",
        encoding="utf-8",
    )
    import_cfg = CsvImportConfig(path=csv_path, delimiter=",", all_as_text=True)
    cfg_default = JaggedRepairConfig(
        column_rules=(
            ColumnRepairRule(col_idx=0, anchor_kind="integer"),
            ColumnRepairRule(col_idx=2, is_freetext=True),
            ColumnRepairRule(col_idx=3, anchor_kind="decimal"),
        ),
        ignore_quotes=False,
    )
    cfg_ignore = JaggedRepairConfig(
        column_rules=cfg_default.column_rules,
        ignore_quotes=True,
    )

    # Without ignore_quotes: 211 swallows 212 -> 2 output rows, unclosed_quote_detected=True
    prev_default = preview_jagged_repair(import_cfg, cfg_default)
    assert prev_default.summary.total_output_rows == 2
    assert prev_default.summary.ambiguous_count == 1
    assert prev_default.summary.unclosed_quote_detected is True

    # With ignore_quotes=True: 211 and 212 are cleanly separated into 3 distinct rows!
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        _snap, imp_summary = engine.load_csv_repaired(import_cfg, cfg_ignore)
        assert imp_summary.total_output_rows == 3
        assert imp_summary.clean_count == 3
        rows = _fetch_all_rows(engine)
        assert [r[0] for r in rows] == ["210", "211", "212"]
        assert rows[1][2] == '"Monitor 24 Zoll ohne Schlussquote'
        assert rows[2][2] == "Canary nach Unclosed"

    # Dialog integration: shows unclosed_quote_hint_widget & invalidates _raw_cache on toggle
    dlg = JaggedRepairDialog(import_cfg)
    qtbot.addWidget(dlg)
    qtbot.waitUntil(lambda: dlg.last_preview is not None, timeout=5000)
    assert dlg.unclosed_quote_hint_widget.isHidden() is False
    old_cache = dlg.raw_cache
    assert old_cache is not None and old_cache.ignore_quotes is False

    # Toggling ignore_quotes via hint button expands advanced options & rebuilds cache async
    dlg.enable_ignore_quotes_btn.click()
    assert dlg.advanced_options_toggle.isChecked() is True
    assert dlg.get_repair_config().ignore_quotes is True
    qtbot.waitUntil(
        lambda: dlg.raw_cache is not None and dlg.raw_cache is not old_cache,
        timeout=5000,
    )
    assert dlg.raw_cache.ignore_quotes is True
    assert dlg.unclosed_quote_hint_widget.isHidden() is True
    assert dlg.last_preview is not None
    assert dlg.last_preview.summary.total_output_rows == 3
    dlg.close()

