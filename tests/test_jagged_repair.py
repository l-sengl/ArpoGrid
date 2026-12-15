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
from PySide6.QtWidgets import QDialog, QMessageBox

from csv_editor import i18n
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.importer import import_csv_to_ipc
from csv_editor.engine.jagged_repair import (
    PREVIEW_CACHE_MAX_ROWS,
    ColumnRepairRule,
    JaggedRepairConfig,
    MergeOverwriteConflictError,
    compile_anchor_rule,
    date_pattern_to_regex,
    load_raw_csv_preview_cache,
    preview_jagged_repair,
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
        assert diag == ImportDiagnostics(
            header_col_count=4,
            max_col_count=7,
            too_long_row_count=2,
            too_short_row_count=1,
        )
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
        assert diags[0] == ImportDiagnostics(
            header_col_count=2, max_col_count=4, too_long_row_count=2, too_short_row_count=0
        )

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
        assert engine.last_import_diagnostics == ImportDiagnostics(
            header_col_count=6, max_col_count=9, too_long_row_count=5, too_short_row_count=0
        )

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
        assert engine.last_import_diagnostics == ImportDiagnostics(
            header_col_count=6, max_col_count=6, too_long_row_count=0, too_short_row_count=7
        )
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
