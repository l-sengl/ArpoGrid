"""Phase 8 (Add-on) tests: Anti-Mojibaker heuristics, presets, sidecar repair, Undo/Redo, and UI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from PySide6.QtCore import QThreadPool

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.mojibake import (
    CHARSET_PRESETS,
    MojibakeRepairConfig,
    detect_mojibake_candidates,
    repair_value,
)
from csv_editor.engine.types import ColumnRef, CsvImportConfig
from csv_editor.ui.dialogs.mojibake_repair import MojibakeRepairDialog


def _make_mojibake(text: str, true_enc: str, wrong_enc: str, passes: int = 1) -> str:
    cur = text
    for _ in range(passes):
        cur = cur.encode(true_enc).decode(wrong_enc)
    return cur


def test_presets_utf8_as_cp1252_de_fr_es() -> None:
    """Verify detection and repair for all 3 built-in presets (de, fr, es)."""
    # Deutsch
    de_clean = ["für", "Müller", "Straße", "100 €", "Österreich", "Übung"]
    de_broken = [_make_mojibake(s, "utf-8", "cp1252") for s in de_clean]
    de_cands = detect_mojibake_candidates(de_broken, expected_chars=CHARSET_PRESETS["de"])
    assert de_cands
    top_de = de_cands[0]
    assert top_de.encode_as == "cp1252"
    assert top_de.decode_as == "utf-8"
    assert top_de.passes == 1
    assert [
        repair_value(
            s, top_de.encode_as, top_de.decode_as, top_de.passes, True, CHARSET_PRESETS["de"]
        )
        for s in de_broken
    ] == de_clean

    # Französisch
    fr_clean = ["café", "crème brûlée", "élève", "garçon", "cœur", "50 €"]
    fr_broken = [_make_mojibake(s, "utf-8", "cp1252") for s in fr_clean]
    fr_cands = detect_mojibake_candidates(fr_broken, expected_chars=CHARSET_PRESETS["fr"])
    assert fr_cands
    top_fr = fr_cands[0]
    assert top_fr.encode_as == "cp1252"
    assert top_fr.decode_as == "utf-8"
    assert [
        repair_value(
            s, top_fr.encode_as, top_fr.decode_as, top_fr.passes, True, CHARSET_PRESETS["fr"]
        )
        for s in fr_broken
    ] == fr_clean

    # Spanisch
    es_clean = ["español", "niño", "canción", "¿Cómo estás?", "¡Hola!", "pingüino"]
    es_broken = [_make_mojibake(s, "utf-8", "cp1252") for s in es_clean]
    es_cands = detect_mojibake_candidates(es_broken, expected_chars=CHARSET_PRESETS["es"])
    assert es_cands
    top_es = es_cands[0]
    assert top_es.encode_as == "cp1252"
    assert top_es.decode_as == "utf-8"
    assert [
        repair_value(
            s, top_es.encode_as, top_es.decode_as, top_es.passes, True, CHARSET_PRESETS["es"]
        )
        for s in es_broken
    ] == es_clean


def test_double_mojibake_detection_and_repair() -> None:
    """Detect and repair 2-pass double-mojibake (e.g. fÃƒÂ¼r -> für)."""
    clean = ["für", "Müller", "Größe", "Äpfel", "Öl"]
    doubled = [_make_mojibake(s, "utf-8", "cp1252", passes=2) for s in clean]
    assert doubled[0] == "fÃƒÂ¼r"

    cands = detect_mojibake_candidates(doubled, expected_chars=CHARSET_PRESETS["de"])
    assert cands
    top = cands[0]
    assert top.passes == 2
    assert top.decode_as == "utf-8"
    repaired = [
        repair_value(s, top.encode_as, top.decode_as, top.passes, True, CHARSET_PRESETS["de"])
        for s in doubled
    ]
    assert repaired == clean


def test_legacy_codepages_cp850_and_mac_roman_as_cp1252() -> None:
    """Detect and repair legacy DOS cp850 and mac_roman misdecoded as cp1252."""
    # CP850 -> CP1252
    cp850_clean = ["März", "Größe", "Ärger", "Öffnung", "Über"]
    cp850_broken = [_make_mojibake(s, "cp850", "cp1252") for s in cp850_clean]
    cands_850 = detect_mojibake_candidates(cp850_broken, expected_chars=CHARSET_PRESETS["de"])
    assert cands_850
    top_850 = cands_850[0]
    assert top_850.encode_as == "cp1252"
    assert top_850.decode_as == "cp850"
    assert [
        repair_value(
            s, top_850.encode_as, top_850.decode_as, top_850.passes, True, CHARSET_PRESETS["de"]
        )
        for s in cp850_broken
    ] == cp850_clean

    # Mac Roman -> CP1252
    mac_clean = ["Müller", "Straße", "Bäcker", "Schön"]
    mac_broken = [_make_mojibake(s, "mac_roman", "cp1252") for s in mac_clean]
    cands_mac = detect_mojibake_candidates(mac_broken, expected_chars=CHARSET_PRESETS["de"])
    assert cands_mac
    top_mac = cands_mac[0]
    assert top_mac.encode_as == "cp1252"
    assert top_mac.decode_as == "mac_roman"
    assert [
        repair_value(
            s, top_mac.encode_as, top_mac.decode_as, top_mac.passes, True, CHARSET_PRESETS["de"]
        )
        for s in mac_broken
    ] == mac_clean


def test_mixed_data_protection_sidecar_new_column_and_undo_redo(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Verify mixed-data protection, in_place vs new column, overlay merge, and Undo/Redo."""
    csv_path = tmp_csv_dir / "mixed_mojibake.csv"
    broken_mueller = _make_mojibake("Müller", "utf-8", "cp1252")
    broken_strasse = _make_mojibake("Straße", "utf-8", "cp1252")
    broken_euro = _make_mojibake("12 €", "utf-8", "cp1252")

    # Mix already-valid German strings with mojibake in the exact same column
    csv_path.write_text(
        "\n".join(
            [
                "id;text",
                f"1;{broken_mueller}",
                "2;für",
                f"3;{broken_strasse}",
                "4;Österreich",
                f"5;{broken_euro}",
                "6;ASCII only",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        text_col_id = snap0.columns[1].col_id

        # Analyze via CsvEngine
        cands = engine.analyze_mojibake(text_col_id, expected_chars=CHARSET_PRESETS["de"])
        assert cands
        top = cands[0]
        assert top.encode_as == "cp1252"
        assert top.decode_as == "utf-8"

        # 1. Repair into a NEW column (in_place=False)
        cfg_new = MojibakeRepairConfig(
            col_ids=[text_col_id],
            encode_as=top.encode_as,
            decode_as=top.decode_as,
            passes=top.passes,
            only_suspicious=True,
            target_chars=CHARSET_PRESETS["de"],
            in_place=False,
        )
        snap1 = engine.apply_mojibake_repair(cfg_new)
        assert len(snap1.columns) == 3
        assert snap1.columns[2].name == "text_repariert"
        new_cid = snap1.columns[2].col_id

        page1 = engine.fetch_page(0, 6, [text_col_id, new_cid])
        # Original column untouched
        assert page1[text_col_id][0] == broken_mueller
        # New column repaired AND already-valid cells protected
        assert page1[new_cid] == [
            "Müller",
            "für",
            "Straße",
            "Österreich",
            "12 €",
            "ASCII only",
        ]

        # Undo restores 2 columns
        snap_undo = engine.undo()
        assert len(snap_undo.columns) == 2

        # Redo restores 3 columns
        snap_redo = engine.redo()
        assert len(snap_redo.columns) == 3

        # 2. Repair in-place on original column (with an unpromoted overlay edit too!)
        engine.undo()
        engine.set_cells([(5, text_col_id, _make_mojibake("Büro", "utf-8", "cp1252"))])
        cfg_inplace = MojibakeRepairConfig(
            col_ids=[text_col_id],
            encode_as=top.encode_as,
            decode_as=top.decode_as,
            passes=top.passes,
            only_suspicious=True,
            target_chars=CHARSET_PRESETS["de"],
            in_place=True,
        )
        progress_events: list[int] = []
        snap_in = engine.apply_mojibake_repair(
            cfg_inplace, progress_cb=lambda pct, _msg: progress_events.append(pct)
        )
        assert len(snap_in.columns) == 2
        assert progress_events[0] == 0
        assert progress_events[-1] == 100
        page_in = engine.fetch_page(0, 6, [text_col_id])
        assert page_in[text_col_id] == [
            "Müller",
            "für",
            "Straße",
            "Österreich",
            "12 €",
            "Büro",
        ]

        # Undo restores broken values
        engine.undo()
        page_back = engine.fetch_page(0, 6, [text_col_id])
        assert page_back[text_col_id][0] == broken_mueller
        assert page_back[text_col_id][5] == _make_mojibake("Büro", "utf-8", "cp1252")


def test_mojibake_module_has_no_qt_imports() -> None:
    """Verify AGENTS.md rule: engine/mojibake.py never imports PySide6."""
    code = (
        "import sys; import csv_editor.engine.mojibake; "
        "assert not any(m.startswith('PySide6') for m in sys.modules)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_mojibake_repair_dialog_ui(qtbot, tmp_csv_dir: Path, tmp_path: Path) -> None:
    """Verify MojibakeRepairDialog preset switching, candidate ranking, and preview table."""
    csv_path = tmp_csv_dir / "ui_mojibake.csv"
    broken_cafe = _make_mojibake("café", "utf-8", "cp1252")
    broken_garcon = _make_mojibake("garçon", "utf-8", "cp1252")
    csv_path.write_text(f"id;txt\n1;{broken_cafe}\n2;{broken_garcon}\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        samples = engine.sample_non_ascii_values(snap.columns[1].col_id)

        dlg = MojibakeRepairDialog(
            engine=engine,
            columns=snap.columns,
            initial_col_idx=1,
            initial_samples=samples,
        )
        qtbot.addWidget(dlg)

        # Switch preset to French ("fr")
        fr_idx = dlg.preset_combo.findData("fr")
        assert fr_idx >= 0
        dlg.preset_combo.setCurrentIndex(fr_idx)

        assert dlg.candidate_list.count() >= 1
        assert dlg.preview_table.rowCount() >= 2
        repaired_vals = {
            dlg.preview_table.item(r, 1).text() for r in range(dlg.preview_table.rowCount())
        }
        assert "café" in repaired_vals
        assert "garçon" in repaired_vals

        dlg.new_column_check.setChecked(True)
        cfg = dlg.get_config()
        assert cfg.col_ids == [c.col_id for c in snap.columns]
        assert cfg.encode_as == "cp1252"
        assert cfg.decode_as == "utf-8"
        assert cfg.in_place is False
        assert cfg.only_suspicious is True

        dlg.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_sloppy_cp1252_header_bom_and_multi_column_sample(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Verify Sloppy-CP1252 (0x81..0x9D gaps), header ï»¿ BOM cleanup, and multi-col sampling."""
    # 1. Sloppy-CP1252 handles both CP1252 Euro ('â‚¬') AND C1 gap bytes ('Ã\x81lvaro' -> 'Álvaro')
    assert (
        repair_value("Ã\x81lvaro 10 â‚¬", "cp1252", "utf-8", 1, True, CHARSET_PRESETS["es"])
        == "Álvaro 10 €"
    )
    assert (
        repair_value("Ã‡aÄŸlar Åžahin", "cp1252", "utf-8", 1, True, CHARSET_PRESETS["de"])
        == "Çağlar Şahin"
    )

    # 2. Header BOM 'ï»¿id' & multi-column sampling across columns
    csv_path = tmp_csv_dir / "bom_and_multi.csv"
    csv_path.write_text(
        "ï»¿id;name;betrag\n1;MÃ¼ller;12,50 â‚¬\n2;StraÃŸe;99,00 â‚¬\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        assert snap0.columns[0].name == "ï»¿id"

        all_cids = [c.col_id for c in snap0.columns]
        multi_samples = engine.sample_non_ascii_values_multi(all_cids)
        assert "ï»¿id" in multi_samples
        assert "MÃ¼ller" in multi_samples
        assert "12,50 â‚¬" in multi_samples

        snap1 = engine.apply_mojibake_repair(
            MojibakeRepairConfig(
                col_ids=all_cids,
                encode_as="cp1252",
                decode_as="utf-8",
                passes=1,
                only_suspicious=True,
                target_chars=CHARSET_PRESETS["de"],
                in_place=True,
            )
        )
        assert snap1.columns[0].name == "id"
        page = engine.fetch_page(0, 2, [c.col_id for c in snap1.columns])
        assert page[snap1.columns[1].col_id] == ["Müller", "Straße"]
        assert page[snap1.columns[2].col_id] == ["12,50 €", "99,00 €"]


# ---------------------------------------------------------------------------
# Phase 57a regression tests: data integrity, No-Op, headers, overlay & recipe
# ---------------------------------------------------------------------------


def test_phase57a_numeric_and_boolean_columns_untouched(tmp_path: Path) -> None:
    """Int64, Float64, and Boolean columns remain completely unchanged (never cast to String)."""
    import polars as pl

    broken = _make_mojibake("Müller", "utf-8", "cp1252")
    csv_path = tmp_path / "typed.csv"
    csv_path.write_text(
        f"id;amount;clean_txt;broken_txt\n"
        f"1;12.5;Berlin;{broken}\n"
        f"2;99.0;Hamburg;ASCII\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        engine.load_csv(
            CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False)
        )
        snap0 = engine.apply_expression_column(
            target_col_name="flag",
            overwrite_col_id=None,
            expr_text='pl.col("id") > 1',
            mode="polars",
        )
        assert snap0.columns[0].dtype == pl.Int64
        assert snap0.columns[1].dtype == pl.Float64
        assert snap0.columns[2].dtype == pl.String
        assert snap0.columns[3].dtype == pl.String
        assert snap0.columns[4].dtype == pl.Boolean

        # 1. Targeting ONLY numeric/boolean columns is a pure No-Op (0 sidecars, 0 undo steps)
        st_before = engine.get_memory_status()
        steps_before = len(engine.get_active_recipe().steps)
        snap_num_noop = engine.apply_mojibake_repair(
            MojibakeRepairConfig(
                col_ids=[
                    snap0.columns[0].col_id,
                    snap0.columns[1].col_id,
                    snap0.columns[4].col_id,
                ],
                encode_as="cp1252",
                decode_as="utf-8",
                in_place=True,
            )
        )
        assert snap_num_noop is snap0
        assert len(engine.get_active_recipe().steps) == steps_before
        st_after = engine.get_memory_status()
        assert st_after.in_memory_files == st_before.in_memory_files
        assert st_after.spilled_files == st_before.spilled_files

        # 2. in_place=False across ALL columns creates a new column ONLY for broken_txt
        snap_new = engine.apply_mojibake_repair(
            MojibakeRepairConfig(
                col_ids=[c.col_id for c in snap0.columns],
                encode_as="cp1252",
                decode_as="utf-8",
                in_place=False,
            )
        )
        assert [c.name for c in snap_new.columns] == [
            "id",
            "amount",
            "clean_txt",
            "broken_txt",
            "broken_txt_repariert",
            "flag",
        ]
        assert snap_new.columns[0] == snap0.columns[0]
        assert snap_new.columns[1] == snap0.columns[1]
        assert snap_new.columns[2] == snap0.columns[2]
        assert snap_new.columns[5] == snap0.columns[4]

        engine.undo()

        # 3. in_place=True across ALL columns leaves numeric/bool/clean_txt ipc_path & dtype intact
        snap_in = engine.apply_mojibake_repair(
            MojibakeRepairConfig(
                col_ids=[c.col_id for c in snap0.columns],
                encode_as="cp1252",
                decode_as="utf-8",
                in_place=True,
            )
        )
        assert snap_in.columns[0] == snap0.columns[0]
        assert snap_in.columns[1] == snap0.columns[1]
        assert snap_in.columns[2] == snap0.columns[2]
        assert snap_in.columns[3].dtype == pl.String
        assert snap_in.columns[4] == snap0.columns[4]
        page = engine.fetch_page(0, 2, [c.col_id for c in snap_in.columns])
        assert page[snap_in.columns[0].col_id] == [1, 2]
        assert page[snap_in.columns[1].col_id] == [12.5, 99.0]
        assert page[snap_in.columns[3].col_id] == ["Müller", "ASCII"]
        assert page[snap_in.columns[4].col_id] == [False, True]


def test_phase57a_preserves_is_date_flag(tmp_path: Path) -> None:
    """ColumnRef.is_date must be preserved when repairing a date-typed string column."""
    broken_date = _make_mojibake("01. März 2024", "utf-8", "cp1252")
    csv_path = tmp_path / "dates.csv"
    csv_path.write_text(f"dt\n{broken_date}\n02.04.2024\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(
            CsvImportConfig(
                path=csv_path,
                delimiter=";",
                all_as_text=False,
                column_types={0: "date_dmy"},
            )
        )
        assert snap0.columns[0].is_date is True
        cid = snap0.columns[0].col_id

        snap_new = engine.apply_mojibake_repair(
            MojibakeRepairConfig(
                col_ids=[cid],
                encode_as="cp1252",
                decode_as="utf-8",
                in_place=False,
            )
        )
        assert len(snap_new.columns) == 2
        assert snap_new.columns[0].is_date is True
        assert snap_new.columns[1].is_date is True
        assert engine.fetch_page(0, 1, [snap_new.columns[1].col_id])[
            snap_new.columns[1].col_id
        ] == ["01. März 2024"]

        engine.undo()
        snap_in = engine.apply_mojibake_repair(
            MojibakeRepairConfig(
                col_ids=[cid],
                encode_as="cp1252",
                decode_as="utf-8",
                in_place=True,
            )
        )
        assert snap_in.columns[0].is_date is True
        assert engine.fetch_page(0, 1, [cid])[cid] == ["01. März 2024"]


def test_phase57a_noop_and_selective_drop_formula_cols(tmp_path: Path) -> None:
    """No-Op must not commit/write sidecars/drop formulas; drop_formula_cols is selective."""
    broken = _make_mojibake("Müller", "utf-8", "cp1252")
    csv_path = tmp_path / "formulas_moji.csv"
    csv_path.write_text(
        f"c_broken;c_clean;ï»¿c_bom\n"
        f"{broken};hello;10\n"
        f"ok;world;20\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        c_broken, c_clean, c_bom = [c.col_id for c in snap0.columns]

        # Set formulas in all 3 columns
        engine.set_cells([(1, c_broken, '=UPPER("ok")')])
        engine.set_cells([(0, c_clean, "=LEN(A1)")])
        snap_pre = engine.set_cells([(1, c_bom, "=10+10")])

        # 1. Pure No-Op on c_clean (both in_place=True and in_place=False)
        steps_before = len(engine.get_active_recipe().steps)
        st_before = engine.get_memory_status()
        for in_place in (True, False):
            snap_noop = engine.apply_mojibake_repair(
                MojibakeRepairConfig(
                    col_ids=[c_clean],
                    encode_as="cp1252",
                    decode_as="utf-8",
                    in_place=in_place,
                )
            )
            assert snap_noop is snap_pre
            assert len(engine.get_active_recipe().steps) == steps_before
            assert engine.get_cell_formula(0, c_clean) == "=LEN(A1)"
            st_now = engine.get_memory_status()
            assert st_now.in_memory_files == st_before.in_memory_files
            assert st_now.spilled_files == st_before.spilled_files

        # 2. Repair all 3 columns in_place=True:
        #    - c_broken had a cell change -> formula dropped
        #    - c_clean had 0 changes -> ipc_path unchanged, formula preserved
        #    - c_bom had ONLY a header BOM strip (0 cell changes) -> ipc_path unchanged,
        #      header fixed, formula preserved!
        snap_rep = engine.apply_mojibake_repair(
            MojibakeRepairConfig(
                col_ids=[c_broken, c_clean, c_bom],
                encode_as="cp1252",
                decode_as="utf-8",
                in_place=True,
            )
        )
        assert snap_rep is not snap_pre
        assert snap_rep.columns[2].name == "c_bom"
        assert snap_rep.columns[1].ipc_path == snap_pre.columns[1].ipc_path
        assert snap_rep.columns[2].ipc_path == snap_pre.columns[2].ipc_path
        assert engine.get_cell_formula(1, c_broken) is None
        assert engine.get_cell_formula(0, c_clean) == "=LEN(A1)"
        assert engine.get_cell_formula(1, c_bom) == "=10+10"


def test_phase57a_clean_header_bom_and_in_place_dedup(tmp_path: Path) -> None:
    """clean_header_name handles combined BOM orders; in_place=True prevents duplicate headers."""
    from csv_editor.engine.mojibake import clean_header_name

    # Combined / repeated / order-independent BOM prefixes
    assert clean_header_name("ï»¿\ufeffid", "cp1252", "utf-8") == "id"
    assert clean_header_name("\ufeffï»¿id", "cp1252", "utf-8") == "id"
    assert clean_header_name("ï»¿ï»¿id", "cp1252", "utf-8") == "id"
    assert clean_header_name("Ã¯Â»Â¿ï»¿\ufeffMÃ¼ller", "cp1252", "utf-8") == "Müller"
    assert clean_header_name("ï»¿", "cp1252", "utf-8") == "ï»¿"
    double_bom = _make_mojibake("\ufeffid", "utf-8", "cp1252", passes=2)
    assert clean_header_name(double_bom, "cp1252", "utf-8", passes=2) == "id"

    # in_place=True deduplication: ["ï»¿id", "id", "Ã¯Â»Â¿id"] -> all unique
    csv_path = tmp_path / "dup_bom.csv"
    csv_path.write_text("ï»¿id;id;Ã¯Â»Â¿id\n1;2;3\n", encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        assert [c.name for c in snap0.columns] == ["ï»¿id", "id", "Ã¯Â»Â¿id"]

        snap1 = engine.apply_mojibake_repair(
            MojibakeRepairConfig(
                col_ids=[c.col_id for c in snap0.columns],
                encode_as="cp1252",
                decode_as="utf-8",
                in_place=True,
            )
        )
        names = [c.name for c in snap1.columns]
        assert len(set(names)) == 3
        assert names == ["id_2", "id", "id_3"]


def test_phase57a_inserted_row_overlay_mixed_types(tmp_path: Path) -> None:
    """INSERTED_ROW_BIT overlay rows with mixed types (int/float/NaN/bool/None/str) stay safe."""
    import math

    from csv_editor.engine.mojibake import repair_column_mojibake_op
    from csv_editor.engine.overlay import EditOverlay
    from csv_editor.engine.types import INSERTED_ROW_BIT

    broken = _make_mojibake("Müller", "utf-8", "cp1252")
    csv_path = tmp_path / "ins_mixed.csv"
    csv_path.write_text("txt\nBerlin\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        cid = snap0.columns[0].col_id

        # 1. Mixed non-string values including NaN in INSERTED_ROW_BIT must be a pure No-Op
        ov_nan = EditOverlay().with_edits(
            {
                cid: {
                    INSERTED_ROW_BIT: float("nan"),
                    INSERTED_ROW_BIT + 1: 42,
                    INSERTED_ROW_BIT + 2: True,
                    INSERTED_ROW_BIT + 3: None,
                }
            }
        )
        changed_cids: set[str] = set()
        cols_out, ov_out, changed = repair_column_mojibake_op(
            snap0,
            MojibakeRepairConfig(col_ids=[cid], encode_as="cp1252", decode_as="utf-8"),
            ov_nan,
            engine._temp_store,
            changed_cell_col_ids_out=changed_cids,
        )
        assert cols_out == snap0.columns
        assert ov_out is ov_nan
        assert changed == 0
        assert changed_cids == set()

        # 2. Mixed values + broken string in INSERTED_ROW_BIT repairs only the string
        ov_mix = ov_nan.with_edits({cid: {INSERTED_ROW_BIT + 4: broken}})
        changed_cids2: set[str] = set()
        cols_out2, ov_out2, changed2 = repair_column_mojibake_op(
            snap0,
            MojibakeRepairConfig(col_ids=[cid], encode_as="cp1252", decode_as="utf-8"),
            ov_mix,
            engine._temp_store,
            changed_cell_col_ids_out=changed_cids2,
        )
        assert changed2 == 1
        assert changed_cids2 == {cid}
        # Physical rows unchanged -> no unnecessary sidecar created
        assert cols_out2[0].ipc_path == snap0.columns[0].ipc_path
        ins_map = ov_out2.get(cid)
        assert ins_map is not None
        assert math.isnan(ins_map[INSERTED_ROW_BIT])
        assert ins_map[INSERTED_ROW_BIT + 1] == 42
        assert ins_map[INSERTED_ROW_BIT + 2] is True
        assert ins_map[INSERTED_ROW_BIT + 3] is None
        assert ins_map[INSERTED_ROW_BIT + 4] == "Müller"


def test_phase57a_shared_codec_validator_and_recipe_contracts(tmp_path: Path) -> None:
    """Shared _codecs validation, recipe.validate() rules, and new_col_suffix replay."""
    import pytest

    from csv_editor.engine._codecs import canonical_codec_name, is_valid_text_codec
    from csv_editor.engine.recipe import Recipe, RecipeRunner, RecipeStep

    # 1. Shared text codec validator
    for valid in ("utf-8", "utf8", "cp1252", "windows-1252", "latin-1", "utf-8-sig"):
        assert is_valid_text_codec(valid) is True
    for invalid in ("", "   ", " utf-8 ", "not-a-codec", "hex", "base64", "zlib", "rot_13"):
        assert is_valid_text_codec(invalid) is False
        assert canonical_codec_name(invalid) is None
    assert canonical_codec_name("utf-8") == canonical_codec_name("utf8")
    assert canonical_codec_name("cp1252") == canonical_codec_name("windows-1252")
    assert canonical_codec_name("latin-1") == canonical_codec_name("iso-8859-1")

    # 2. recipe.validate() rejects invalid codecs, encode_as == decode_as, bad passes/suffix
    def _make_recipe(params: dict) -> Recipe:
        return Recipe(
            name="moji_check",
            steps=[RecipeStep(kind="mojibake_repair", params=params, label="moji")],
        )

    for bad_params in (
        {"encode_as": "hex", "decode_as": "utf-8"},
        {"encode_as": "base64", "decode_as": "utf-8"},
        {"encode_as": "rot_13", "decode_as": "utf-8"},
        {"encode_as": "cp1252", "decode_as": "bogus-enc"},
        {"encode_as": "utf-8", "decode_as": "utf-8"},
        {"encode_as": "utf-8", "decode_as": "utf8"},
        {"encode_as": "cp1252", "decode_as": "windows-1252"},
        {"encode_as": "latin-1", "decode_as": "iso-8859-1"},
        {"decode_as": "cp1252"},  # collides with default encode_as="cp1252"
        {"encode_as": "utf8"},  # collides with default decode_as="utf-8"
        {"encode_as": "cp1252", "decode_as": "utf-8", "passes": 0},
        {"encode_as": "cp1252", "decode_as": "utf-8", "passes": 6},
        {"encode_as": "cp1252", "decode_as": "utf-8", "new_col_suffix": ""},
        {"encode_as": "cp1252", "decode_as": "utf-8", "new_col_suffix": "   "},
        {"encode_as": "cp1252", "decode_as": "utf-8", "new_col_suffix": 123},
    ):
        with pytest.raises(ValueError):
            _make_recipe(bad_params).validate()

    # Valid boundary passes (1..5) and custom suffix pass validation
    _make_recipe(
        {
            "cols": ["txt"],
            "encode_as": "cp1252",
            "decode_as": "utf-8",
            "passes": 5,
            "in_place": False,
            "new_col_suffix": "_fixed",
        }
    ).validate()

    # 3. Record + replay with default suffix (_repariert) and custom new_col_suffix
    broken = _make_mojibake("Müller", "utf-8", "cp1252")
    src = tmp_path / "suffix_src.csv"
    src.write_text(f"txt\n{broken}\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp_rec") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=src, delimiter=";", all_as_text=True))
        cid = snap0.columns[0].col_id

        # Default suffix keeps `_repariert` and omits `new_col_suffix` from recipe params
        snap_def = engine.apply_mojibake_repair(
            MojibakeRepairConfig(
                col_ids=[cid],
                encode_as="cp1252",
                decode_as="utf-8",
                in_place=False,
            )
        )
        assert [c.name for c in snap_def.columns] == ["txt", "txt_repariert"]
        step_def = engine.get_active_recipe().steps[-1]
        assert "new_col_suffix" not in step_def.params

        # Custom suffix records & replays cleanly
        engine.undo()
        snap_custom = engine.apply_mojibake_repair(
            MojibakeRepairConfig(
                col_ids=[cid],
                encode_as="cp1252",
                decode_as="utf-8",
                in_place=False,
                new_col_suffix="_fixed",
            )
        )
        assert [c.name for c in snap_custom.columns] == ["txt", "txt_fixed"]
        step_custom = engine.get_active_recipe().steps[-1]
        assert step_custom.params["new_col_suffix"] == "_fixed"

        rec = Recipe(
            name="custom_suffix_replay",
            import_config={"delimiter": ";", "encoding": "utf-8", "all_as_text": True},
            export_config={"delimiter": ";", "encoding": "utf-8", "line_terminator": "\n"},
            steps=[step_custom],
        )
        rec.validate()
        out = tmp_path / "suffix_out.csv"
        RecipeRunner.run(rec, src, out, temp_root=tmp_path / "temp_replay")
        assert out.read_text(encoding="utf-8").splitlines() == [
            "txt;txt_fixed",
            f"{broken};Müller",
        ]


# ---------------------------------------------------------------------------
# Phase 57b regression tests: 3-class model, global net balance & codepages
# ---------------------------------------------------------------------------


def _make_sloppy_mojibake(text: str, true_enc: str, wrong_enc: str, passes: int = 1) -> str:
    cur = text
    for _ in range(passes):
        raw = cur.encode(true_enc)
        parts: list[str] = []
        for b in raw:
            try:
                parts.append(bytes([b]).decode(wrong_enc))
            except UnicodeDecodeError:
                parts.append(chr(b))
        cur = "".join(parts)
    return cur


def test_phase57b_clean_international_and_russian_zero_false_positives() -> None:
    """Clean German + international + Russian names must yield 0 false positives."""
    intl_only = [
        "café",
        "Ångström",
        "André",
        "René",
        "§ 1",
        "Škoda",
        "120 m³",
        "Brand™",
        "İstanbul",
        "день",
        "Центр",
        "„Hallo“",
        "2024–2025",
        "A — B",
        "mehr…",
        "it’s",
        "• item",
        "heiß“",
        "Spaß…",
        "groß–klein",
    ]
    with_german = ["Müller", "Straße", "Köln", "Österreich", "100 €", *intl_only]

    assert detect_mojibake_candidates(intl_only, expected_chars=CHARSET_PRESETS["de"]) == []
    assert detect_mojibake_candidates(with_german, expected_chars=CHARSET_PRESETS["de"]) == []
    # Also verify pure clean Russian under "de" produces 0 candidates and no cell corruption
    ru_clean = ["день", "Центр", "Москва", "Привет"]
    assert detect_mojibake_candidates(ru_clean, expected_chars=CHARSET_PRESETS["de"]) == []
    for word in ru_clean:
        assert (
            repair_value(word, "cp1251", "cp1252", 1, True, CHARSET_PRESETS["de"]) == word
        )

    # Direct 1-byte->1-byte Class-2 cannibalization protection
    assert repair_value("café", "mac_roman", "cp850", 1, True, CHARSET_PRESETS["de"]) == "café"
    assert repair_value("§ 1", "cp1252", "mac_roman", 1, True, CHARSET_PRESETS["de"]) == "§ 1"
    assert repair_value("120 m³", "cp850", "cp1252", 1, True, CHARSET_PRESETS["de"]) == "120 m³"
    assert repair_value("Brand™", "cp1252", "cp850", 1, True, CHARSET_PRESETS["de"]) == "Brand™"
    assert repair_value("Škoda", "cp1252", "mac_roman", 1, True, CHARSET_PRESETS["de"]) == "Škoda"


def test_phase57b_utf8_typography_symbols_emojis_and_multipass() -> None:
    """1x/2x/3x UTF-8 mojibake including typography, symbols, emojis, and Ä°stanbul repair."""
    samples_clean = [
        "„Hallo“",
        "2024–2025",
        "A — B",
        "mehr…",
        "it’s",
        "• item",
        "Café “Pro”",
        "Çağlar",
        "İstanbul",
        "Brand™",
        "Müller 🚀",
        "№ 5 → ≥ 10 ✓ ★",
    ]
    # 1x UTF-8-as-CP1252 under German preset
    broken_1x = [_make_sloppy_mojibake(s, "utf-8", "cp1252", passes=1) for s in samples_clean]
    cands_1x = detect_mojibake_candidates(broken_1x, expected_chars=CHARSET_PRESETS["de"])
    assert cands_1x
    assert cands_1x[0].encode_as == "cp1252"
    assert cands_1x[0].decode_as == "utf-8"
    assert cands_1x[0].passes == 1
    # No encode_as="utf-8" and no redundant 2x/3x candidates on pure 1x mojibake
    assert all(c.encode_as != "utf-8" for c in cands_1x)
    assert not any(c.encode_as == "cp1252" and c.passes > 1 for c in cands_1x)
    for orig, broken in zip(samples_clean, broken_1x, strict=True):
        assert (
            repair_value(broken, "cp1252", "utf-8", 1, True, CHARSET_PRESETS["de"]) == orig
        ), f"1x failed for {orig!r} ({broken!r})"

    # 2x UTF-8-as-CP1252 must not stall after Pass 1
    double_targets = ["„Hallo“", "2024–2025", "Çağlar", "İstanbul", "Müller 🚀", "für"]
    broken_2x = [_make_sloppy_mojibake(s, "utf-8", "cp1252", passes=2) for s in double_targets]
    cands_2x = detect_mojibake_candidates(broken_2x, expected_chars=CHARSET_PRESETS["de"])
    assert cands_2x
    assert cands_2x[0].decode_as == "utf-8"
    assert cands_2x[0].passes == 2
    assert not any(c.encode_as == "cp1252" and c.passes == 3 for c in cands_2x)
    for orig, broken in zip(double_targets, broken_2x, strict=True):
        assert (
            repair_value(broken, "cp1252", "utf-8", 2, True, CHARSET_PRESETS["de"]) == orig
        ), f"2x failed for {orig!r} ({broken!r})"

    # 3x UTF-8-as-CP1252 (fÃƒÆ’Ã‚Â¼r -> für)
    triple_clean = ["für", "Müller", "Straße"]
    broken_3x = [_make_sloppy_mojibake(s, "utf-8", "cp1252", passes=3) for s in triple_clean]
    assert broken_3x[0] == "fÃƒÆ’Ã‚Â¼r"
    cands_3x = detect_mojibake_candidates(broken_3x, expected_chars=CHARSET_PRESETS["de"])
    assert cands_3x
    assert cands_3x[0].decode_as == "utf-8"
    assert cands_3x[0].passes == 3
    for orig, broken in zip(triple_clean, broken_3x, strict=True):
        assert (
            repair_value(broken, "cp1252", "utf-8", 3, True, CHARSET_PRESETS["de"]) == orig
        )


def test_phase57b_new_codepages_sloppy_gaps_and_ru_preset() -> None:
    """cp1250, cp1254, cp1251, generalized C1-gap encoding, and ru preset work end-to-end."""
    from csv_editor.engine.mojibake import SUPPORTED_ENCODINGS, _encode_text

    for enc in ("cp1250", "cp1254", "cp1251"):
        assert enc in SUPPORTED_ENCODINGS

    # Generalized Sloppy-C1-gap fallback for cp1250/cp1254/cp1251
    assert _encode_text("a\x88\x98b", "cp1250") == b"a\x88\x98b"
    assert _encode_text("a\x8e\x9eb", "cp1254") == b"a\x8e\x9eb"
    assert _encode_text("a\x98b", "cp1251") == b"a\x98b"

    # CP1250 legacy mojibake (Polish: Wrocław, Łódź, Żółć)
    pl_clean = ["Wrocław", "Łódź", "Żółć"]
    pl_broken = [_make_sloppy_mojibake(w, "cp1250", "cp1252") for w in pl_clean]
    assert pl_broken[0] == "Wroc³aw"
    cands_pl = detect_mojibake_candidates(pl_broken, expected_chars=CHARSET_PRESETS["pl"])
    assert cands_pl
    assert cands_pl[0].encode_as == "cp1252"
    assert cands_pl[0].decode_as == "cp1250"
    assert [
        repair_value(w, "cp1252", "cp1250", 1, True, CHARSET_PRESETS["pl"]) for w in pl_broken
    ] == pl_clean

    # CP1254 legacy mojibake (Turkish: İstanbul, Çağlar, Şahin, Güneş)
    tr_clean = ["İstanbul", "Çağlar", "Şahin", "Güneş"]
    tr_broken = [_make_sloppy_mojibake(w, "cp1254", "cp1252") for w in tr_clean]
    cands_tr = detect_mojibake_candidates(tr_broken, expected_chars=CHARSET_PRESETS["tr"])
    assert cands_tr
    assert cands_tr[0].encode_as == "cp1252"
    assert cands_tr[0].decode_as == "cp1254"
    assert [
        repair_value(w, "cp1252", "cp1254", 1, True, CHARSET_PRESETS["tr"]) for w in tr_broken
    ] == tr_clean

    # CP1251 legacy mojibake & UTF-8-as-CP1251 under ru preset
    ru_clean = ["день", "Центр", "Москва", "Привет"]
    ru_broken_1252 = [_make_sloppy_mojibake(w, "cp1251", "cp1252") for w in ru_clean]
    cands_ru_1b = detect_mojibake_candidates(ru_broken_1252, expected_chars=CHARSET_PRESETS["ru"])
    assert cands_ru_1b
    assert cands_ru_1b[0].encode_as == "cp1252"
    assert cands_ru_1b[0].decode_as == "cp1251"
    assert [
        repair_value(w, "cp1252", "cp1251", 1, True, CHARSET_PRESETS["ru"])
        for w in ru_broken_1252
    ] == ru_clean

    ru_broken_utf8 = [_make_sloppy_mojibake(w, "utf-8", "cp1251") for w in ru_clean]
    cands_ru_utf8 = detect_mojibake_candidates(ru_broken_utf8, expected_chars=CHARSET_PRESETS["ru"])
    assert cands_ru_utf8
    assert cands_ru_utf8[0].encode_as == "cp1251"
    assert cands_ru_utf8[0].decode_as == "utf-8"
    assert [
        repair_value(w, "cp1251", "utf-8", 1, True, CHARSET_PRESETS["ru"])
        for w in ru_broken_utf8
    ] == ru_clean

    # Legacy MacRoman-as-Latin1 / CP1252-as-MacRoman cedilla (`M¸ller` -> `Müller`)
    assert (
        repair_value("M\x9fller", "latin-1", "mac_roman", 1, True, CHARSET_PRESETS["de"])
        == "Müller"
    )
    assert (
        repair_value("M¸ller", "mac_roman", "cp1252", 1, True, CHARSET_PRESETS["de"])
        == "Müller"
    )
    assert repair_value("M„rz", "cp1252", "cp850", 1, True, CHARSET_PRESETS["de"]) == "März"
    assert repair_value("Gr”áe", "cp1252", "cp850", 1, True, CHARSET_PRESETS["de"]) == "Größe"


# ---------------------------------------------------------------------------
# Phase 57c regression tests: deterministic, shadow-safe, early-stop sampling
# ---------------------------------------------------------------------------


def test_phase57c_overlay_shadow_and_header_tagging_single_and_multi(tmp_path: Path) -> None:
    """Manual overlay fixes hide stale IPC mojibake; single & multi tag headers apart from cells."""
    csv_path = tmp_path / "shadow.csv"
    csv_path.write_text(
        "ï»¿MÃ¼ller;name\n"
        "MÃ¼nchen;KÃ¶ln\n"
        "StraÃŸe;Berlin\n",
        encoding="utf-8",
    )
    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap0 = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        c0, c1 = snap0.columns[0].col_id, snap0.columns[1].col_id

        # Manually fix row 0 in c0 to clean German and row 0 in c1 to plain ASCII in overlay
        engine.set_cells([(0, c0, "München"), (0, c1, "Cologne")])

        # Single-column scan on c0: header tagged, overlay edit shown, stale IPC 'MÃ¼nchen' hidden!
        s_res = engine.sample_non_ascii_scan(c0)
        assert s_res.header_samples == ["ï»¿MÃ¼ller"]
        assert "München" in s_res.cell_samples
        assert "StraÃŸe" in s_res.cell_samples
        assert "MÃ¼nchen" not in s_res.samples

        # Single-column scan on c1: stale IPC 'KÃ¶ln' hidden by ASCII overlay edit 'Cologne'
        s_res_c1 = engine.sample_non_ascii_scan(c1)
        assert s_res_c1.samples == []

        # Multi-column scan matches exact same shadow & header-tagging guarantees
        m_res = engine.sample_non_ascii_scan_multi([c0, c1])
        assert m_res.header_samples == ["ï»¿MÃ¼ller"]
        assert "MÃ¼nchen" not in m_res.samples
        assert "KÃ¶ln" not in m_res.samples
        assert "München" in m_res.cell_samples
        assert "StraÃŸe" in m_res.cell_samples
        assert engine.sample_non_ascii_values(c0) == s_res.samples
        assert engine.sample_non_ascii_values_multi([c0, c1]) == m_res.samples


def test_phase57c_giant_cell_budget_and_determinism(tmp_path: Path) -> None:
    """50 KB giant cells are windowed in Polars (<=256 chars), <=32 KB total, deterministic."""
    from csv_editor.engine._non_ascii_sampling import (
        SAMPLE_CELL_MAX_CHARS,
        SAMPLE_TEXT_BUDGET_BYTES,
    )

    pad_before = "a" * 45_000
    pad_after = "b" * 5_000
    rows = [f"{pad_before}MÃ¼ller_{i:03d}{pad_after}" for i in range(180)]
    csv_path = tmp_path / "giant.csv"
    csv_path.write_text("txt\n" + "\n".join(rows) + "\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        cid = snap.columns[0].col_id

        res1 = engine.sample_non_ascii_scan_multi([cid], max_samples=500)
        res2 = engine.sample_non_ascii_scan_multi([cid], max_samples=500)

        assert res1.samples == res2.samples  # strictly deterministic (maintain_order=True)
        assert len(res1.cell_samples) >= 30
        assert res1.text_bytes <= SAMPLE_TEXT_BUDGET_BYTES
        total_utf8 = sum(len(s.encode("utf-8")) for s in res1.samples)
        assert total_utf8 <= SAMPLE_TEXT_BUDGET_BYTES
        for item in res1.cell_samples:
            assert len(item) <= SAMPLE_CELL_MAX_CHARS
            assert "MÃ¼ller_" in item


def test_phase57c_early_stop_low_cardinality_deep_scan_and_cancel(tmp_path: Path) -> None:
    """Two-stage early-stop halts after Batch 0 on sufficient evidence; deep_scan + CancelToken."""
    import polars as pl
    import pyarrow as pa
    import pytest

    from csv_editor.engine import _columns
    from csv_editor.engine.overlay import EditOverlay
    from csv_editor.engine.temp_store import TempStore
    from csv_editor.engine.types import (
        BATCH_SIZE,
        CancelToken,
        ColumnRef,
        OperationCancelledError,
        TableSnapshot,
    )

    with TempStore(temp_root=tmp_path / "ts") as store:
        # Helper to build a multi-batch TableSnapshot directly in TempStore (fast, exact batches)
        def _make_multi_batch_snap(batch_lists: list[list[str]]) -> TableSnapshot:
            ipc_path = store.next_path(prefix="base", suffix=".arrow")
            schema = pa.schema([pa.field("c0", pa.string())])
            total = 0
            with store.create_writer(ipc_path, schema) as w:
                for vals in batch_lists:
                    arr = pa.array(vals, type=pa.string())
                    w.write_batch(pa.RecordBatch.from_arrays([arr], schema=schema))
                    total += len(vals)
            col = ColumnRef(
                col_id="c0", name="city", ipc_path=ipc_path, physical_name="c0", dtype=pl.String()
            )
            return TableSnapshot(
                description="test",
                physical_row_count=total,
                columns=(col,),
                base_row_ids_path=None,
                total_rows=total,
                view_row_ids_path=None,
                visible_rows=total,
            )

        # 1. Low-cardinality (35 unique cities in Batch 0 across 4 batches): stops after Batch 0!
        cities = [f"MÃ¼nchen_{i:02d}" for i in range(35)]
        b_full = [cities[i % len(cities)] for i in range(BATCH_SIZE)]
        snap_low_card = _make_multi_batch_snap([b_full, b_full, b_full, b_full])

        res_lc = _columns.sample_non_ascii_scan_multi_op(
            snap_low_card, ["c0"], EditOverlay(), store, max_samples=500, max_scan_batches=20
        )
        assert res_lc.scanned_batches == 1
        assert res_lc.total_batches == 4
        assert res_lc.unique_count == 35
        assert res_lc.is_partial_scan is False

        # 2. Evidence via >=200 non-ASCII chars (<30 unique values) ALSO stops after Batch 0!
        rich_vals = [f"{'Ã¼' * 12}_{i:02d}" for i in range(10)]  # 10 values * 24 = 240 non-ASCII
        b_rich = [rich_vals[i % len(rich_vals)] for i in range(BATCH_SIZE)]
        snap_rich = _make_multi_batch_snap([b_rich, b_rich, b_rich])
        res_rich = _columns.sample_non_ascii_scan_multi_op(
            snap_rich, ["c0"], EditOverlay(), store, max_samples=500, max_scan_batches=20
        )
        assert res_rich.scanned_batches == 1
        assert res_rich.unique_count == 10
        assert res_rich.non_ascii_chars >= 200
        assert res_rich.is_partial_scan is False

        # 3. Late mojibake in Batch 4: auto-scan hits batch cap -> is_partial_scan=True;
        #    explicit deep_scan=True scans all batches with progress and finds them!
        b_ascii = ["Berlin"] * BATCH_SIZE
        b_late = ["Berlin"] * (BATCH_SIZE - 2) + ["StraÃŸe", "KÃ¶ln"]
        snap_late = _make_multi_batch_snap([b_ascii, b_ascii, b_ascii, b_ascii, b_late])

        res_auto = _columns.sample_non_ascii_scan_multi_op(
            snap_late, ["c0"], EditOverlay(), store, max_samples=200, max_scan_batches=2
        )
        assert res_auto.scanned_batches == 2
        assert res_auto.total_batches == 5
        assert res_auto.samples == []
        assert res_auto.is_partial_scan is True

        pcts: list[int] = []
        res_deep = _columns.sample_non_ascii_scan_multi_op(
            snap_late,
            ["c0"],
            EditOverlay(),
            store,
            max_samples=200,
            max_scan_batches=2,
            deep_scan=True,
            progress=lambda p, _m: pcts.append(p),
        )
        assert res_deep.scanned_batches == 5
        assert res_deep.cell_samples == ["StraÃŸe", "KÃ¶ln"]
        assert res_deep.is_partial_scan is False
        assert pcts[-1] == 100

        # 4. Deep-scan respects CancelToken cooperatively
        tok = CancelToken()

        def _cancel_after_first(_pct: int, _msg: str) -> None:
            tok.cancel()

        with pytest.raises(OperationCancelledError):
            _columns.sample_non_ascii_scan_multi_op(
                snap_late,
                ["c0"],
                EditOverlay(),
                store,
                max_samples=200,
                max_scan_batches=2,
                cancel_token=tok,
                deep_scan=True,
                progress=_cancel_after_first,
            )


# ==============================================================================
# Phase 57d: UI/UX Overhaul, Async Analysis, Header BOM Preview, U+FFFD & No-Op
# ==============================================================================


def test_phase57d_dialog_async_open_scope_true_counts_and_non_text_banners(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Async dialog open, text-only default scope, true match counts >25, and non-text banners."""
    # 1. Mixed table (Int64 + Date String + Text String with >25 unique mojibake values)
    words = [f"MÃ¼ller_{i:02d}" for i in range(35)]
    lines = ["id;datum;name"] + [
        f"{i + 1};2026-01-{(i % 28) + 1:02d};{w}" for i, w in enumerate(words)
    ]
    csv_path = tmp_csv_dir / "phase57d_mixed.csv"
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp_mixed") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=False))
        # Mark datum column explicitly as date if not already detected
        cols = tuple(
            ColumnRef(
                col_id=c.col_id,
                name=c.name,
                ipc_path=c.ipc_path,
                physical_name=c.physical_name,
                dtype=c.dtype,
                is_date=(c.name == "datum"),
            )
            for c in snap.columns
        )

        # Open with initial_samples=None -> async sampling + candidate detection
        dlg = MojibakeRepairDialog(engine=engine, columns=cols, initial_samples=None)
        qtbot.addWidget(dlg)

        # Default scope: only plain text column ("name"), excluding Int64 ("id") & date ("datum")
        assert dlg.scope_all_radio.isChecked()
        assert dlg.selected_col_ids() == [cols[2].col_id]
        assert not dlg.advanced_container.isVisible()

        qtbot.waitUntil(lambda: dlg.candidate_list.count() >= 1, timeout=5000)

        # True match count (35, NOT capped at 25) and no raw "Score:" string
        top_text = dlg.candidate_list.item(0).text()
        assert "35" in top_text
        assert "Score:" not in top_text
        assert dlg._ok_btn is not None and dlg._ok_btn.isEnabled()  # noqa: SLF001

        # Preview is representative (<= 30 rows) and shows column name in Source column (col 2)
        assert 20 <= dlg.preview_table.rowCount() <= 30
        assert dlg.preview_table.item(0, 2).text() == "name"
        dlg.close()

        # 2. Right-clicking numeric column shows friendly info banner and disables OK
        dlg_num = MojibakeRepairDialog(
            engine=engine,
            columns=cols,
            initial_col_idx=0,
            initial_samples=None,
            preselect_only_initial=True,
        )
        qtbot.addWidget(dlg_num)
        assert dlg_num.scope_selected_radio.isChecked()
        assert dlg_num.selected_col_ids() == []
        assert not dlg_num.info_banner.isHidden()
        assert "id" in dlg_num.info_banner.text()
        assert dlg_num._ok_btn is not None and not dlg_num._ok_btn.isEnabled()  # noqa: SLF001
        dlg_num.close()

        # 3. Table with 0 text columns shows friendly info banner and disables OK
        num_only_cols = (cols[0],)
        dlg_empty = MojibakeRepairDialog(engine=engine, columns=num_only_cols, initial_samples=None)
        qtbot.addWidget(dlg_empty)
        assert not dlg_empty.info_banner.isHidden()
        assert dlg_empty.selected_col_ids() == []
        assert dlg_empty._ok_btn is not None and not dlg_empty._ok_btn.isEnabled()  # noqa: SLF001
        dlg_empty.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_phase57d_header_bom_preview_invisibles_and_fffd_banner(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Header BOM preview matches clean_header_name(), invisibles visible, U+FFFD shows banner."""
    from csv_editor.engine.mojibake import NonAsciiSampleResult

    csv_path = tmp_csv_dir / "phase57d_bom.csv"
    csv_path.write_text(
        "ï»¿id;\ufeffstadt;notiz\n1;MÃ¼nchen;A\u00a0B\n2;KÃ¶ln;bad_\ufffd_char\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp_bom") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        scan = engine.sample_non_ascii_scan_multi([c.col_id for c in snap.columns])

        dlg = MojibakeRepairDialog(
            engine=engine,
            columns=snap.columns,
            initial_scan_result=scan,
        )
        qtbot.addWidget(dlg)

        # U+FFFD present -> warning banner visible
        assert not dlg.fffd_banner.isHidden()
        assert "\ufffd" in dlg.fffd_banner.text()

        # Preview shows header BOMs cleaned identically to apply + invisible [BOM] / [NBSP] markers
        rows = [
            (
                dlg.preview_table.item(r, 0).text(),
                dlg.preview_table.item(r, 1).text(),
                dlg.preview_table.item(r, 2).text(),
            )
            for r in range(dlg.preview_table.rowCount())
        ]
        # Header ï»¿id -> id, \ufeffstadt -> [BOM]stadt -> stadt
        assert any(o == "ï»¿id" and rep == "id" and "[" in src for o, rep, src in rows)
        assert any(o == "[BOM]stadt" and rep == "stadt" and "[" in src for o, rep, src in rows)
        # NBSP rendered visibly
        assert any("[NBSP]" in o for o, _rep, _src in rows)
        dlg.close()

        # Partial scan -> deep scan button shown; complete scan -> hidden
        partial = NonAsciiSampleResult(
            header_samples=[],
            cell_samples=["MÃ¼nchen"],
            scanned_batches=2,
            total_batches=10,
            non_ascii_chars=2,
            text_bytes=9,
            has_unscanned_batches=True,
            cell_sample_cols=["stadt"],
        )
        dlg_partial = MojibakeRepairDialog(
            engine=engine, columns=snap.columns, initial_scan_result=partial
        )
        qtbot.addWidget(dlg_partial)
        assert not dlg_partial.deep_scan_btn.isHidden()
        assert dlg_partial.fffd_banner.isHidden()
        dlg_partial.close()


def test_phase57d_manual_override_same_encoding_guard_and_zero_candidate_disable(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Manual override preserves settings across re-analysis, blocks enc==dec, gates OK button."""
    csv_path = tmp_csv_dir / "phase57d_clean.csv"
    csv_path.write_text("id;txt\n1;Müller\n2;Straße\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp_clean") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))

        # 1. Clean text -> 0 candidates -> Repair button disabled
        dlg = MojibakeRepairDialog(
            engine=engine,
            columns=snap.columns,
            initial_samples=["Müller", "Straße"],
        )
        qtbot.addWidget(dlg)
        assert dlg.candidate_list.count() == 0
        assert dlg._ok_btn is not None and not dlg._ok_btn.isEnabled()  # noqa: SLF001

        # Expand collapsible Advanced section
        assert dlg.advanced_container.isHidden()
        dlg.advanced_toggle_btn.setChecked(True)
        assert not dlg.advanced_container.isHidden()

        # Manual selection with enc == dec -> warning shown & OK stays disabled
        utf8_idx = dlg.encode_as_combo.findData("utf-8")
        assert utf8_idx >= 0
        dlg.encode_as_combo.setCurrentIndex(utf8_idx)
        dlg.decode_as_combo.setCurrentIndex(utf8_idx)
        assert not dlg.same_encoding_warning.isHidden()
        assert not dlg._ok_btn.isEnabled()  # noqa: SLF001

        # Manual selection that changes preview (only_suspicious=False) -> enabled
        dlg.only_suspicious_check.setChecked(False)
        cp850_idx = dlg.decode_as_combo.findData("cp850")
        cp1252_idx = dlg.encode_as_combo.findData("cp1252")
        dlg.encode_as_combo.setCurrentIndex(cp1252_idx)
        dlg.decode_as_combo.setCurrentIndex(cp850_idx)
        assert dlg.same_encoding_warning.isHidden()
        assert dlg._ok_btn.isEnabled()  # noqa: SLF001
        dlg.close()

        # 2. Manual override on mojibake table deselects list & survives re-analysis
        dlg2 = MojibakeRepairDialog(
            engine=engine,
            columns=snap.columns,
            initial_samples=["MÃ¼ller", "StraÃŸe"],
        )
        qtbot.addWidget(dlg2)
        assert dlg2.candidate_list.count() >= 1
        assert dlg2.candidate_list.currentRow() == 0

        # Manually switch encode_as to latin-1
        l1_idx = dlg2.encode_as_combo.findData("latin-1")
        dlg2.encode_as_combo.setCurrentIndex(l1_idx)
        assert dlg2.candidate_list.currentRow() == -1
        assert dlg2.get_config().encode_as == "latin-1"

        # Trigger debounced re-analysis via target_chars_edit -> must NOT overwrite manual latin-1
        dlg2.target_chars_edit.setText("äöüßÄÖÜ€é")
        qtbot.waitUntil(
            lambda: not dlg2._is_analyzing and not dlg2._target_chars_timer.isActive(),  # noqa: SLF001
            timeout=5000,
        )
        assert dlg2.get_config().encode_as == "latin-1"
        assert dlg2.candidate_list.currentRow() == -1
        dlg2.close()
        QThreadPool.globalInstance().waitForDone(2000)


def test_phase57d_main_window_immediate_open_and_noop_statusbar(
    qtbot, tmp_csv_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MainWindow.open_mojibake_dialog opens immediately and reports explicit no-op message."""
    from csv_editor.i18n import get_language, set_language, t
    from csv_editor.ui.main_window import MainWindow

    csv_path = tmp_csv_dir / "phase57d_mw.csv"
    csv_path.write_text("id;name\n1;Müller\n2;Straße\n", encoding="utf-8")

    orig_lang = get_language()
    try:
        set_language("de")
        win = MainWindow()
        qtbot.addWidget(win)
        win.load_csv_config(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        qtbot.waitUntil(lambda: win._current_file == csv_path, timeout=5000)  # noqa: SLF001

        opened_sync: list[bool] = []

        def _fake_exec(dlg_self: MojibakeRepairDialog) -> int:
            opened_sync.append(True)
            # Force a no-op repair config (clean text with only_suspicious=True)
            return int(MojibakeRepairDialog.DialogCode.Accepted)

        monkeypatch.setattr(MojibakeRepairDialog, "exec", _fake_exec)
        win.open_mojibake_dialog(None)
        # Dialog must have been opened immediately (synchronously inside open_mojibake_dialog)
        assert opened_sync == [True]

        # Wait for the background apply_mojibake_repair no-op to finish and update status bar
        expected_noop = t("status.mojibake_noop")
        qtbot.waitUntil(
            lambda: win.statusBar().currentMessage() == expected_noop,
            timeout=5000,
        )
        win.close()
        QThreadPool.globalInstance().waitForDone(2000)
    finally:
        set_language(orig_lang)


# ==============================================================================
# Phase 57e: Audit Fixes (BUG-57-01, BUG-57-02, BUG-57-03)
# ==============================================================================


def test_phase57e_deep_scan_ignores_evidence_early_stop_and_reports_sample_limit(
    qtbot, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """BUG-57-01/02: deep_scan skips evidence_reached(), finds late mojibake, reports limit."""
    import polars as pl
    import pyarrow as pa

    from csv_editor.engine import _columns
    from csv_editor.engine.mojibake import NonAsciiSampleResult
    from csv_editor.engine.overlay import EditOverlay
    from csv_editor.engine.temp_store import TempStore
    from csv_editor.engine.types import BATCH_SIZE, TableSnapshot
    from csv_editor.i18n import get_language, set_language

    with TempStore(tmp_path / "temp_57e") as store:

        def _make_snap(batch_lists: list[list[str]]) -> TableSnapshot:
            ipc_path = store.next_path(prefix="b57e", suffix=".arrow")
            schema = pa.schema([pa.field("c0", pa.string())])
            with store.create_writer(ipc_path, schema) as writer:
                for vals in batch_lists:
                    arr = pa.array(vals, type=pa.string())
                    writer.write_batch(pa.RecordBatch.from_arrays([arr], schema=schema))
            total = sum(len(b) for b in batch_lists)
            col = ColumnRef("c0", "txt", ipc_path, "c0", pl.String())
            return TableSnapshot("t", total, (col,), None, total, None, total)

        # 1. Batch 0 has 35 clean values (>=30 evidence); Batch 3 has late mojibake
        clean_names = [f"Café_{i:02d}" for i in range(35)]
        b_clean = [clean_names[i % len(clean_names)] for i in range(BATCH_SIZE)]
        b_ascii = ["Berlin"] * BATCH_SIZE
        b_late = ["Berlin"] * (BATCH_SIZE - 2) + ["StraÃŸe", "KÃ¶ln"]
        snap = _make_snap([b_clean, b_ascii, b_ascii, b_late])

        res_auto = _columns.sample_non_ascii_scan_multi_op(
            snap, ["c0"], EditOverlay(), store, max_samples=500, max_scan_batches=20
        )
        assert res_auto.scanned_batches == 1
        assert "StraÃŸe" not in res_auto.cell_samples
        assert res_auto.hit_sample_limit is False

        # deep_scan=True must NOT stop at evidence_reached() -> scans all 4 batches
        res_deep = _columns.sample_non_ascii_scan_multi_op(
            snap,
            ["c0"],
            EditOverlay(),
            store,
            max_samples=500,
            max_scan_batches=20,
            deep_scan=True,
        )
        assert res_deep.scanned_batches == 4
        assert res_deep.total_batches == 4
        assert "StraÃŸe" in res_deep.cell_samples
        assert "KÃ¶ln" in res_deep.cell_samples
        assert res_deep.hit_sample_limit is False

        # 2. When deep_scan hits hard sample limit before last batch -> hit_sample_limit=True
        many_b0 = [f"Müller_{i:04d}" for i in range(60)] + ["Berlin"] * (BATCH_SIZE - 60)
        snap_cap = _make_snap([many_b0, b_ascii, b_ascii, b_late])
        res_cap = _columns.sample_non_ascii_scan_multi_op(
            snap_cap,
            ["c0"],
            EditOverlay(),
            store,
            max_samples=50,
            max_scan_batches=20,
            deep_scan=True,
        )
        assert res_cap.scanned_batches == 1
        assert res_cap.total_batches == 4
        assert res_cap.hit_sample_limit is True
        assert res_cap.is_partial_scan is False

    # 3. UI wording: "Weiter suchen" + sample-limit status hint
    csv_path = tmp_csv_dir / "phase57e_ui.csv"
    csv_path.write_text("id;name\n1;MÃ¼ller\n", encoding="utf-8")
    orig_lang = get_language()
    try:
        set_language("de")
        with CsvEngine(temp_root=tmp_path / "temp_57e_ui") as engine:
            snap_ui = engine.load_csv(
                CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True)
            )
            partial = NonAsciiSampleResult(
                header_samples=[],
                cell_samples=["MÃ¼ller"],
                scanned_batches=2,
                total_batches=10,
                non_ascii_chars=2,
                text_bytes=8,
                has_unscanned_batches=True,
                cell_sample_cols=["name"],
            )
            dlg = MojibakeRepairDialog(engine, snap_ui.columns, initial_scan_result=partial)
            qtbot.addWidget(dlg)
            assert dlg.deep_scan_btn.text() == "Weiter suchen"
            assert not dlg.deep_scan_btn.isHidden()
            assert dlg.deep_scan_btn.toolTip()
            dlg.close()

            capped = NonAsciiSampleResult(
                header_samples=[],
                cell_samples=["MÃ¼ller"],
                scanned_batches=3,
                total_batches=12,
                non_ascii_chars=2000,
                text_bytes=32768,
                has_unscanned_batches=False,
                cell_sample_cols=["name"],
                hit_sample_limit=True,
            )
            dlg_cap = MojibakeRepairDialog(engine, snap_ui.columns, initial_scan_result=capped)
            qtbot.addWidget(dlg_cap)
            assert dlg_cap.deep_scan_btn.isHidden()
            assert "Stichproben-Limit nach 3 von 12 Blöcken erreicht" in dlg_cap.status_label.text()
            dlg_cap.close()
    finally:
        set_language(orig_lang)


def test_phase57e_async_analysis_error_clears_stale_state_and_disables_repair(
    qtbot, tmp_csv_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BUG-57-03: Failed scan or candidate analysis clears stale state and disables Repair."""
    from csv_editor.ui.dialogs import mojibake_repair as mr_mod

    csv_path = tmp_csv_dir / "phase57e_err.csv"
    csv_path.write_text("a;b\nMÃ¼ller;StraÃŸe\nKÃ¶ln;BÃ¼ro\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp_57e_err") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        dlg = MojibakeRepairDialog(engine, snap.columns, initial_samples=None)
        qtbot.addWidget(dlg)

        # Initial async scan succeeds -> OK button enabled
        qtbot.waitUntil(lambda: dlg.candidate_list.count() >= 1, timeout=5000)
        assert dlg._ok_btn is not None and dlg._ok_btn.isEnabled()  # noqa: SLF001

        # 1. Fail on new column-scope scan -> stale candidates/preview cleared & OK disabled
        orig_scan = engine.sample_non_ascii_scan_multi

        def _failing_scan(*_args, **_kwargs):
            raise RuntimeError("simulated disk read error")

        monkeypatch.setattr(engine, "sample_non_ascii_scan_multi", _failing_scan)
        dlg.scope_selected_radio.setChecked(True)
        qtbot.waitUntil(lambda: dlg._has_analysis_error, timeout=5000)  # noqa: SLF001
        assert "simulated disk read error" in dlg.status_label.text()
        assert dlg.candidate_list.count() == 0
        assert dlg.preview_table.rowCount() == 0
        assert dlg._candidates == []  # noqa: SLF001
        assert not dlg._ok_btn.isEnabled()  # noqa: SLF001

        # Restore working scan and switch back to All -> recovers cleanly
        monkeypatch.setattr(engine, "sample_non_ascii_scan_multi", orig_scan)
        dlg.scope_all_radio.setChecked(True)
        qtbot.waitUntil(
            lambda: not dlg._has_analysis_error and dlg.candidate_list.count() >= 1,  # noqa: SLF001
            timeout=5000,
        )
        assert dlg._ok_btn.isEnabled()  # noqa: SLF001

        # 2. Fail on preset re-analysis -> stale candidates cleared & OK disabled
        def _failing_detect(*_args, **_kwargs):
            raise RuntimeError("simulated detector error")

        monkeypatch.setattr(mr_mod, "detect_mojibake_candidates", _failing_detect)
        fr_idx = dlg.preset_combo.findData("fr")
        dlg.preset_combo.setCurrentIndex(fr_idx)
        qtbot.waitUntil(lambda: dlg._has_analysis_error, timeout=5000)  # noqa: SLF001
        assert "simulated detector error" in dlg.status_label.text()
        assert dlg.candidate_list.count() == 0
        assert dlg.preview_table.rowCount() == 0
        assert not dlg._ok_btn.isEnabled()  # noqa: SLF001

        dlg.close()
        QThreadPool.globalInstance().waitForDone(2000)





