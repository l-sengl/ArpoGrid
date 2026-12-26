"""Phase 49b tests: Text-to-Columns with cell-local Quotechar dropdown (\", ', None)."""

from __future__ import annotations

from pathlib import Path

import pytest

from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.operations import split_cell_text
from csv_editor.engine.recipe import Recipe, RecipeRunner, RecipeStep
from csv_editor.engine.types import BATCH_SIZE, CsvExportConfig, CsvImportConfig
from csv_editor.ui.dialogs.text_to_cols import TextToColumnsDialog

# ---------------------------------------------------------------------------
# 1. Pure Cell-Local Splitter Unit Tests
# ---------------------------------------------------------------------------


def test_split_cell_text_quotes_escaped_unclosed_and_newlines() -> None:
    # Double quotes protect delimiter; None ('') keeps raw split
    assert split_cell_text('"Meier, Hans",Berlin', ",", quote_char='"') == [
        "Meier, Hans",
        "Berlin",
    ]
    assert split_cell_text('"Meier, Hans",Berlin', ",", quote_char="") == [
        '"Meier',
        ' Hans"',
        "Berlin",
    ]

    # Single quotes + doubled single-quote escape
    assert split_cell_text("'Meier, Hans','O''Brien'", ",", quote_char="'") == [
        "Meier, Hans",
        "O'Brien",
    ]

    # Escaped double quotes inside quoted field & mid-text literal quote
    assert split_cell_text('"24"" Monitor",100', ",", quote_char='"') == [
        '24" Monitor',
        "100",
    ]
    assert split_cell_text('24" Monitor,100', ",", quote_char='"') == [
        '24" Monitor',
        "100",
    ]

    # Fault-tolerant unclosed quote (never crashes)
    assert split_cell_text('"unclosed,still,one', ",", quote_char='"') == [
        "unclosed,still,one"
    ]

    # Embedded newlines NEVER break into multiple records (Anti-LibreOffice principle)
    assert split_cell_text('"A,B\nC,D",E', ",", quote_char='"') == ["A,B\nC,D", "E"]
    assert split_cell_text('"A,B\r\nC,D",E', ",", quote_char='"') == ["A,B\r\nC,D", "E"]
    assert split_cell_text("A,B\nC,D", ",", quote_char='"') == ["A", "B\nC", "D"]

    # max_splits with single-quoted tail vs multi-field tail
    assert split_cell_text('"a,b","c,d"', ",", max_splits=1, quote_char='"') == [
        "a,b",
        "c,d",
    ]
    assert split_cell_text('"a,b","c,d","e,f"', ",", max_splits=1, quote_char='"') == [
        "a,b",
        '"c,d","e,f"',
    ]

    # trim_whitespace combined with quote_char
    assert split_cell_text(
        '  "  a, b  " , " c " ', ",", quote_char='"', trim_whitespace=True
    ) == ["a, b", "c"]

    # Invalid quote_char rejected
    with pytest.raises(ValueError):
        split_cell_text("a,b", ",", quote_char="`")


# ---------------------------------------------------------------------------
# 2. Engine Integration: Quotes, Newlines, Inserted Rows, Eco Batch Boundary
# ---------------------------------------------------------------------------


def test_engine_split_text_to_columns_quotes_newlines_inserted_and_undo(
    tmp_path: Path,
) -> None:
    # Semicolon CSV whose payload column contains comma-separated quoted strings + newlines
    csv_path = tmp_path / "payload.csv"
    csv_path.write_text(
        'id;payload\n'
        '1;"""Meier, Hans"",Berlin"\n'
        '2;"""A,B\nC,D"",E"\n'
        '3;"A,B\nC,D"\n'
        '4;"""24"""" Monitor"",100"\n'
        '5;"""unclosed,field"\n'
        '6;"plain,val"\n',
        encoding="utf-8",
        newline="\n",
    )

    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap0 = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        assert snap0.physical_row_count == 6
        c_payload = snap0.columns[1].col_id

        # Insert a synthetic row (INSERTED_ROW_BIT) with quoted comma content
        eng.insert_rows(6, 1)
        eng.set_cells([(6, c_payload, ' "Synth, Row" , " Tail " ')])
        assert eng.current_snapshot.visible_rows == 7

        # Split with quote_char='"' and trim_whitespace=True
        snap_q = eng.split_text_to_columns(
            c_payload,
            delimiter=",",
            max_splits=0,
            trim_whitespace=True,
            quote_char='"',
        )
        # physical_row_count MUST remain 6 (newlines never shift rows!)
        assert snap_q.physical_row_count == 6
        assert snap_q.visible_rows == 7
        # Row 3 ("A,B\nC,D") has 3 parts -> 3 split columns created
        assert [c.name for c in snap_q.columns] == [
            "id",
            "payload",
            "payload_1",
            "payload_2",
            "payload_3",
        ]

        page = eng.fetch_page(0, 10)
        p1 = page[snap_q.columns[2].col_id]
        p2 = page[snap_q.columns[3].col_id]
        p3 = page[snap_q.columns[4].col_id]

        assert (p1[0], p2[0], p3[0]) == ("Meier, Hans", "Berlin", None)
        assert (p1[1], p2[1], p3[1]) == ("A,B\nC,D", "E", None)
        assert (p1[2], p2[2], p3[2]) == ("A", "B\nC", "D")
        assert (p1[3], p2[3], p3[3]) == ('24" Monitor', "100", None)
        assert (p1[4], p2[4], p3[4]) == ("unclosed,field", None, None)
        assert (p1[5], p2[5], p3[5]) == ("plain", "val", None)
        assert (p1[6], p2[6], p3[6]) == ("Synth, Row", "Tail", None)

        # Undo restores 2 columns cleanly
        snap_undo = eng.undo()
        assert len(snap_undo.columns) == 2

        # With quote_char="" (None), row 0 splits into 3 columns as before
        snap_raw = eng.split_text_to_columns(
            c_payload, delimiter=",", max_splits=0, quote_char=""
        )
        page_raw = eng.fetch_page(0, 1)
        assert (
            page_raw[snap_raw.columns[2].col_id][0],
            page_raw[snap_raw.columns[3].col_id][0],
            page_raw[snap_raw.columns[4].col_id][0],
        ) == ('"Meier', ' Hans"', "Berlin")


def test_engine_split_text_to_columns_quotes_across_eco_batch_boundary(
    tmp_path: Path,
) -> None:
    """Crossing BATCH_SIZE (65,536) in eco mode mixes pure-Rust & quoted batches cleanly."""
    n_rows = BATCH_SIZE + 5
    csv_path = tmp_path / "batch_boundary.csv"
    with csv_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("raw\n")
        for i in range(n_rows):
            if i in (0, BATCH_SIZE - 1, BATCH_SIZE, n_rows - 1):
                fh.write(f'"L{i}, R{i}",END{i}\n')
            else:
                fh.write(f"a{i},b{i}\n")

    with CsvEngine(temp_root=tmp_path / "eco_tmp", memory_mode="eco") as eng:
        snap0 = eng.load_csv(
            CsvImportConfig(
                path=csv_path, delimiter=";", quote_char=None, all_as_text=True
            )
        )
        assert snap0.physical_row_count == n_rows
        snap1 = eng.split_text_to_columns(
            snap0.columns[0].col_id, delimiter=",", max_splits=0, quote_char='"'
        )
        assert snap1.physical_row_count == n_rows
        assert [c.name for c in snap1.columns] == ["raw", "raw_1", "raw_2"]
        c1, c2 = snap1.columns[1].col_id, snap1.columns[2].col_id

        head = eng.fetch_page(0, 2, col_ids=[c1, c2])
        assert (head[c1][0], head[c2][0]) == ("L0, R0", "END0")
        assert (head[c1][1], head[c2][1]) == ("a1", "b1")

        boundary = eng.fetch_page(BATCH_SIZE - 1, 3, col_ids=[c1, c2])
        assert (boundary[c1][0], boundary[c2][0]) == (
            f"L{BATCH_SIZE - 1}, R{BATCH_SIZE - 1}",
            f"END{BATCH_SIZE - 1}",
        )
        assert (boundary[c1][1], boundary[c2][1]) == (
            f"L{BATCH_SIZE}, R{BATCH_SIZE}",
            f"END{BATCH_SIZE}",
        )
        assert (boundary[c1][2], boundary[c2][2]) == (
            f"a{BATCH_SIZE + 1}",
            f"b{BATCH_SIZE + 1}",
        )


# ---------------------------------------------------------------------------
# 3. Recipe Roundtrip & Validation
# ---------------------------------------------------------------------------


def test_recipe_split_text_to_columns_quote_char_roundtrip_and_validation(
    tmp_path: Path,
) -> None:
    in1 = tmp_path / "in1.csv"
    in1.write_text('id;text\n1;\'Meier, Hans\',Berlin\n', encoding="utf-8", newline="\n")
    in2 = tmp_path / "in2.csv"
    in2.write_text("id;text\n2;'Schulz, Eva',Hamburg\n", encoding="utf-8", newline="\n")
    recipe_path = tmp_path / "split_quote.csvrecipe.json"
    out_path = tmp_path / "out.csv"

    with CsvEngine(temp_root=tmp_path / "tmp1") as eng:
        snap = eng.load_csv(CsvImportConfig(path=in1, delimiter=";", all_as_text=True))
        eng.split_text_to_columns(
            snap.columns[1].col_id,
            delimiter=",",
            max_splits=0,
            trim_whitespace=False,
            quote_char="'",
        )
        eng.export_csv(
            CsvExportConfig(path=tmp_path / "out1.csv", delimiter=";", line_terminator="\n")
        )
        recipe = eng.get_active_recipe(name="Split-Quote")
        recipe.save(recipe_path)

    reloaded = Recipe.load(recipe_path)
    assert reloaded.steps[0].kind == "split_text_to_columns"
    assert reloaded.steps[0].params["quote_char"] == "'"

    RecipeRunner.run(
        reloaded,
        input_path=in2,
        output_path=out_path,
        temp_root=tmp_path / "tmp2",
    )
    assert out_path.read_text(encoding="utf-8").splitlines() == [
        "id;text;text_1;text_2",
        "2;'Schulz, Eva',Hamburg;Schulz, Eva;Hamburg",
    ]

    # Invalid quote_char rejected by Recipe.validate()
    bad = Recipe(
        name="bad_quote",
        steps=[
            RecipeStep(
                kind="split_text_to_columns",
                params={"col": "text", "delimiter": ",", "quote_char": "|"},
                label="bad_quote",
            )
        ],
    )
    with pytest.raises(ValueError):
        bad.validate()

    # Legacy recipe without quote_char key stays valid (defaults to "")
    legacy = Recipe(
        name="legacy",
        steps=[
            RecipeStep(
                kind="split_text_to_columns",
                params={"col": "text", "delimiter": ","},
                label="legacy",
            )
        ],
    )
    legacy.validate()


# ---------------------------------------------------------------------------
# 4. TextToColumnsDialog UI & 1:1 Engine Parity
# ---------------------------------------------------------------------------


def test_text_to_columns_dialog_quote_dropdown_and_preview_engine_parity(
    qtbot, tmp_path: Path
) -> None:
    csv_path = tmp_path / "dlg.csv"
    csv_path.write_text(
        'col\n'
        '"""Meier, Hans"",Berlin"\n'
        '"""24"""" Monitor"",100"\n'
        '"\'Schulz, Eva\',Hamburg"\n',
        encoding="utf-8",
        newline="\n",
    )
    with CsvEngine(temp_root=tmp_path / "tmp") as eng:
        snap = eng.load_csv(CsvImportConfig(path=csv_path, delimiter=";", all_as_text=True))
        dlg = TextToColumnsDialog(engine=eng, columns=snap.columns, initial_col_idx=0)
        qtbot.addWidget(dlg)

        # Default quote_char is "" (Keine) -> 3 columns on row 0
        assert dlg.quote_char() == ""
        assert dlg.preview_table.columnCount() == 3
        assert dlg.preview_table.item(0, 0).text() == '"Meier'

        # Switch quote_char to '"' -> rows 0 & 1 collapse to 2 parts (row 2 uses single quotes -> 3)
        dq_idx = dlg.quote_combo.findData('"')
        assert dq_idx >= 0
        dlg.quote_combo.setCurrentIndex(dq_idx)
        assert dlg.quote_char() == '"'
        assert dlg.preview_table.columnCount() == 3
        preview_grid = [
            [dlg.preview_table.item(r, c).text() for c in range(3)]
            for r in range(dlg.preview_table.rowCount())
        ]

        snap_eng = eng.split_text_to_columns(
            snap.columns[0].col_id,
            delimiter=",",
            max_splits=0,
            trim_whitespace=dlg.trim_whitespace(),
            quote_char=dlg.quote_char(),
        )
        page = eng.fetch_page(0, 3)
        c1, c2, c3 = (
            snap_eng.columns[1].col_id,
            snap_eng.columns[2].col_id,
            snap_eng.columns[3].col_id,
        )
        engine_grid = [
            [page[c1][r] or "", page[c2][r] or "", page[c3][r] or ""]
            for r in range(3)
        ]
        assert preview_grid == engine_grid
        assert engine_grid[0] == ["Meier, Hans", "Berlin", ""]
        assert engine_grid[1] == ['24" Monitor', "100", ""]

        # Switch quote_char to "'" -> row 2 splits into 2 clean parts
        sq_idx = dlg.quote_combo.findData("'")
        assert sq_idx >= 0
        dlg.quote_combo.setCurrentIndex(sq_idx)
        assert dlg.quote_char() == "'"
        assert dlg.preview_table.item(2, 0).text() == "Schulz, Eva"
        assert dlg.preview_table.item(2, 1).text() == "Hamburg"
