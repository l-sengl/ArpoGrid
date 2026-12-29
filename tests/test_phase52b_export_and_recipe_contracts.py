"""Tests for Phase 52b: Export, UserConfig, Recipe, DateOrderMode & physical-ID contracts."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from csv_editor.engine import _columns, dates, exporter
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.recipe import Recipe, RecipeRunner, RecipeStep
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    CsvExportConfig,
    CsvImportConfig,
    FilterCondition,
)
from csv_editor.engine.user_config import UserConfig

# ---------------------------------------------------------------------------
# 1. Empty quote_char="" with header export & strict delimiter/quote validation
# ---------------------------------------------------------------------------


def test_export_quote_char_empty_with_header_succeeds_without_type_error(tmp_path: Path) -> None:
    src = tmp_path / "in.csv"
    src.write_text("col_a;col_b\n1;hello\n2;world\n", encoding="utf-8")

    # Reproduces UserConfig.from_dict setting export_quote_char="" when delimiter=='"'
    ucfg = UserConfig.from_dict({"export_delimiter": '"', "export_quote_char": '"'})
    assert ucfg.export_quote_char == ""

    with CsvEngine(temp_root=tmp_path / "t") as eng:
        eng.load_csv(CsvImportConfig(path=src, delimiter=";", all_as_text=True))

        out_from_ucfg = tmp_path / "out_ucfg.csv"
        eng.export_csv(ucfg.to_export_config(out_from_ucfg))
        assert out_from_ucfg.read_text(encoding="utf-8").splitlines() == [
            'col_a"col_b',
            '1"hello',
            '2"world',
        ]

        out_plain = tmp_path / "out_empty_quote.csv"
        eng.export_csv(
            CsvExportConfig(
                path=out_plain,
                delimiter=",",
                quote_char="",
                line_terminator="\n",
                include_header=True,
            )
        )
        assert out_plain.read_text(encoding="utf-8") == "col_a,col_b\n1,hello\n2,world\n"


@pytest.mark.parametrize(
    ("delimiter", "quote_char"),
    [
        (",", ","),
        (";", ";"),
        (";;", '"'),
        ("", '"'),
        ("\n", '"'),
        ("\r", '"'),
        (",", "\n"),
        (",", "\r"),
        (",", '""'),
    ],
)
def test_invalid_delimiter_and_quote_char_rejected_in_exporter_and_recipe(
    tmp_path: Path, delimiter: str, quote_char: str
) -> None:
    src = tmp_path / "in.csv"
    src.write_text("a;b\n1;2\n", encoding="utf-8")
    out = tmp_path / "should_not_exist.csv"

    cfg = CsvExportConfig(path=out, delimiter=delimiter, quote_char=quote_char)
    assert exporter._can_use_polars_csv_fast_path(cfg, num_cols=2) is False  # noqa: SLF001

    with CsvEngine(temp_root=tmp_path / "t") as eng:
        eng.load_csv(CsvImportConfig(path=src, delimiter=";", all_as_text=True))
        with pytest.raises(ValueError):
            eng.export_csv(cfg)
    assert not out.exists()

    rec_exp = Recipe(
        name="bad_exp",
        import_config={"delimiter": ";", "quote_char": '"'},
        export_config={"delimiter": delimiter, "quote_char": quote_char},
        steps=[],
    )
    with pytest.raises(ValueError):
        rec_exp.validate()

    rec_imp = Recipe(
        name="bad_imp",
        import_config={"delimiter": delimiter, "quote_char": quote_char},
        export_config={"delimiter": ";", "quote_char": '"'},
        steps=[],
    )
    with pytest.raises(ValueError):
        rec_imp.validate()


def test_recipe_validate_rejects_inherited_export_delimiter_equal_to_quote_char() -> None:
    # export_config omits delimiter -> inherits import_config.delimiter ('"') == export quote_char
    rec = Recipe(
        name="inherited_conflict",
        import_config={"delimiter": '"', "quote_char": ""},
        export_config={"quote_char": '"'},
        steps=[],
    )
    with pytest.raises(ValueError):
        rec.validate()


# ---------------------------------------------------------------------------
# 2. serialize_export_config preserves sanitize_formulas & strict_encoding
# ---------------------------------------------------------------------------


def test_serialize_export_config_roundtrips_sanitize_formulas_and_strict_encoding(
    tmp_path: Path,
) -> None:
    cfg = CsvExportConfig(
        path=tmp_path / "x.csv",
        encoding="cp1252",
        delimiter=";",
        quote_char='"',
        line_terminator="\n",
        include_header=True,
        strict_encoding=False,
        sanitize_formulas=True,
    )
    serialized = _columns.serialize_export_config(cfg, only_visible=True)
    assert serialized["sanitize_formulas"] is True
    assert serialized["strict_encoding"] is False
    assert serialized["only_visible"] is True

    # Full engine -> recipe JSON -> RecipeRunner roundtrip
    src = tmp_path / "formulas.csv"
    src.write_text("item;note\n=SUM(A1:A2);ok\nnormal;€😀\n", encoding="utf-8")
    exp1 = tmp_path / "exp1.csv"
    exp2 = tmp_path / "exp2.csv"

    with CsvEngine(temp_root=tmp_path / "t_rec") as eng:
        eng.load_csv(CsvImportConfig(path=src, delimiter=";", all_as_text=True))
        eng.export_csv(
            CsvExportConfig(
                path=exp1,
                encoding="cp1252",
                delimiter=";",
                quote_char='"',
                line_terminator="\n",
                include_header=True,
                strict_encoding=False,
                sanitize_formulas=True,
            )
        )
        recipe = Recipe.from_json(eng.get_active_recipe("ExportFlags").to_json())

    assert recipe.export_config["sanitize_formulas"] is True
    assert recipe.export_config["strict_encoding"] is False

    RecipeRunner.run(recipe, src, exp2, temp_root=tmp_path / "t_run")
    lines = exp2.read_text(encoding="cp1252").splitlines()
    assert lines[0] == "item;note"
    assert lines[1] == "'=SUM(A1:A2);ok"
    assert lines[2] == "normal;€?"


# ---------------------------------------------------------------------------
# 3. paste_tsv_block_op header_renames -> valid rename_column step
# ---------------------------------------------------------------------------


def test_paste_tsv_block_with_header_renames_records_valid_recipe(tmp_path: Path) -> None:
    src = tmp_path / "paste.csv"
    src.write_text("c1;c2\n1;2\n3;4\n", encoding="utf-8")
    out = tmp_path / "paste_out.csv"

    with CsvEngine(temp_root=tmp_path / "t_paste") as eng:
        eng.load_csv(CsvImportConfig(path=src, delimiter=";", all_as_text=True))
        eng.paste_tsv_block(
            0,
            0,
            "10\t20",
            header_renames={0: "First", 1: "Second"},
        )
        recipe = eng.get_active_recipe("PasteHeaderRename")

    rename_steps = [s for s in recipe.steps if s.kind == "rename_column"]
    assert len(rename_steps) == 2
    assert rename_steps[0].params == {"old_name": "c1", "new_name": "First"}
    assert rename_steps[1].params == {"old_name": "c2", "new_name": "Second"}
    recipe.validate()

    RecipeRunner.run(recipe, src, out, temp_root=tmp_path / "t_replay")
    assert out.read_text(encoding="utf-8").splitlines()[0] == "First;Second"


# ---------------------------------------------------------------------------
# 4. Recipe validation edge cases & mojibake_repair with cols=[]
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["deduplicate", "drop_column", "reorder_columns", "trim"])
def test_recipe_validate_rejects_cols_none_for_list_steps(kind: str) -> None:
    rec = Recipe(
        name="cols_none",
        import_config={},
        export_config={},
        steps=[RecipeStep(kind=kind, params={"cols": None}, label=kind)],  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError):
        rec.validate()


def test_mojibake_repair_with_empty_cols_changes_zero_columns(tmp_path: Path) -> None:
    src = tmp_path / "moji.csv"
    # Classic UTF-8-decoded-as-cp1252 mojibake: "MÃ¼nchen"
    src.write_text("city;country\nMÃ¼nchen;DE\n", encoding="utf-8")
    out = tmp_path / "moji_out.csv"

    rec = Recipe(
        name="moji_empty_cols",
        import_config={"delimiter": ";", "encoding": "utf-8", "all_as_text": True},
        export_config={"delimiter": ";", "encoding": "utf-8", "line_terminator": "\n"},
        steps=[
            RecipeStep(
                kind="mojibake_repair",
                params={"cols": [], "encode_as": "cp1252", "decode_as": "utf-8"},
                label="repair none",
            )
        ],
    )
    rec.validate()
    RecipeRunner.run(rec, src, out, temp_root=tmp_path / "t_moji")
    assert out.read_text(encoding="utf-8").splitlines() == ["city;country", "MÃ¼nchen;DE"]


@pytest.mark.parametrize(
    "bad_param",
    [
        {"source_start": -1},
        {"source_stop": -1},
        {"target_start": -1},
        {"target_stop": -5},
    ],
)
def test_recipe_validate_rejects_negative_auto_fill_indices(bad_param: dict[str, int]) -> None:
    params: dict[str, Any] = {
        "cols": ["a"],
        "source_start": 0,
        "source_stop": 1,
        "target_start": 1,
        "target_stop": 5,
    }
    params.update(bad_param)
    rec = Recipe(
        name="neg_autofill",
        import_config={},
        export_config={},
        steps=[RecipeStep(kind="auto_fill", params=params, label="fill")],
    )
    with pytest.raises(ValueError):
        rec.validate()


@pytest.mark.parametrize("op", ["in_set", "not_in_set"])
@pytest.mark.parametrize("bad_val", [[{"k": 1}], [[1, 2]]])
def test_recipe_validate_rejects_unhashable_set_filter_values(
    op: str, bad_val: list[Any]
) -> None:
    rec = Recipe(
        name="unhashable_set",
        import_config={},
        export_config={},
        steps=[
            RecipeStep(
                kind="filter",
                params={"filters": [{"col": "a", "op": op, "value": bad_val}]},
                label="f",
            )
        ],
    )
    with pytest.raises(ValueError):
        rec.validate()


def test_build_filter_sort_recipe_steps_handles_none_in_set_filters(tmp_path: Path) -> None:
    src = tmp_path / "f.csv"
    src.write_text("a;b\n1;x\n", encoding="utf-8")
    with CsvEngine(temp_root=tmp_path / "t_flt") as eng:
        snap = eng.load_csv(CsvImportConfig(path=src, delimiter=";", all_as_text=True))
        cid = snap.columns[0].col_id
        steps = _columns.build_filter_sort_recipe_steps(
            snap,
            filters=[
                FilterCondition(col_id=cid, op="in_set", value={None, "b", "a"}),
                FilterCondition(col_id=cid, op="not_in_set", value={None, 1, "z"}),
            ],
            sorts=[],
        )
    assert len(steps) == 1
    flt0, flt1 = steps[0].params["filters"]
    assert flt0["value"] == ["a", "b", None]
    assert set(flt1["value"]) == {None, 1, "z"}


@pytest.mark.parametrize("bad_key", ["²", "٣"])
def test_recipe_validate_rejects_unicode_digits_in_column_types(bad_key: str) -> None:
    rec = Recipe(
        name="unicode_digit",
        import_config={"column_types": {bad_key: "integer"}},
        export_config={},
        steps=[],
    )
    with pytest.raises(ValueError):
        rec.validate()


# ---------------------------------------------------------------------------
# 5. auto_mdy & auto_ymd date parsing + negative physical ID guard
# ---------------------------------------------------------------------------


def test_dates_build_parse_datetime_expr_and_adaptive_support_auto_mdy_and_auto_ymd() -> None:
    df = pl.DataFrame({"d": ["03/04/2026", "26-03-04", "2026-12-31", "31.12.2026"]})

    res_dmy = df.select(dates.build_parse_datetime_expr("d", "auto_dmy").alias("d"))["d"].to_list()
    res_mdy = df.select(dates.build_parse_datetime_expr("d", "auto_mdy").alias("d"))["d"].to_list()
    res_ymd = df.select(dates.build_parse_datetime_expr("d", "auto_ymd").alias("d"))["d"].to_list()

    # 03/04/2026: April 3 in auto_dmy, March 4 in auto_mdy
    assert res_dmy[0] == datetime(2026, 4, 3)
    assert res_mdy[0] == datetime(2026, 3, 4)

    # 26-03-04: 2004-03-26 in auto_dmy, 2026-03-04 in auto_ymd
    assert res_dmy[1] == datetime(2004, 3, 26)
    assert res_ymd[1] == datetime(2026, 3, 4)

    # 4-digit ISO and unambiguous DMY still parse cleanly in auto_ymd
    assert res_ymd[2] == datetime(2026, 12, 31)
    assert res_ymd[3] == datetime(2026, 12, 31)

    # Adaptive batch parser must match build_parse_datetime_expr
    assert (
        dates.parse_datetime_series_adaptive(df["d"], "auto_mdy").to_list() == res_mdy
    )
    assert (
        dates.parse_datetime_series_adaptive(df["d"], "auto_ymd").to_list() == res_ymd
    )


def test_read_columns_for_physical_ids_ignores_negative_ids(tmp_path: Path) -> None:
    src = tmp_path / "phys.csv"
    src.write_text("a\nr0\nr1\nr2\n", encoding="utf-8")

    with TempStore(temp_root=tmp_path / "t_phys") as store:
        from csv_editor.engine.importer import import_csv_to_ipc

        snap = import_csv_to_ipc(
            CsvImportConfig(path=src, delimiter=";", all_as_text=True),
            store,
        )
        cid = snap.columns[0].col_id

        # Contiguous negative range must NOT hit fast path and read the last batch
        assert exporter.read_columns_for_physical_ids(snap.columns, [-2, -1], store)[cid] == [
            None,
            None,
        ]
        # Mixed negative + valid ID must return None for negative and real value for 0
        assert exporter.read_columns_for_physical_ids(snap.columns, [-1, 0], store)[cid] == [
            None,
            "r0",
        ]
