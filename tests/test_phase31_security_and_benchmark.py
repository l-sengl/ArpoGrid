"""Phase 31 tests: Benchmark suite, continuous Peak-RSS sampler, Python & recipe security."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
from PySide6.QtCore import Qt, QThreadPool

from csv_editor import i18n
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.formulas import SAFE_PYTHON_BUILTINS, _eval_python_batch
from csv_editor.engine.recipe import (
    Recipe,
    RecipeCodeNotAllowedError,
    RecipeRunner,
    RecipeStep,
)
from csv_editor.engine.types import CsvImportConfig
from csv_editor.main import main as cli_main
from csv_editor.ui.dialogs.recipe_panel import RecipeCodeWarningDialog, RecipePanelDialog
from csv_editor.ui.main_window import MainWindow

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import benchmark_suite  # noqa: E402
from benchmark_suite import PeakRssSampler  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Python & Polars Expression Security Hardening
# ---------------------------------------------------------------------------


def test_safe_python_builtins_whitelist_blocks_dangerous_symbols() -> None:
    """SAFE_PYTHON_BUILTINS must exclude I/O, import, reflection, and code-exec builtins."""
    forbidden = {
        "__import__",
        "open",
        "eval",
        "exec",
        "compile",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "object",
        "input",
        "breakpoint",
    }
    assert forbidden.isdisjoint(SAFE_PYTHON_BUILTINS.keys())

    # Must be immutable so evaluated expressions cannot mutate global builtins
    with pytest.raises(TypeError):
        SAFE_PYTHON_BUILTINS["evil"] = 1  # type: ignore[index]


def test_eval_python_batch_blocks_dangerous_builtins_even_when_precompiled(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Direct `_eval_python_batch` calls cannot execute `__import__`, `open`, `eval`, `exec`."""
    csv_path = tmp_csv_dir / "sec.csv"
    csv_path.write_text("name;price\n  alice  ;12.5\n  bob  ;40.0\n", encoding="utf-8")
    pwn_marker = tmp_path / "should_not_exist.txt"

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        col_data = {
            snap.columns[0].col_id: ["  alice  ", "  bob  "],
            snap.columns[1].col_id: [12.5, 40.0],
        }

        dangerous_exprs = [
            f"__import__('pathlib').Path({str(pwn_marker)!r}).write_text('pwned')",
            f"open({str(pwn_marker)!r}, 'w').write('pwned')",
            "eval('1 + 1')",
            "exec('x = 1')",
            "compile('1', '<x>', 'eval')",
            "getattr(math, '__name__')",
            "globals()",
            "locals()",
        ]
        for expr in dangerous_exprs:
            code_obj = compile(expr, "<direct_test>", "eval")
            out = _eval_python_batch(
                code_obj,
                snap.columns,
                col_data,
                source_col_id=snap.columns[0].col_id,
                row_count=2,
            )
            assert out == ["#FEHLER", "#FEHLER"], f"Expression was not blocked: {expr}"
            assert not pwn_marker.exists(), f"Side effect occurred for: {expr}"


def test_python_and_polars_expressions_reject_blocked_symbols_and_allow_data_ops(
    tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Preview/apply rejects blocked builtins & dunder escapes, allows safe data expressions."""
    csv_path = tmp_csv_dir / "data_expr.csv"
    csv_path.write_text(
        "text;price\n  hello   world  ;10.6\n  foo  bar  ;25.3\n",
        encoding="utf-8",
    )

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        c_text = snap.columns[0].col_id

        # Blocked expressions fail fast with ValueError in preview & apply
        for blocked in (
            "__import__('os').getcwd()",
            "open('foo.txt')",
            "eval('2+2')",
            "exec('pass')",
            "compile('1', 'x', 'eval')",
            "getattr(str, 'upper')",
            "().__class__.__bases__[0].__subclasses__()",
            "globals()",
            "locals()",
        ):
            with pytest.raises(ValueError):
                engine.preview_expression(blocked, mode="python")
            with pytest.raises(ValueError):
                engine.apply_expression_column(
                    target_col_name="bad",
                    overwrite_col_id=None,
                    expr_text=blocked,
                    mode="python",
                )

        # Dunder escape in Polars mode is also rejected
        with pytest.raises(ValueError):
            engine.preview_expression("().__class__.__bases__", mode="polars")

        # Legitimate data expressions continue to work seamlessly
        prev_strip = engine.preview_expression("val.strip()", mode="python", source_col_id=c_text)
        assert [after for _, after in prev_strip] == ["hello   world", "foo  bar"]

        prev_round = engine.preview_expression("round(B * 1.19, 2)", mode="python")
        assert [after for _, after in prev_round] == [12.61, 30.11]

        prev_re = engine.preview_expression(
            "re.sub(r'\\s+', '_', val.strip())", mode="python", source_col_id=c_text
        )
        assert [after for _, after in prev_re] == ["hello_world", "foo_bar"]

        prev_math = engine.preview_expression("math.floor(B)", mode="python")
        assert [after for _, after in prev_math] == [10, 25]

        prev_dt = engine.preview_expression(
            "datetime.date(2025, 3, 15).isoformat()", mode="python"
        )
        assert [after for _, after in prev_dt] == ["2025-03-15", "2025-03-15"]

        snap_out = engine.apply_expression_column(
            target_col_name="clean_price",
            overwrite_col_id=None,
            expr_text="round(B * 1.19, 2)",
            mode="python",
        )
        new_cid = snap_out.columns[-1].col_id
        assert engine.fetch_page(0, 2, [new_cid])[new_cid] == pytest.approx([12.61, 30.11])


# ---------------------------------------------------------------------------
# 2. Recipe Code Detection, RecipeRunner & Headless CLI `--allow-code`
# ---------------------------------------------------------------------------


def _make_code_recipe() -> Recipe:
    return Recipe(
        name="Python Transform Recipe",
        import_config={"delimiter": ";", "encoding": "utf-8", "all_as_text": False},
        steps=(
            RecipeStep(
                kind="trim",
                params={"cols": ["name"], "mode": "trim"},
                label="Trim name",
                enabled=True,
            ),
            RecipeStep(
                kind="expression_column",
                params={
                    "target_col_name": "brutto",
                    "overwrite_col": None,
                    "expr_text": "round(B * 1.19, 2)",
                    "mode": "python",
                    "only_visible": False,
                },
                label='Column "brutto" (python): round(B * 1.19, 2)',
                enabled=True,
            ),
            RecipeStep(
                kind="expression_column",
                params={
                    "target_col_name": "double_price",
                    "overwrite_col": None,
                    "expr_text": 'c("price") * 2',
                    "mode": "polars",
                    "only_visible": False,
                },
                label='Column "double_price" (polars): c("price") * 2',
                enabled=True,
            ),
        ),
        export_config={"delimiter": ";", "encoding": "utf-8", "line_terminator": "\n"},
    )


def _make_calc_only_recipe() -> Recipe:
    return Recipe(
        name="Pure Calc Recipe",
        import_config={"delimiter": ";", "encoding": "utf-8", "all_as_text": False},
        steps=(
            RecipeStep(
                kind="formula_column",
                params={
                    "target_col_name": "brutto",
                    "overwrite_col": None,
                    "expr_text": "=RUNDEN(B1*1.19; 2)",
                    "mode": "calc",
                    "only_visible": False,
                },
                label='Formula "brutto": =RUNDEN(B1*1.19; 2)',
                enabled=True,
            ),
        ),
        export_config={"delimiter": ";", "encoding": "utf-8", "line_terminator": "\n"},
    )


def test_recipe_code_detection_and_runner_guard(tmp_csv_dir: Path, tmp_path: Path) -> None:
    """Recipe.code_steps/contains_code_steps accurately detect python/polars steps only."""
    calc_recipe = _make_calc_only_recipe()
    assert not calc_recipe.contains_code_steps()
    assert calc_recipe.code_steps() == ()

    code_recipe = _make_code_recipe()
    assert code_recipe.contains_code_steps()
    assert len(code_recipe.code_steps()) == 2
    preview = code_recipe.format_code_steps_preview()
    assert "round(B * 1.19, 2)" in preview
    assert 'c("price") * 2' in preview
    assert "PYTHON" in preview
    assert "POLARS" in preview

    # Disabling code steps clears active code detection
    disabled_recipe = Recipe(
        name=code_recipe.name,
        import_config=code_recipe.import_config,
        steps=tuple(
            RecipeStep(s.kind, s.params, s.label, enabled=(not s.is_code_step()))
            for s in code_recipe.steps
        ),
        export_config=code_recipe.export_config,
    )
    assert not disabled_recipe.contains_code_steps()
    assert disabled_recipe.contains_code_steps(include_disabled=True)

    csv_in = tmp_csv_dir / "in.csv"
    csv_in.write_text("name;price\n  Alice  ;100\n  Bob  ;50\n", encoding="utf-8")
    out_blocked = tmp_path / "blocked.csv"
    out_allowed = tmp_path / "allowed.csv"

    # RecipeRunner blocks code recipes by default
    with pytest.raises(RecipeCodeNotAllowedError):
        RecipeRunner.run(code_recipe, csv_in, out_blocked, temp_root=tmp_path / "t1")
    assert not out_blocked.exists()

    # With allow_code=True it succeeds
    RecipeRunner.run(
        code_recipe, csv_in, out_allowed, temp_root=tmp_path / "t2", allow_code=True
    )
    assert out_allowed.read_text(encoding="utf-8").splitlines() == [
        "name;price;brutto;double_price",
        "Alice;100;119.0;200",
        "Bob;50;59.5;100",
    ]


def test_headless_cli_requires_allow_code_flag_for_code_recipes(
    tmp_csv_dir: Path, tmp_path: Path, capsys
) -> None:
    """`csv-editor run` refuses python/polars recipes without `--allow-code`, allows pure calc."""
    csv_in = tmp_csv_dir / "cli_in.csv"
    csv_in.write_text("name;price\n  Alice  ;100\n  Bob  ;50\n", encoding="utf-8")

    code_recipe_path = tmp_path / "with_code.csvrecipe.json"
    _make_code_recipe().save(code_recipe_path)

    calc_recipe_path = tmp_path / "calc_only.csvrecipe.json"
    _make_calc_only_recipe().save(calc_recipe_path)

    # 1. Code recipe without --allow-code -> refused (exit != 0) with expression preview
    out_denied = tmp_path / "denied.csv"
    rc_denied = cli_main(
        ["run", str(code_recipe_path), "--input", str(csv_in), "--output", str(out_denied)]
    )
    captured = capsys.readouterr()
    assert rc_denied != 0
    assert not out_denied.exists()
    assert "--allow-code" in captured.err
    assert "round(B * 1.19, 2)" in captured.err

    # 2. Code recipe WITH --allow-code -> succeeds
    out_ok = tmp_path / "ok.csv"
    rc_ok = cli_main(
        [
            "run",
            str(code_recipe_path),
            "--input",
            str(csv_in),
            "--output",
            str(out_ok),
            "--allow-code",
        ]
    )
    assert rc_ok == 0
    assert out_ok.read_text(encoding="utf-8").splitlines() == [
        "name;price;brutto;double_price",
        "Alice;100;119.0;200",
        "Bob;50;59.5;100",
    ]

    # 3. Pure Calc recipe runs WITHOUT --allow-code
    out_calc = tmp_path / "calc.csv"
    rc_calc = cli_main(
        ["run", str(calc_recipe_path), "--input", str(csv_in), "--output", str(out_calc)]
    )
    assert rc_calc == 0
    assert out_calc.exists()

    # 4. Subprocess check: `--allow-code` never imports PySide6
    sub_out = tmp_path / "sub_ok.csv"
    code = (
        "import sys; "
        "from csv_editor.main import main; "
        f"rc = main(['run', {str(code_recipe_path)!r}, '--input', {str(csv_in)!r}, "
        f"'--output', {str(sub_out)!r}, '--allow-code']); "
        "assert rc == 0, f'exit code {rc}'; "
        "assert not any(m.startswith('PySide6') for m in sys.modules)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 3. GUI Warning Dialog & RecipePanel Integration
# ---------------------------------------------------------------------------


def test_gui_recipe_code_warning_dialog_and_main_window_gate(
    qtbot, tmp_csv_dir: Path, tmp_path: Path, monkeypatch
) -> None:
    """GUI displays code warning banner + confirmation dialog with plaintext code preview."""
    code_recipe = _make_code_recipe()
    calc_recipe = _make_calc_only_recipe()

    # 1. Warning dialog displays all code expressions & defaults to Cancel (DE + EN)
    prev_lang = i18n.get_language()
    try:
        for lang in ("de", "en"):
            i18n.set_language(lang)
            warn_dlg = RecipeCodeWarningDialog(code_recipe)
            qtbot.addWidget(warn_dlg)
            preview_txt = warn_dlg.code_preview.toPlainText()
            assert "round(B * 1.19, 2)" in preview_txt
            assert 'c("price") * 2' in preview_txt
            assert warn_dlg.btn_cancel.isDefault() is True
            warn_dlg.close()
    finally:
        i18n.set_language(prev_lang)

    # 2. RecipePanelDialog shows warning banner & `--allow-code` dynamically based on enabled steps
    panel = RecipePanelDialog(code_recipe)
    qtbot.addWidget(panel)
    panel.show()
    assert panel.code_warning_label.isVisible()
    assert "--allow-code" in panel.cli_edit.text()

    # Uncheck both code steps (rows 1 and 2) -> warning hides and `--allow-code` disappears
    panel.step_list.item(1).setCheckState(Qt.CheckState.Unchecked)
    panel.step_list.item(2).setCheckState(Qt.CheckState.Unchecked)
    assert not panel.code_warning_label.isVisible()
    assert "--allow-code" not in panel.cli_edit.text()
    panel.close()

    # 3. MainWindow.execute_recipe_async enforces confirmation for code recipes
    csv_in = tmp_csv_dir / "gui_in.csv"
    csv_in.write_text("name;price\n  Alice  ;100\n", encoding="utf-8")

    with CsvEngine(temp_root=tmp_path / "temp") as engine:
        win = MainWindow(engine=engine)
        qtbot.addWidget(win)
        monkeypatch.setattr(
            "csv_editor.ui.main_window.QMessageBox.information",
            lambda *args, **kwargs: None,
        )

        # Case A: User cancels warning -> recipe NOT executed
        prompted: list[str] = []

        def _reject(recipe: Recipe) -> bool:
            prompted.append(recipe.name)
            return False

        monkeypatch.setattr(win, "_confirm_recipe_code_execution", _reject)
        out_rejected = tmp_path / "gui_rejected.csv"
        win.execute_recipe_async(code_recipe, csv_in, out_rejected)
        QThreadPool.globalInstance().waitForDone(3000)
        assert prompted == [code_recipe.name]
        assert not out_rejected.exists()

        # Case B: User approves warning -> recipe executes and writes expected output
        monkeypatch.setattr(win, "_confirm_recipe_code_execution", lambda _r: True)
        out_approved = tmp_path / "gui_approved.csv"
        win.execute_recipe_async(code_recipe, csv_in, out_approved)
        qtbot.waitUntil(lambda: out_approved.exists(), timeout=5000)
        QThreadPool.globalInstance().waitForDone(3000)
        assert out_approved.read_text(encoding="utf-8").splitlines() == [
            "name;price;brutto;double_price",
            "Alice;100;119.0;200",
        ]

        # Case C: Pure Calc recipe does NOT trigger security prompt
        prompted_calc: list[str] = []
        monkeypatch.setattr(
            win,
            "_confirm_recipe_code_execution",
            lambda r: prompted_calc.append(r.name) or False,
        )
        out_calc = tmp_path / "gui_calc.csv"
        win.execute_recipe_async(calc_recipe, csv_in, out_calc)
        qtbot.waitUntil(lambda: out_calc.exists(), timeout=5000)
        QThreadPool.globalInstance().waitForDone(3000)
        assert prompted_calc == []

        win.close()
        QThreadPool.globalInstance().waitForDone(3000)


# ---------------------------------------------------------------------------
# 4. Continuous PeakRssSampler & Benchmark Suite Smoke Tests
# ---------------------------------------------------------------------------


def test_peak_rss_sampler_captures_transient_allocation() -> None:
    """PeakRssSampler captures in-flight memory spikes that are freed before exit."""
    with PeakRssSampler(interval_s=0.01) as sampler:
        buf = bytearray(24 * 1024 * 1024)
        # Touch pages so the OS actually commits RSS
        for i in range(0, len(buf), 4096):
            buf[i] = 1
        time.sleep(0.05)
        del buf

    assert sampler.samples_count >= 3
    assert sampler.peak_rss_bytes >= sampler.start_rss_bytes
    assert sampler.peak_rss_mb > 0


def test_benchmark_suite_cli_json_and_compare_smoke(tmp_path: Path, capsys) -> None:
    """Smoke-test tools/benchmark_suite.py across all 8 operations, JSON export, and `--compare`."""
    json_eco = tmp_path / "base_eco.json"
    json_auto = tmp_path / "curr_auto.json"

    rc1 = benchmark_suite.main(
        ["--rows", "2000", "--profile", "eco", "--json-out", str(json_eco)]
    )
    out1 = capsys.readouterr().out
    assert rc1 == 0
    assert json_eco.is_file()
    assert "| Operation |" in out1

    report1 = json.loads(json_eco.read_text(encoding="utf-8"))
    op_names = [op["name"] for op in report1["operations"]]
    expected_ops = [
        "import",
        "viewport_fetch",
        "filter",
        "sort_single",
        "sort_multi_text",
        "deduplicate",
        "text_to_columns",
        "formula_autofill",
        "export",
    ]
    assert op_names == expected_ops
    assert report1["summary"]["overall_peak_rss_mb"] > 0

    ops_by_name = {op["name"]: op for op in report1["operations"]}
    assert ops_by_name["import"]["throughput_mb_s"] > 0
    assert ops_by_name["export"]["throughput_mb_s"] > 0
    assert ops_by_name["viewport_fetch"]["details"]["pages_fetched"] > 0
    assert "p50_ms" in ops_by_name["viewport_fetch"]["details"]
    assert "p95_ms" in ops_by_name["viewport_fetch"]["details"]

    # Second run (auto profile) + --compare mode
    rc2 = benchmark_suite.main(
        [
            "--rows",
            "2000",
            "--profile",
            "auto",
            "--dataset",
            "torture",
            "--json-out",
            str(json_auto),
        ]
    )
    capsys.readouterr()
    assert rc2 == 0
    assert json_auto.is_file()

    rc_cmp = benchmark_suite.main(["--compare", str(json_eco), str(json_auto)])
    cmp_out = capsys.readouterr().out
    assert rc_cmp == 0
    assert "PolarsGrid Benchmark Comparison" in cmp_out
    for name in expected_ops:
        assert f"`{name}`" in cmp_out
