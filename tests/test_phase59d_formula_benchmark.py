"""Phase 59d smoke test: verify the reproducible formula benchmark suite & invariants."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import benchmark_formulas_59d as b59d  # noqa: E402


def test_benchmark_formulas_59d_quick_smoke_and_invariants(tmp_path: Path) -> None:
    """Quick 2,000-row benchmark run exercises all 6 workloads, 0 widening & clean cancel."""
    json_out = tmp_path / "bench_quick.json"
    md_out = tmp_path / "bench_quick.md"
    rc = b59d.main(["--quick", "--json-out", str(json_out), "--md-out", str(md_out)])
    assert rc == 0
    assert json_out.is_file()
    assert md_out.is_file()

    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(report["cells"]) == 1
    cell = report["cells"][0]
    assert cell["rows"] == 2_000
    assert cell["profile"] == "eco"

    workloads = {w["workload"]: w for w in cell["workloads"]}
    assert set(workloads.keys()) == {
        "1_numeric_mul",
        "2_string_num_parse",
        "3a_date_year",
        "3b_date_eq_const",
        "4a_err_null_b0",
        "4b_err_code_b0",
        "4c_int_float_mix",
        "5a_countif_low",
        "5b_exists_low",
        "5c_countif_high_ooc",
        "5d_exists_high_ooc",
    }
    for name, w in workloads.items():
        assert w["vectorized"] is True, f"{name} fell back to scalar!"
        assert w["sidecar_writers"] == 1, f"{name} triggered late sidecar widening!"
        assert w["cold_s"] >= 0.0
        assert w["warm_median_s"] >= 0.0
        assert w["peak_rss_mb"] > 0.0

    # Batch-0 division by zero must record 100% errors on 2,000 rows (< 65,536)
    assert workloads["4a_err_null_b0"]["error_count"] == 2_000
    assert workloads["4b_err_code_b0"]["error_count"] == 2_000

    # Cancellation tests must leak zero scratch files
    assert len(cell["cancellations"]) == 2
    for c in cell["cancellations"]:
        assert c["leaked_scratch_files"] == 0

    md_text = md_out.read_text(encoding="utf-8")
    assert "Phase 59d" in md_text
    assert "5c_countif_high_ooc" in md_text


def test_canonical_match_key_fast_path_exact_parity() -> None:
    """`_eval_canonical_match_key_series` matches `build_canonical_match_key_expr` bit-for-bit."""
    import polars as pl

    from csv_editor.engine import _formula_agg as fa

    test_batches = [
        # Pure alphanumeric IDs (triggers fast-path)
        pl.Series("v", ["ID_0001", "LO_042", "Alice", "", None, "SKU-99A"], dtype=pl.String),
        # Mixed numeric + German decimals + NBSP + booleans + text (triggers full parser)
        pl.Series(
            "v",
            [
                "42",
                "42,0",
                "1.234,56",
                "\u00a010",
                "-0.0",
                "TRUE",
                "wahr",
                "FALSE",
                "Falsch",
                "ID_0001",
                "",
                None,
            ],
            dtype=pl.String,
        ),
        # Pure typed numerics and booleans
        pl.Series("v", [0, 1, -5, None], dtype=pl.Int64),
        pl.Series("v", [True, False, None], dtype=pl.Boolean),
    ]

    for s in test_batches:
        expected = (
            pl.DataFrame({"v": s})
            .select(
                fa.build_canonical_match_key_expr(
                    pl.col("v"), fa._col_kind_from_dtype(s.dtype)
                ).alias("k")
            )["k"]
            .to_list()
        )
        actual = fa._eval_canonical_match_key_series(s, "any").to_list()
        assert actual == expected

