#!/usr/bin/env python3
"""Phase 59d Formula Benchmark Suite: 100k / 1M / 5M / 10M rows (`eco` & `auto`).

Measures latency (cold, warm median, warm worst-case), continuous 25 ms Peak-RSS,
and Temp-Disk (including sidecar writes & OOC scratch) across all 6 Phase 59d workloads:

  1. numeric_mul       : `=A1*1,19` (Int64 -> Float64 sidecar)
  2. string_num_parse  : `=B1*1,19` (German decimal String -> Float64 sidecar)
  3a. date_year        : `=YEAR(C1)` (mixed ISO/DMY String -> Int64 sidecar)
  3b. date_eq_const    : `=DATE(2024; 1; 1) = C1` (Phase 59a linear AST-staging)
  4a. err_null_b0      : `=A1 / D1` (`error_policy="null"`, 100% error Batch 0)
  4b. err_code_b0      : `=A1 / D1` (`error_policy="error_code"`, zero-copy merge)
  4c. int_float_mix    : `=WENN(A1 < 65536; 1; 1,5)` (Int64 Batch 0 -> Float64 Batch 1+)
  5a. countif_low      : `=ZÄHLENWENN($E:$E; E1)` (500 distinct keys, in-RAM)
  5b. exists_low       : `=WENN(ZÄHLENWENN($F:$F; E1) > 0; "Ja"; "Nein")`
  5c. countif_high_ooc : `=ZÄHLENWENN($G:$G; G1)` (high cardinality, O(N) OOC join)
  5d. exists_high_ooc  : `=WENN(ZÄHLENWENN($H:$H; G1) > 0; "Ja"; "Nein")`
  6.  cancel_token     : `CancelToken` abort latency & zero scratch leak check

Examples:
    python tools/benchmark_formulas_59d.py --quick
    python tools/benchmark_formulas_59d.py --rows 100000 1000000 5000000 10000000 \
        --profiles eco auto --json-out bench_59d.json --md-out bench_59d.md
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import psutil
import pyarrow as pa

_TOOLS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TOOLS_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_suite import PeakRssSampler  # noqa: E402
from csv_editor.engine.csv_engine import CsvEngine  # noqa: E402
from csv_editor.engine.types import (  # noqa: E402
    BATCH_SIZE,
    CancelToken,
    ColumnRef,
    ExpressionErrorPolicy,
    MemoryMode,
    OperationCancelledError,
    TableSnapshot,
)


@dataclass
class WorkloadResult:
    workload: str
    formula: str
    error_policy: str
    rows: int
    profile: str
    cold_s: float
    warm_median_s: float
    warm_worst_s: float
    throughput_mrows_s: float
    peak_rss_mb: float
    peak_temp_disk_mb: float
    vectorized: bool
    error_count: int
    sidecar_writers: int


@dataclass
class CancelResult:
    workload: str
    rows: int
    profile: str
    cancel_latency_ms: float
    leaked_scratch_files: int
    cancelled_cleanly: bool


def _build_synthetic_formula_engine(
    temp_root: Path,
    n_rows: int,
    profile: MemoryMode,
) -> tuple[CsvEngine, float]:
    """Create a synthetic 8-column Arrow IPC dataset strictly in 65,536-row batches."""
    t0 = time.perf_counter()
    engine = CsvEngine(temp_root=temp_root, memory_mode=profile)
    ts = engine._temp_store  # noqa: SLF001
    ipc_path = ts.next_path("bench59d_base", ".arrow")

    schema = pa.schema(
        [
            pa.field("c0", pa.int64()),
            pa.field("c1", pa.large_string()),
            pa.field("c2", pa.large_string()),
            pa.field("c3", pa.int64()),
            pa.field("c4", pa.large_string()),
            pa.field("c5", pa.large_string()),
            pa.field("c6", pa.large_string()),
            pa.field("c7", pa.large_string()),
        ]
    )

    num_str_pool = np.array(
        ["12,34", "105,75", "999,99", "0,50", "42,00", "1.234,56", "77,10", "5,25"],
        dtype=object,
    )
    date_pool = np.array(
        ["2024-01-01", "15.03.2024", "2024-06-30", "01.11.2023"],
        dtype=object,
    )
    lo_e_pool = np.array([f"LO_{i:04d}" for i in range(500)], dtype=object)
    lo_f_pool = np.array([f"LO_{(i % 250) * 2:04d}" for i in range(500)], dtype=object)

    hi_mod = max(10, n_rows // 2)
    hi_f_mod = max(5, n_rows // 4)

    with ts.create_writer(ipc_path, schema) as writer:
        pos = 0
        while pos < n_rows:
            take = min(BATCH_SIZE, n_rows - pos)
            idx = np.arange(pos, pos + take, dtype=np.int64)

            arr_a = pa.array(idx, type=pa.int64())
            arr_b = pa.array(num_str_pool[idx & 7], type=pa.large_string())
            arr_c = pa.array(date_pool[idx & 3], type=pa.large_string())

            # Batch 0 (rows < 65,536): 100% zeros (tests all-null Batch 0 stability);
            # Batch 1+: 2 with 1% zeros
            d_vals = np.where((idx < BATCH_SIZE) | ((idx % 100) == 0), 0, 2).astype(np.int64)
            arr_d = pa.array(d_vals, type=pa.int64())

            arr_e = pa.array(lo_e_pool[idx % 500], type=pa.large_string())
            arr_f = pa.array(lo_f_pool[idx % 500], type=pa.large_string())

            # High-cardinality 10-char IDs formatted vectorized via Polars
            g_keys = (
                pl.Series("g", idx % hi_mod, dtype=pl.Int64)
                .cast(pl.String)
                .str.pad_start(7, "0")
            )
            arr_g = ("ID_" + g_keys).to_arrow().cast(pa.large_string())

            h_keys = (
                pl.Series("h", (idx % hi_f_mod) * 2, dtype=pl.Int64)
                .cast(pl.String)
                .str.pad_start(7, "0")
            )
            arr_h = ("ID_" + h_keys).to_arrow().cast(pa.large_string())

            writer.write_batch(
                pa.RecordBatch.from_arrays(
                    [arr_a, arr_b, arr_c, arr_d, arr_e, arr_f, arr_g, arr_h],
                    schema=schema,
                )
            )
            pos += take

    cols = (
        ColumnRef("c0", "num", ipc_path, "c0", pl.Int64()),
        ColumnRef("c1", "num_str", ipc_path, "c1", pl.String()),
        ColumnRef("c2", "date_str", ipc_path, "c2", pl.String()),
        ColumnRef("c3", "divisor", ipc_path, "c3", pl.Int64()),
        ColumnRef("c4", "lo_id", ipc_path, "c4", pl.String()),
        ColumnRef("c5", "lo_ref", ipc_path, "c5", pl.String()),
        ColumnRef("c6", "hi_id", ipc_path, "c6", pl.String()),
        ColumnRef("c7", "hi_ref", ipc_path, "c7", pl.String()),
    )
    snap0 = TableSnapshot(
        description=f"bench59d_{n_rows}_{profile}",
        physical_row_count=n_rows,
        columns=cols,
        base_row_ids_path=None,
        total_rows=n_rows,
        view_row_ids_path=None,
        visible_rows=n_rows,
    )
    engine._push_snapshot(snap0)  # noqa: SLF001
    build_s = round(time.perf_counter() - t0, 3)
    return engine, build_s


def _workloads_spec() -> list[tuple[str, str, ExpressionErrorPolicy]]:
    return [
        ("1_numeric_mul", "=A1*1,19", "null"),
        ("2_string_num_parse", "=B1*1,19", "null"),
        ("3a_date_year", "=YEAR(C1)", "null"),
        ("3b_date_eq_const", "=DATE(2024; 1; 1) = C1", "null"),
        ("4a_err_null_b0", "=A1 / D1", "null"),
        ("4b_err_code_b0", "=A1 / D1", "error_code"),
        ("4c_int_float_mix", "=WENN(A1 < 65536; 1; 1,5)", "null"),
        ("5a_countif_low", "=ZÄHLENWENN($E:$E; E1)", "null"),
        ("5b_exists_low", '=WENN(ZÄHLENWENN($F:$F; E1) > 0; "Ja"; "Nein")', "null"),
        ("5c_countif_high_ooc", "=ZÄHLENWENN($G:$G; G1)", "null"),
        ("5d_exists_high_ooc", '=WENN(ZÄHLENWENN($H:$H; G1) > 0; "Ja"; "Nein")', "null"),
    ]


def run_cell_benchmark(
    n_rows: int,
    profile: MemoryMode,
    *,
    warm_repeats: int = 2,
    quick: bool = False,
) -> dict[str, Any]:
    """Run all 6 Phase 59d workloads for a single `(n_rows, profile)` cell."""
    with tempfile.TemporaryDirectory(prefix=f"bench59d_{n_rows}_{profile}_") as td:
        temp_root = Path(td)
        engine, build_s = _build_synthetic_formula_engine(temp_root, n_rows, profile)
        results: list[WorkloadResult] = []
        cancel_results: list[CancelResult] = []

        try:
            ts = engine._temp_store  # noqa: SLF001
            session_dir = ts.session_dir

            for wl_name, formula, err_policy in _workloads_spec():
                # 1. Cold-cache run
                ts.evict_read_cache()
                gc.collect()

                sidecar_count = 0
                orig_create_writer = ts.create_writer

                def _counting_writer(
                    path: Path,
                    schema: pa.Schema,
                    *args: Any,
                    _orig: Any = orig_create_writer,
                    **kwargs: Any,
                ) -> Any:
                    nonlocal sidecar_count
                    if path.name.startswith("sidecar_"):
                        sidecar_count += 1
                    return _orig(path, schema, *args, **kwargs)

                ts.create_writer = _counting_writer  # type: ignore[method-assign]
                try:
                    with PeakRssSampler(interval_s=0.025, watch_dir=session_dir) as sampler:
                        t0 = time.perf_counter()
                        engine.apply_expression_column(
                            target_col_name=f"out_{wl_name}",
                            overwrite_col_id=None,
                            expr_text=formula,
                            mode="calc",
                            error_policy=err_policy,
                        )
                        cold_s = time.perf_counter() - t0
                finally:
                    ts.create_writer = orig_create_writer  # type: ignore[method-assign]

                stats = engine.last_expression_stats
                peak_rss_mb = sampler.peak_rss_mb
                peak_disk_mb = sampler.peak_temp_disk_mb
                engine.undo()
                engine._gc_temp_store()  # noqa: SLF001

                # 2. Warm-cache repeats
                warm_times: list[float] = []
                n_warm = 1 if quick else max(1, warm_repeats)
                for _ in range(n_warm):
                    with PeakRssSampler(interval_s=0.025, watch_dir=session_dir) as w_sampler:
                        t0 = time.perf_counter()
                        engine.apply_expression_column(
                            target_col_name=f"out_{wl_name}",
                            overwrite_col_id=None,
                            expr_text=formula,
                            mode="calc",
                            error_policy=err_policy,
                        )
                        w_dt = time.perf_counter() - t0
                    warm_times.append(w_dt)
                    peak_rss_mb = max(peak_rss_mb, w_sampler.peak_rss_mb)
                    peak_disk_mb = max(peak_disk_mb, w_sampler.peak_temp_disk_mb)
                    engine.undo()
                    engine._gc_temp_store()  # noqa: SLF001

                warm_med = float(statistics.median(warm_times))
                warm_worst = float(max(warm_times))
                thr_mrows = (n_rows / 1_000_000.0) / max(1e-6, warm_med)

                results.append(
                    WorkloadResult(
                        workload=wl_name,
                        formula=formula,
                        error_policy=err_policy,
                        rows=n_rows,
                        profile=profile,
                        cold_s=round(cold_s, 4),
                        warm_median_s=round(warm_med, 4),
                        warm_worst_s=round(warm_worst, 4),
                        throughput_mrows_s=round(thr_mrows, 3),
                        peak_rss_mb=round(peak_rss_mb, 1),
                        peak_temp_disk_mb=round(peak_disk_mb, 1),
                        vectorized=stats.vectorized,
                        error_count=stats.error_count,
                        sidecar_writers=sidecar_count,
                    )
                )

            # 6. CancelToken responsiveness & zero-leak check
            for c_name, c_formula in (
                ("6a_cancel_numeric", "=A1*1,19"),
                ("6b_cancel_countif_high", "=ZÄHLENWENN($G:$G; G1)"),
            ):
                engine._gc_temp_store()  # noqa: SLF001
                files_before = set(session_dir.glob("*.arrow"))
                tok = CancelToken()
                cancel_triggered_at: list[float] = []

                def _trigger_cancel(
                    _tok: CancelToken = tok, _ts: list[float] = cancel_triggered_at
                ) -> None:
                    _ts.append(time.perf_counter())
                    _tok.cancel()

                if quick or n_rows <= 100_000:
                    # Cancel immediately on first progress/check for fast tables
                    def _prog_cancel(
                        pct: int,
                        _msg: str,
                        _tok: CancelToken = tok,
                        _ts: list[float] = cancel_triggered_at,
                    ) -> None:
                        if not _ts:
                            _ts.append(time.perf_counter())
                            _tok.cancel()

                    cancelled_cleanly = False
                    try:
                        engine.apply_expression_column(
                            target_col_name="out_cancel",
                            overwrite_col_id=None,
                            expr_text=c_formula,
                            mode="calc",
                            cancel=tok,
                            progress=_prog_cancel,
                        )
                    except OperationCancelledError:
                        cancelled_cleanly = True
                    t_end = time.perf_counter()
                else:
                    timer = threading.Timer(0.15, _trigger_cancel)
                    timer.start()
                    cancelled_cleanly = False
                    try:
                        engine.apply_expression_column(
                            target_col_name="out_cancel",
                            overwrite_col_id=None,
                            expr_text=c_formula,
                            mode="calc",
                            cancel=tok,
                        )
                    except OperationCancelledError:
                        cancelled_cleanly = True
                    finally:
                        timer.cancel()
                    t_end = time.perf_counter()

                if not cancelled_cleanly:
                    # Finished faster than timer -> undo cleanly so no residual files remain
                    engine.undo()
                engine._gc_temp_store()  # noqa: SLF001
                files_after = set(session_dir.glob("*.arrow"))
                leaked = len(files_after - files_before)
                lat_ms = (
                    round((t_end - cancel_triggered_at[0]) * 1000.0, 2)
                    if cancel_triggered_at
                    else 0.0
                )
                cancel_results.append(
                    CancelResult(
                        workload=c_name,
                        rows=n_rows,
                        profile=profile,
                        cancel_latency_ms=lat_ms,
                        leaked_scratch_files=leaked,
                        cancelled_cleanly=cancelled_cleanly,
                    )
                )
        finally:
            engine.close()

    return {
        "rows": n_rows,
        "profile": profile,
        "dataset_build_s": build_s,
        "workloads": [asdict(r) for r in results],
        "cancellations": [asdict(c) for c in cancel_results],
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render benchmark JSON report into a compact Markdown matrix."""
    meta = report["meta"]
    lines: list[str] = [
        "# Phase 59d — 10M-Row Formula Benchmark Matrix",
        "",
        f"- **Timestamp:** {report['timestamp']}",
        f"- **OS / Python:** {meta['platform']} / Python {meta['python']}",
        f"- **Hardware:** {meta['cpu_count']} logical cores, {meta['ram_total_gb']} GB RAM "
        f"(available at start: {meta['ram_available_gb']} GB)",
        f"- **Polars / PyArrow:** Polars {meta['polars']} / PyArrow {meta['pyarrow']}",
        "",
        "| Rows | Profile | Workload | Cold (s) | Warm Med (s) | Warm Max (s) | "
        "M rows/s | Peak RSS (MB) | Temp Disk (MB) | Writers | Vec |",
        "|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for cell in report["cells"]:
        for w in cell["workloads"]:
            lines.append(
                f"| {w['rows']:,} | `{w['profile']}` | `{w['workload']}` | "
                f"{w['cold_s']:.3f} | {w['warm_median_s']:.3f} | {w['warm_worst_s']:.3f} | "
                f"{w['throughput_mrows_s']:.2f} | {w['peak_rss_mb']:.1f} | "
                f"{w['peak_temp_disk_mb']:.1f} | {w['sidecar_writers']} | "
                f"{'yes' if w['vectorized'] else 'NO'} |"
            )

    lines.extend(
        [
            "",
            "## CancelToken Responsiveness & Scratch Cleanup",
            "",
            "| Rows | Profile | Workload | Cancelled | Abort Latency (ms) | Leaked Files |",
            "|---:|:---|:---|:---:|---:|---:|",
        ]
    )
    for cell in report["cells"]:
        for c in cell["cancellations"]:
            lines.append(
                f"| {c['rows']:,} | `{c['profile']}` | `{c['workload']}` | "
                f"{'yes' if c['cancelled_cleanly'] else 'finished-before-timer'} | "
                f"{c['cancel_latency_ms']:.1f} | {c['leaked_scratch_files']} |"
            )
    return "\n".join(lines) + "\n"


def run_benchmark_matrix(
    rows_list: list[int],
    profiles: list[MemoryMode],
    *,
    warm_repeats: int = 2,
    large_warm_repeats: int = 1,
    isolate: bool = True,
    quick: bool = False,
) -> dict[str, Any]:
    """Execute the full `(rows x profiles)` matrix (optionally isolated per subprocess)."""
    vm = psutil.virtual_memory()
    cells: list[dict[str, Any]] = []
    script_path = Path(__file__).resolve()

    for n_rows in rows_list:
        for prof in profiles:
            reps = large_warm_repeats if n_rows >= 5_000_000 else warm_repeats
            print(
                f"[bench59d] Running rows={n_rows:,} profile={prof} (warm_repeats={reps})...",
                file=sys.stderr,
                flush=True,
            )
            if isolate and not quick:
                with tempfile.NamedTemporaryFile(
                    suffix=".json", delete=False, prefix="b59d_cell_"
                ) as tf:
                    cell_json = Path(tf.name)
                try:
                    cmd = [
                        sys.executable,
                        str(script_path),
                        "--single-cell",
                        "--rows",
                        str(n_rows),
                        "--profiles",
                        prof,
                        "--warm-repeats",
                        str(reps),
                        "--json-out",
                        str(cell_json),
                    ]
                    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
                    if proc.returncode != 0:
                        raise RuntimeError(
                            f"Subprocess failed for rows={n_rows}, profile={prof}:\n"
                            f"{proc.stdout}\n{proc.stderr}"
                        )
                    cell_data = json.loads(cell_json.read_text(encoding="utf-8"))
                    cells.append(cell_data)
                finally:
                    cell_json.unlink(missing_ok=True)
            else:
                cells.append(
                    run_cell_benchmark(n_rows, prof, warm_repeats=reps, quick=quick)
                )

    return {
        "schema_version": 1,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "meta": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "ram_total_gb": round(vm.total / (1024**3), 1),
            "ram_available_gb": round(vm.available / (1024**3), 1),
            "polars": pl.__version__,
            "pyarrow": pa.__version__,
        },
        "cells": cells,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 59d 10M-Row Formula Benchmark Suite")
    parser.add_argument(
        "--rows",
        nargs="+",
        type=int,
        default=[100_000, 1_000_000, 5_000_000, 10_000_000],
        help="Row counts to benchmark",
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=["eco", "auto"],
        default=["eco", "auto"],
        help="Memory profiles to benchmark",
    )
    parser.add_argument("--warm-repeats", type=int, default=2)
    parser.add_argument("--large-warm-repeats", type=int, default=1)
    parser.add_argument("--no-isolate", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Fast 2,000-row smoke run")
    parser.add_argument("--single-cell", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.single_cell:
        cell = run_cell_benchmark(
            args.rows[0],
            args.profiles[0],
            warm_repeats=args.warm_repeats,
            quick=args.quick,
        )
        if args.json_out is not None:
            args.json_out.write_text(json.dumps(cell, indent=2), encoding="utf-8")
        return 0

    rows_list = [2_000] if args.quick else args.rows
    profiles: list[MemoryMode] = ["eco"] if args.quick else args.profiles

    report = run_benchmark_matrix(
        rows_list,
        profiles,
        warm_repeats=args.warm_repeats,
        large_warm_repeats=args.large_warm_repeats,
        isolate=not args.no_isolate,
        quick=args.quick,
    )
    md = format_markdown_report(report)
    print(md)
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.md_out is not None:
        args.md_out.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
