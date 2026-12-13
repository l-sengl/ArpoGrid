#!/usr/bin/env python3
"""Reproducible headless benchmark suite for PolarsGrid (1M / 5M / 10M+ rows).

Measures all core out-of-core operations with continuous 25 ms Peak-RSS sampling
(capturing real in-flight spikes rather than post-GC RSS) plus Temp-Disk usage:

  1. Import (duration, MB/s, Peak-RSS, Temp-Disk)
  2. Viewport Fetch / Scroll (p50/p95 latency, cache hit rate, Peak-RSS)
  3. Filter (duration, Peak-RSS, Temp-Disk)
  4. Sort — Single-Column & Multi-Column incl. long text (duration, Peak-RSS, Temp-Disk)
  5. Deduplicate (duration, Peak-RSS, Temp-Disk)
  6. Text-to-Columns (duration, Peak-RSS, Temp-Disk)
  7. Formula Auto-Fill (duration, Peak-RSS, Temp-Disk)
  8. Export (duration, MB/s, Peak-RSS, Temp-Disk)

Examples:
    python tools/benchmark_suite.py --quick --profile eco
    python tools/benchmark_suite.py --rows 1000000 --profile eco --json-out base_1m.json
    python tools/benchmark_suite.py --rows 10000000 --profile auto --json-out base_10m.json
    python tools/benchmark_suite.py --compare base_1m.json current_1m.json
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import platform
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import polars as pl
import psutil
import pyarrow as pa

# Ensure project root & tools dir are importable when run as a standalone script.
_TOOLS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TOOLS_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from csv_editor.engine.csv_engine import CsvEngine  # noqa: E402
from csv_editor.engine.types import (  # noqa: E402
    PAGE_SIZE,
    CsvExportConfig,
    CsvImportConfig,
    FilterCondition,
    MemoryMode,
    SortSpec,
)
from generate_torture_csv import generate_torture_csv  # noqa: E402

BYTES_PER_MB: float = 1024.0 * 1024.0
DEFAULT_QUICK_ROWS: int = 50_000
DEFAULT_FULL_ROWS: int = 1_000_000


def measure_dir_bytes(directory: Path | None) -> int:
    """Return total size in bytes of all files under `directory` (0 if missing)."""
    if directory is None or not directory.exists():
        return 0
    total = 0
    try:
        for entry in directory.rglob("*"):
            if entry.is_file():
                try:
                    total += entry.stat().st_size
                except OSError:
                    pass
    except OSError:
        return total
    return total


class PeakRssSampler:
    """Background daemon thread continuously sampling process RSS (and optional temp dir).

    Captures genuine transient peak memory spikes *during* an operation instead of only
    measuring memory after `gc.collect()` completes.
    """

    def __init__(
        self,
        interval_s: float = 0.025,
        watch_dir: Path | None = None,
        disk_sample_every: int = 4,
    ) -> None:
        self._interval_s = max(0.005, float(interval_s))
        self._watch_dir = watch_dir
        self._disk_sample_every = max(1, int(disk_sample_every))
        self._proc = psutil.Process(os.getpid())
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

        self.start_rss_bytes: int = 0
        self.end_rss_bytes: int = 0
        self.peak_rss_bytes: int = 0
        self.peak_temp_disk_bytes: int = 0
        self.end_temp_disk_bytes: int = 0
        self.samples_count: int = 0

    def sample_now(self, include_disk: bool = False) -> int:
        """Take one immediate RSS (and optional temp-dir size) sample."""
        try:
            rss = int(self._proc.memory_info().rss)
        except Exception:  # noqa: BLE001
            rss = 0
        disk = measure_dir_bytes(self._watch_dir) if include_disk and self._watch_dir else None
        with self._lock:
            self.samples_count += 1
            if rss > self.peak_rss_bytes:
                self.peak_rss_bytes = rss
            if disk is not None and disk > self.peak_temp_disk_bytes:
                self.peak_temp_disk_bytes = disk
        return rss

    def _run(self) -> None:
        tick = 0
        while not self._stop_event.wait(self._interval_s):
            tick += 1
            self.sample_now(include_disk=(tick % self._disk_sample_every == 0))

    def start(self) -> PeakRssSampler:
        self._stop_event.clear()
        with self._lock:
            self.samples_count = 0
            self.peak_rss_bytes = 0
            self.peak_temp_disk_bytes = 0
        self.start_rss_bytes = self.sample_now(include_disk=True)
        self._thread = threading.Thread(
            target=self._run,
            name="polarsgrid-rss-sampler",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.end_rss_bytes = self.sample_now(include_disk=True)
        self.end_temp_disk_bytes = measure_dir_bytes(self._watch_dir)
        with self._lock:
            if self.end_temp_disk_bytes > self.peak_temp_disk_bytes:
                self.peak_temp_disk_bytes = self.end_temp_disk_bytes

    def __enter__(self) -> PeakRssSampler:
        return self.start()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()

    @property
    def start_rss_mb(self) -> float:
        return self.start_rss_bytes / BYTES_PER_MB

    @property
    def end_rss_mb(self) -> float:
        return self.end_rss_bytes / BYTES_PER_MB

    @property
    def peak_rss_mb(self) -> float:
        return self.peak_rss_bytes / BYTES_PER_MB

    @property
    def peak_temp_disk_mb(self) -> float:
        return self.peak_temp_disk_bytes / BYTES_PER_MB

    @property
    def end_temp_disk_mb(self) -> float:
        return self.end_temp_disk_bytes / BYTES_PER_MB


def generate_benchmark_csv(
    out_path: Path,
    rows: int = DEFAULT_FULL_ROWS,
    delimiter: bytes = b";",
) -> Path:
    """Stream-generate a deterministic CSV with short numeric/string AND long text columns.

    Uses a bounded 4 MB write buffer (< 30 MB RAM even for 10M+ rows).
    Columns:
      0: id           (int, unique)
      1: artikel_nr   (8-digit string with leading zeros)
      2: kunde        (repeating customer key for deduplication)
      3: land         (DE/AT/CH/NL/FR/"")
      4: netto_preis  (decimal price)
      5: menge        (int quantity 1..25)
      6: status       (OK / FEHLER / STORNO / ungetrimmt)
      7: tags         (pipe-delimited 3-part string for Text-to-Columns)
      8: beschreibung (~100-char varied text column for long-text sorting benchmarks)
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        delimiter.join(
            [
                b"id",
                b"artikel_nr",
                b"kunde",
                b"land",
                b"netto_preis",
                b"menge",
                b"status",
                b"tags",
                b"beschreibung",
            ]
        )
        + b"\n"
    )

    countries = [b"DE", b"AT", b"CH", b"NL", b"FR", b""]
    statuses = [b"OK", b"OK", b"OK", b"FEHLER", b"STORNO", b"   ungetrimmt   "]
    regions = [b"Nord", b"Sued", b"West", b"Ost", b"Mitte", b"Alpen", b"Rhein", b"Elbe"]
    categories = [b"Hardware", b"Software", b"Service", b"Logistik", b"Zubehoer"]
    priorities = [b"P1", b"P2", b"P3", b"P4"]
    unique_customers = max(100, rows // 4)

    with open(out_path, "wb", buffering=8 * 1024 * 1024) as f:
        f.write(header)
        buf = bytearray()
        for i in range(1, rows + 1):
            cust_idx = (i * 2654435761) % unique_customers
            region = regions[i % len(regions)]
            cat = categories[i % len(categories)]
            prio = priorities[i % len(priorities)]
            country = countries[i % len(countries)]
            status = statuses[i % len(statuses)]

            # Varied ~100-byte text prefix+suffix so multi-column string sort exercises real keys
            desc = (
                f"R{(i * 31) % 997:03d}-{region.decode('ascii')} "
                f"Auftrag-{i:08d} fuer Kunde_{cust_idx:07d} "
                f"Kategorie={cat.decode('ascii')} "
                f"Lieferhinweis=Standardversand-Tracking-TRK{(i * 17) % 1000000:06d}"
            ).encode("ascii")

            cols = [
                str(i).encode("ascii"),
                f"{i % 99999:08d}".encode("ascii"),
                f"Kunde_{cust_idx}".encode("ascii"),
                country,
                f"{(i % 50000) * 0.37:.2f}".encode("ascii"),
                str((i % 25) + 1).encode("ascii"),
                status,
                cat + b"|" + region + b"|" + prio,
                desc,
            ]
            buf.extend(delimiter.join(cols))
            buf.append(10)  # '\n'

            if len(buf) >= 4 * 1024 * 1024:
                f.write(buf)
                buf.clear()
        if buf:
            f.write(buf)

    return out_path


@dataclass(slots=True)
class OperationMetric:
    """Single benchmark operation measurement."""

    name: str
    duration_s: float
    throughput_mb_s: float | None
    peak_rss_mb: float
    end_rss_mb: float
    temp_disk_mb: float
    peak_temp_disk_mb: float
    details: dict[str, Any] = field(default_factory=dict)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _format_details(op: OperationMetric) -> str:
    d = op.details
    if op.name == "import":
        return (
            f"{d.get('rows', 0):,} rows, {d.get('cols', 0)} cols, "
            f"spilled={d.get('spilled_files', 0)}, ram={d.get('in_memory_files', 0)}"
        )
    if op.name == "viewport_fetch":
        return (
            f"p50={d.get('p50_ms', 0.0):.2f}ms, p95={d.get('p95_ms', 0.0):.2f}ms, "
            f"hit={d.get('cache_hit_rate_pct', 0.0):.1f}% ({d.get('pages_fetched', 0)} pages)"
        )
    if op.name == "filter":
        return f"matched={d.get('matched_rows', 0):,} rows"
    if op.name in ("sort_single", "sort_multi_text"):
        return f"keys={d.get('sort_keys', '')}"
    if op.name == "deduplicate":
        return f"removed={d.get('removed_rows', 0):,}, kept={d.get('remaining_rows', 0):,}"
    if op.name == "text_to_columns":
        return f"new_cols={d.get('new_cols', 0)}, delim={d.get('delimiter', '')!r}"
    if op.name == "formula_autofill":
        return f"rows={d.get('rows', 0):,}"
    if op.name == "export":
        return f"out={d.get('export_size_mb', 0.0):.2f} MB"
    return ""


def run_benchmark_suite(
    rows: int = DEFAULT_FULL_ROWS,
    profile: MemoryMode = "eco",
    dataset: str = "standard",
    csv_path: Path | None = None,
    work_dir: Path | None = None,
    sample_interval_s: float = 0.025,
    custom_budget_mb: int | None = None,
) -> dict[str, Any]:
    """Run all 8 core benchmarks and return a structured, JSON-serializable report."""
    managed_tmp: tempfile.TemporaryDirectory[str] | None = None
    if work_dir is None:
        managed_tmp = tempfile.TemporaryDirectory(prefix="polarsgrid_bench_")
        base_dir = Path(managed_tmp.name)
    else:
        base_dir = Path(work_dir)
        base_dir.mkdir(parents=True, exist_ok=True)

    try:
        generated_csv = False
        if csv_path is None:
            generated_csv = True
            csv_file = base_dir / f"bench_{dataset}_{rows}.csv"
            t_gen0 = time.perf_counter()
            if dataset == "torture":
                generate_torture_csv(csv_file, rows=rows, delimiter=b";", inject_chaos=True)
            else:
                generate_benchmark_csv(csv_file, rows=rows, delimiter=b";")
            gen_duration_s = time.perf_counter() - t_gen0
        else:
            csv_file = Path(csv_path)
            gen_duration_s = 0.0

        csv_size_bytes = csv_file.stat().st_size
        csv_size_mb = csv_size_bytes / BYTES_PER_MB
        export_file = base_dir / "bench_export.csv"
        temp_root = base_dir / "temp_store"

        vm = psutil.virtual_memory()
        operations: list[OperationMetric] = []

        gc.collect()
        suite_t0 = time.perf_counter()

        engine = CsvEngine(
            temp_root=temp_root,
            memory_mode=profile,
            custom_budget_mb=custom_budget_mb,
        )
        session_dir = engine._temp_store.session_dir

        def _measure(
            name: str,
            fn: Any,
            *,
            size_mb_for_throughput: float | None = None,
        ) -> tuple[Any, OperationMetric]:
            with PeakRssSampler(
                interval_s=sample_interval_s,
                watch_dir=session_dir,
            ) as sampler:
                t0 = time.perf_counter()
                result = fn()
                dt = max(1e-9, time.perf_counter() - t0)
            throughput = (
                round(size_mb_for_throughput / dt, 2)
                if size_mb_for_throughput is not None
                else None
            )
            metric = OperationMetric(
                name=name,
                duration_s=round(dt, 4),
                throughput_mb_s=throughput,
                peak_rss_mb=round(sampler.peak_rss_mb, 2),
                end_rss_mb=round(sampler.end_rss_mb, 2),
                temp_disk_mb=round(sampler.end_temp_disk_mb, 2),
                peak_temp_disk_mb=round(sampler.peak_temp_disk_mb, 2),
            )
            return result, metric

        try:
            # 1. Import
            snap_loaded, m_import = _measure(
                "import",
                lambda: engine.load_csv(
                    CsvImportConfig(
                        path=csv_file,
                        delimiter=";",
                        encoding="utf-8",
                        line_terminator="auto",
                        all_as_text=False,
                    )
                ),
                size_mb_for_throughput=csv_size_mb,
            )
            st_imp = engine.get_memory_status()
            m_import.details = {
                "rows": snap_loaded.total_rows,
                "cols": len(snap_loaded.columns),
                "spilled_files": st_imp.spilled_files,
                "in_memory_files": st_imp.in_memory_files,
                "disk_writes": st_imp.disk_write_count,
                "cache_budget_mb": round(st_imp.cache_budget_bytes / BYTES_PER_MB, 1),
            }
            operations.append(m_import)

            cols = snap_loaded.columns
            col_by_name = {c.name: c.col_id for c in cols}
            all_col_ids = [c.col_id for c in cols]
            actual_rows = snap_loaded.total_rows

            col_kunde = col_by_name.get("kunde", cols[min(2, len(cols) - 1)].col_id)
            col_land = col_by_name.get("land", cols[min(3, len(cols) - 1)].col_id)
            col_price = col_by_name.get("netto_preis", cols[min(4, len(cols) - 1)].col_id)
            col_status = col_by_name.get("status", cols[min(6, len(cols) - 1)].col_id)
            col_tags = col_by_name.get("tags", cols[-1].col_id)
            col_long_text = col_by_name.get(
                "beschreibung",
                col_by_name.get("kommentar", cols[-1].col_id),
            )
            split_delim = "|" if "tags" in col_by_name else " "

            # 2. Viewport Fetch / Scroll (cold jumps + warm repeat scroll)
            total_pages = max(1, (actual_rows + PAGE_SIZE - 1) // PAGE_SIZE)
            anchors = [
                0,
                1,
                2,
                total_pages // 4,
                total_pages // 2,
                (3 * total_pages) // 4,
                max(0, total_pages - 2),
                max(0, total_pages - 1),
            ]
            # Sequential + jump + warm re-read pass (up to 48 fetches)
            page_sequence: list[int] = []
            for a in anchors:
                for offset in (0, 1, 2):
                    p_idx = min(total_pages - 1, a + offset)
                    page_sequence.append(p_idx)
            # Second pass over first half to measure warm cache hits
            page_sequence.extend(page_sequence[: min(16, len(page_sequence))])

            st_before_scroll = engine.get_memory_status()

            def _do_scroll() -> list[float]:
                lats: list[float] = []
                for p_idx in page_sequence:
                    start_row = p_idx * PAGE_SIZE
                    t_p = time.perf_counter()
                    engine.fetch_page(start_row, PAGE_SIZE, all_col_ids)
                    lats.append((time.perf_counter() - t_p) * 1000.0)
                return lats

            latencies_ms, m_scroll = _measure("viewport_fetch", _do_scroll)
            st_after_scroll = engine.get_memory_status()
            d_hits = max(0, st_after_scroll.hit_count - st_before_scroll.hit_count)
            d_misses = max(0, st_after_scroll.miss_count - st_before_scroll.miss_count)
            hit_rate = (100.0 * d_hits / (d_hits + d_misses)) if (d_hits + d_misses) > 0 else 100.0
            sorted_lats = sorted(latencies_ms)
            m_scroll.details = {
                "pages_fetched": len(latencies_ms),
                "p50_ms": round(_percentile(sorted_lats, 50.0), 3),
                "p95_ms": round(_percentile(sorted_lats, 95.0), 3),
                "max_ms": round(sorted_lats[-1] if sorted_lats else 0.0, 3),
                "cache_hit_rate_pct": round(hit_rate, 1),
                "hits": d_hits,
                "misses": d_misses,
            }
            operations.append(m_scroll)

            # 3. Filter
            snap_filtered, m_filter = _measure(
                "filter",
                lambda: engine.apply_filters_and_sort(
                    filters=[FilterCondition(col_id=col_status, op="equals", value="FEHLER")],
                    sorts=[],
                ),
            )
            m_filter.details = {
                "matched_rows": snap_filtered.visible_rows,
                "total_rows": actual_rows,
            }
            operations.append(m_filter)
            engine.undo()  # Restore full unfiltered dataset for subsequent benchmarks

            # 4a. Sort (Single-Column Numeric)
            _, m_sort_single = _measure(
                "sort_single",
                lambda: engine.apply_filters_and_sort(
                    filters=[],
                    sorts=[SortSpec(col_id=col_price, descending=True, nulls_last=True)],
                ),
            )
            m_sort_single.details = {
                "sort_keys": "netto_preis DESC",
                "rows": actual_rows,
            }
            operations.append(m_sort_single)
            engine.undo()

            # 4b. Sort (Multi-Column incl. Long Text)
            _, m_sort_multi = _measure(
                "sort_multi_text",
                lambda: engine.apply_filters_and_sort(
                    filters=[],
                    sorts=[
                        SortSpec(col_id=col_land, descending=False, nulls_last=True),
                        SortSpec(col_id=col_long_text, descending=False, nulls_last=True),
                        SortSpec(col_id=col_price, descending=True, nulls_last=True),
                    ],
                ),
            )
            m_sort_multi.details = {
                "sort_keys": "land ASC, long_text ASC, netto_preis DESC",
                "rows": actual_rows,
            }
            operations.append(m_sort_multi)
            engine.undo()

            # 5. Deduplicate
            (snap_dedup, removed_dedup), m_dedup = _measure(
                "deduplicate",
                lambda: engine.deduplicate(subset_col_ids=[col_kunde, col_land], keep="first"),
            )
            m_dedup.details = {
                "remaining_rows": snap_dedup.total_rows,
                "removed_rows": removed_dedup,
            }
            operations.append(m_dedup)
            engine.undo()  # Restore full row count

            # 6. Text-to-Columns
            cols_before_split = len(engine.current_snapshot.columns)
            snap_split, m_split = _measure(
                "text_to_columns",
                lambda: engine.split_text_to_columns(
                    col_id=col_tags,
                    delimiter=split_delim,
                    max_splits=2,
                ),
            )
            m_split.details = {
                "new_cols": len(snap_split.columns) - cols_before_split,
                "delimiter": split_delim,
            }
            operations.append(m_split)
            engine.undo()

            # 7. Formula Auto-Fill (vectorized Calc formula across all rows)
            snap_with_col = engine.insert_column(
                len(engine.current_snapshot.columns), "brutto_calc"
            )
            brutto_cid = snap_with_col.columns[-1].col_id
            engine.set_cells([(0, brutto_cid, "=WENN(E1>50; RUNDEN(E1*1.19; 2); 0)")])
            _, m_formula = _measure(
                "formula_autofill",
                lambda: engine.auto_fill(
                    source_rows=slice(0, 1),
                    target_rows=slice(0, snap_with_col.visible_rows),
                    col_ids=[brutto_cid],
                ),
            )
            m_formula.details = {
                "rows": snap_with_col.visible_rows,
                "formula": "=WENN(E1>50; RUNDEN(E1*1.19; 2); 0)",
            }
            operations.append(m_formula)

            # 8. Export
            _, m_export = _measure(
                "export",
                lambda: engine.export_csv(
                    CsvExportConfig(path=export_file, delimiter=";", line_terminator="\n"),
                    only_visible=False,
                ),
            )
            export_size_mb = (
                export_file.stat().st_size / BYTES_PER_MB if export_file.exists() else 0.0
            )
            m_export.throughput_mb_s = (
                round(export_size_mb / max(1e-9, m_export.duration_s), 2)
                if export_size_mb > 0
                else None
            )
            m_export.details = {
                "export_size_mb": round(export_size_mb, 2),
                "rows": engine.current_snapshot.total_rows,
            }
            operations.append(m_export)

            final_status = engine.get_memory_status()
        finally:
            engine.close()

        total_duration_s = round(time.perf_counter() - suite_t0, 4)
        overall_peak_rss_mb = round(max((op.peak_rss_mb for op in operations), default=0.0), 2)
        max_temp_disk_mb = round(max((op.peak_temp_disk_mb for op in operations), default=0.0), 2)

        return {
            "schema_version": 1,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "meta": {
                "rows": actual_rows,
                "profile": profile,
                "dataset": dataset if generated_csv else "custom",
                "csv_size_mb": round(csv_size_mb, 2),
                "csv_generation_s": round(gen_duration_s, 3),
                "sample_interval_ms": round(sample_interval_s * 1000.0, 1),
                "platform": platform.platform(),
                "python_version": platform.python_version(),
                "polars_version": pl.__version__,
                "pyarrow_version": pa.__version__,
                "cpu_count": os.cpu_count() or 1,
                "ram_total_gb": round(vm.total / (1024**3), 2),
                "ram_available_gb": round(vm.available / (1024**3), 2),
            },
            "summary": {
                "total_duration_s": total_duration_s,
                "overall_peak_rss_mb": overall_peak_rss_mb,
                "max_temp_disk_mb": max_temp_disk_mb,
                "final_disk_reads": final_status.disk_read_count,
                "final_disk_writes": final_status.disk_write_count,
            },
            "operations": [asdict(op) for op in operations],
        }
    finally:
        if managed_tmp is not None:
            managed_tmp.cleanup()


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format a benchmark report dict into a concise Markdown summary & table."""
    meta = report["meta"]
    summary = report["summary"]
    lines = [
        f"## PolarsGrid Benchmark Report — {meta['rows']:,} rows (`{meta['profile']}`)",
        "",
        (
            f"- **Dataset:** `{meta['dataset']}` ({meta['csv_size_mb']:.2f} MB CSV) | "
            f"**Peak-RSS Sampler:** {meta['sample_interval_ms']:.0f} ms"
        ),
        (
            f"- **Environment:** Python {meta['python_version']}, Polars {meta['polars_version']}, "
            f"PyArrow {meta['pyarrow_version']} | {meta['cpu_count']} CPUs | "
            f"RAM {meta['ram_available_gb']:.1f}/{meta['ram_total_gb']:.1f} GB avail"
        ),
        (
            f"- **Summary:** Total `{summary['total_duration_s']:.2f}s` | "
            f"Overall Peak RSS `{summary['overall_peak_rss_mb']:.1f} MB` | "
            f"Peak Temp-Disk `{summary['max_temp_disk_mb']:.1f} MB`"
        ),
        "",
        (
            "| Operation | Duration (s) | Throughput (MB/s) | "
            "Peak RSS (MB) | Temp Disk (MB) | Details |"
        ),
        "|---|---:|---:|---:|---:|---|",
    ]
    for raw_op in report["operations"]:
        op = OperationMetric(**raw_op)
        tp = f"{op.throughput_mb_s:.1f}" if op.throughput_mb_s is not None else "—"
        temp_str = (
            f"{op.peak_temp_disk_mb:.1f}"
            if op.peak_temp_disk_mb == op.temp_disk_mb
            else f"{op.temp_disk_mb:.1f} (peak {op.peak_temp_disk_mb:.1f})"
        )
        lines.append(
            f"| `{op.name}` | {op.duration_s:.3f} | {tp} | "
            f"{op.peak_rss_mb:.1f} | {temp_str} | {_format_details(op)} |"
        )
    return "\n".join(lines)


def compare_reports(baseline: dict[str, Any], current: dict[str, Any]) -> str:
    """Produce a Markdown comparison table between a baseline and current JSON report."""
    b_meta = baseline["meta"]
    c_meta = current["meta"]
    b_sum = baseline["summary"]
    c_sum = current["summary"]

    b_ops = {op["name"]: op for op in baseline["operations"]}
    c_ops = {op["name"]: op for op in current["operations"]}
    all_names: list[str] = list(b_ops.keys()) + [n for n in c_ops if n not in b_ops]

    def _pct_delta(old: float, new: float) -> str:
        if old <= 0:
            return "—"
        delta = ((new - old) / old) * 100.0
        sign = "+" if delta > 0 else ""
        return f"{sign}{delta:.1f}%"

    def _speedup(old_s: float, new_s: float) -> str:
        if new_s <= 0 or old_s <= 0:
            return "—"
        ratio = old_s / new_s
        return f"{ratio:.2f}x ({_pct_delta(old_s, new_s)})"

    lines = [
        "## PolarsGrid Benchmark Comparison",
        "",
        (
            f"- **Baseline:** {b_meta['rows']:,} rows (`{b_meta['profile']}`, "
            f"Polars {b_meta['polars_version']}) — Total `{b_sum['total_duration_s']:.2f}s`, "
            f"Peak RSS `{b_sum['overall_peak_rss_mb']:.1f} MB`"
        ),
        (
            f"- **Current:** {c_meta['rows']:,} rows (`{c_meta['profile']}`, "
            f"Polars {c_meta['polars_version']}) — Total `{c_sum['total_duration_s']:.2f}s`, "
            f"Peak RSS `{c_sum['overall_peak_rss_mb']:.1f} MB`"
        ),
        (
            "- **Overall Delta:** Time "
            f"{_speedup(b_sum['total_duration_s'], c_sum['total_duration_s'])} | "
            f"Peak RSS {_pct_delta(b_sum['overall_peak_rss_mb'], c_sum['overall_peak_rss_mb'])} | "
            f"Temp Disk {_pct_delta(b_sum['max_temp_disk_mb'], c_sum['max_temp_disk_mb'])}"
        ),
        "",
        (
            "| Operation | Base (s) | Curr (s) | Speedup (Δ) | "
            "Base Peak RSS (MB) | Curr Peak RSS (MB) | RSS Δ | "
            "Base Temp (MB) | Curr Temp (MB) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for name in all_names:
        b = b_ops.get(name)
        c = c_ops.get(name)
        if b is None or c is None:
            b_t = f"{b['duration_s']:.3f}" if b else "—"
            c_t = f"{c['duration_s']:.3f}" if c else "—"
            b_r = f"{b['peak_rss_mb']:.1f}" if b else "—"
            c_r = f"{c['peak_rss_mb']:.1f}" if c else "—"
            b_d = f"{b['peak_temp_disk_mb']:.1f}" if b else "—"
            c_d = f"{c['peak_temp_disk_mb']:.1f}" if c else "—"
            lines.append(f"| `{name}` | {b_t} | {c_t} | — | {b_r} | {c_r} | — | {b_d} | {c_d} |")
            continue

        lines.append(
            f"| `{name}` | {b['duration_s']:.3f} | {c['duration_s']:.3f} | "
            f"{_speedup(b['duration_s'], c['duration_s'])} | "
            f"{b['peak_rss_mb']:.1f} | {c['peak_rss_mb']:.1f} | "
            f"{_pct_delta(b['peak_rss_mb'], c['peak_rss_mb'])} | "
            f"{b['peak_temp_disk_mb']:.1f} | {c['peak_temp_disk_mb']:.1f} |"
        )

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "PolarsGrid Benchmark Suite "
            "(Import, Scroll, Filter, Sort, Dedup, Split, Formula, Export)"
        )
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Number of rows to benchmark (default: 1,000,000; or 50,000 with --quick)",
    )
    parser.add_argument(
        "--profile",
        choices=("eco", "auto", "turbo"),
        default="eco",
        help="CsvEngine memory profile (default: eco)",
    )
    parser.add_argument(
        "--dataset",
        choices=("standard", "torture"),
        default="standard",
        help="Synthetic dataset style: 'standard' (incl. long text & tags) or 'torture'",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast CI/dev benchmark mode (50,000 rows unless --rows is explicitly set)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional existing CSV file to benchmark instead of generating synthetic data",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Save machine-readable JSON report to this path",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("BASELINE_JSON", "CURRENT_JSON"),
        default=None,
        help="Compare two saved JSON benchmark reports and output a Markdown diff table",
    )
    parser.add_argument(
        "--sample-ms",
        type=float,
        default=25.0,
        help="Background Peak-RSS sampling interval in milliseconds (default: 25)",
    )
    parser.add_argument(
        "--budget-mb",
        type=int,
        default=None,
        help="Optional custom RAM cache budget override in MB",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.compare is not None:
        base_path, curr_path = args.compare
        baseline = json.loads(Path(base_path).read_text(encoding="utf-8"))
        current = json.loads(Path(curr_path).read_text(encoding="utf-8"))
        print(compare_reports(baseline, current))
        return 0

    rows = args.rows if args.rows is not None else (
        DEFAULT_QUICK_ROWS if args.quick else DEFAULT_FULL_ROWS
    )
    report = run_benchmark_suite(
        rows=rows,
        profile=args.profile,
        dataset=args.dataset,
        csv_path=args.csv,
        sample_interval_s=args.sample_ms / 1000.0,
        custom_budget_mb=args.budget_mb,
    )
    print(format_markdown_report(report))

    if args.json_out is not None:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nJSON report saved to: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
