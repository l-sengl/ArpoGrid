"""Hybrid RAM-First / Polars-2.2 Out-of-Core engine for sorting and deduplication.

Architecture:
- **RAM-First Fast-Path (within budget):** Small and medium key sets stay 100 % in RAM
  (`0` bytes Temp-Disk I/O on workstations & Amazon WorkSpaces).
- **Polars 2.2 Out-of-Core Path (budget overflow or forced threshold):**
  Streams normalized key batches directly to an LZ4-compressed Arrow IPC scratch file via
  `TempStore.create_writer(..., force_disk=True)`, executes `.sort(..., maintain_order=True)`
  or `.unique(subset=..., keep=..., maintain_order=True)` lazily through Polars 2.2
  `pl.scan_ipc(...)` + `.collect_batches(chunk_size=65_536, lazy=True, engine="streaming")`
  (never memory-mapped on Windows!), and streams resulting `UInt32` row IDs straight out.
- Deterministic cleanup of all temporary key IPC files on completion, error, or cancellation.
- Zero PySide6 imports permitted in this module.
"""

from __future__ import annotations

import gc
import inspect
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import pyarrow as pa

from csv_editor.engine.dates import build_parse_datetime_expr, detect_date_sort_mode
from csv_editor.engine.numbers import build_parse_float_expr
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import ManagedIpcWriter, TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    CancelToken,
    ColumnRef,
    ProgressCallback,
    SortSpec,
    noop_progress,
)
from csv_editor.i18n import t

ECO_OOC_KEY_BUDGET_CAP_BYTES: int = 32 * 1024 * 1024
ECO_RUN_MERGE_TARGET_BYTES: int = 24 * 1024 * 1024
RUN_MERGE_BATCH_ROWS: int = 32_768
MAX_MERGE_FAN_IN: int = 32
MIN_OOC_KEY_BUDGET_BYTES: int = 1 * 1024 * 1024

_SCAN_IPC_PARAMS = inspect.signature(pl.scan_ipc).parameters
_SCAN_IPC_SUPPORTS_MMAP: bool = "memory_map" in _SCAN_IPC_PARAMS
_SCAN_IPC_SUPPORTS_GLOB: bool = "glob" in _SCAN_IPC_PARAMS


def scan_ipc_no_mmap(path: Path) -> pl.LazyFrame:
    """Open an Arrow IPC file lazily without mmap or glob expansion (Windows-safe)."""
    kwargs: dict[str, Any] = {}
    if _SCAN_IPC_SUPPORTS_MMAP:
        kwargs["memory_map"] = False
    if _SCAN_IPC_SUPPORTS_GLOB:
        kwargs["glob"] = False
    return pl.scan_ipc(path, **kwargs)


def compute_ooc_key_budget_bytes(
    temp_store: TempStore,
    override_bytes: int | None = None,
) -> int:
    """Compute the in-RAM key accumulation threshold conservatively coordinated with TempStore."""
    if override_bytes is not None:
        return max(0, int(override_bytes))
    budget = temp_store.cache_budget_bytes
    headroom = max(0, budget - temp_store.in_memory_bytes)
    headroom_cap = max(min(MIN_OOC_KEY_BUDGET_BYTES, budget // 2), headroom // 2)
    if temp_store.memory_mode == "eco":
        base = max(
            min(MIN_OOC_KEY_BUDGET_BYTES, budget // 2),
            min(budget // 2, ECO_OOC_KEY_BUDGET_CAP_BYTES),
        )
        return min(base, headroom_cap)
    base = max(min(MIN_OOC_KEY_BUDGET_BYTES, budget // 2), budget // 4)
    return min(base, headroom_cap)


def predict_unified_key_schema(
    key_col_ids: Sequence[str],
    col_map: Mapping[str, ColumnRef],
    overlay: EditOverlay,
) -> dict[str, pl.DataType]:
    """Predict the unified Polars schema across all batches considering sparse overlay edits."""
    schema: dict[str, pl.DataType] = {"__row_id__": pl.UInt32()}
    for cid in key_col_ids:
        dtype = col_map[cid].dtype
        col_edits = overlay.get(cid)
        if col_edits and dtype != pl.String:
            needs_string = False
            for val in col_edits.values():
                if val is None:
                    continue
                if dtype == pl.Int64:
                    if isinstance(val, bool) or not isinstance(val, int):
                        needs_string = True
                        break
                elif dtype == pl.Float64:
                    if isinstance(val, bool) or not isinstance(val, (int, float)):
                        needs_string = True
                        break
                elif dtype == pl.Boolean:
                    if not isinstance(val, bool):
                        needs_string = True
                        break
                else:
                    needs_string = True
                    break
            schema[cid] = pl.String() if needs_string else dtype
        else:
            schema[cid] = dtype
    return schema


def _align_frame_to_schema(
    df: pl.DataFrame,
    target_schema: Mapping[str, pl.DataType],
) -> pl.DataFrame:
    if dict(df.schema) == target_schema:
        return df
    cast_exprs: list[pl.Expr] = []
    for name, target_dt in target_schema.items():
        cur_dt = df.schema[name]
        if cur_dt == target_dt:
            cast_exprs.append(pl.col(name))
        elif cur_dt == pl.Boolean and target_dt == pl.String:
            cast_exprs.append(
                pl.when(pl.col(name))
                .then(pl.lit("True"))
                .when(~pl.col(name))
                .then(pl.lit("False"))
                .otherwise(None)
                .alias(name)
            )
        else:
            cast_exprs.append(pl.col(name).cast(target_dt, strict=False))
    return df.select(cast_exprs)


def _safe_remove_temp_file(temp_store: TempStore, path: Path | None) -> None:
    """Deterministically unlink a scratch IPC file, retrying once after GC on Windows."""
    if path is None:
        return
    try:
        temp_store.remove_file(path)
    except PermissionError:
        gc.collect()
        temp_store.remove_file(path)


class _KeyIpcSpillWriter:
    """Streams normalized key DataFrames to a physically spilled LZ4 Arrow IPC scratch file.

    Handles defensive mid-stream schema widening (e.g. `Int64 -> String`) transparently
    without ever keeping more than one 65k batch in memory.
    """

    def __init__(
        self,
        temp_store: TempStore,
        prefix: str,
        initial_schema: dict[str, pl.DataType],
    ) -> None:
        self._temp_store = temp_store
        self._prefix = prefix
        self._schema: dict[str, pl.DataType] = dict(initial_schema)
        self._path: Path = temp_store.next_path(prefix=prefix, suffix=".arrow")
        self._pa_schema: pa.Schema | None = None
        self._writer: ManagedIpcWriter | None = None
        self._rows_written: int = 0

    @property
    def path(self) -> Path:
        return self._path

    @property
    def schema(self) -> dict[str, pl.DataType]:
        return self._schema

    @property
    def rows_written(self) -> int:
        return self._rows_written

    def _widen_schema(self, new_schema: dict[str, pl.DataType], cancel: CancelToken | None) -> None:
        old_path = self._path
        old_writer = self._writer
        if old_writer is None:
            self._schema = dict(new_schema)
            return

        old_writer.close()
        self._writer = None
        self._schema = dict(new_schema)

        new_path = self._temp_store.next_path(prefix=self._prefix, suffix=".arrow")
        new_writer: ManagedIpcWriter | None = None
        new_pa_schema: pa.Schema | None = None
        try:
            reader = self._temp_store.open_reader(old_path)
            for b_idx in range(reader.num_record_batches):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                rb = reader.get_batch(b_idx)
                batch_df = pl.from_arrow(rb)
                if not isinstance(batch_df, pl.DataFrame):
                    continue
                aligned = _align_frame_to_schema(batch_df, self._schema)
                tbl = aligned.to_arrow()
                if new_writer is None:
                    new_pa_schema = tbl.schema
                    new_writer = self._temp_store.create_writer(
                        new_path, new_pa_schema, force_disk=True
                    )
                for out_rb in tbl.to_batches():
                    new_writer.write_batch(out_rb)
        except BaseException:
            if new_writer is not None:
                new_writer.abort()
            else:
                _safe_remove_temp_file(self._temp_store, new_path)
            _safe_remove_temp_file(self._temp_store, old_path)
            raise

        _safe_remove_temp_file(self._temp_store, old_path)
        self._path = new_path
        self._pa_schema = new_pa_schema
        self._writer = new_writer

    def write_frame(self, df: pl.DataFrame, cancel: CancelToken | None = None) -> None:
        if df.height == 0:
            return
        # Check if any column requires widening to String compared to current spill schema
        widened: dict[str, pl.DataType] | None = None
        for col_name, target_dt in self._schema.items():
            if col_name == "__row_id__":
                continue
            cur_dt = df.schema[col_name]
            if cur_dt != target_dt and target_dt != pl.String:
                if widened is None:
                    widened = dict(self._schema)
                widened[col_name] = pl.String()

        if widened is not None:
            self._widen_schema(widened, cancel=cancel)

        aligned = _align_frame_to_schema(df, self._schema)
        tbl = aligned.to_arrow()
        if self._writer is None:
            self._pa_schema = tbl.schema
            self._writer = self._temp_store.create_writer(
                self._path, self._pa_schema, force_disk=True
            )
        assert self._pa_schema is not None
        if tbl.schema != self._pa_schema:
            tbl = tbl.cast(self._pa_schema)
        for rb in tbl.to_batches():
            self._writer.write_batch(rb)
        self._rows_written += df.height

    def close(self) -> Path:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        return self._path

    def abort(self) -> None:
        if self._writer is not None:
            self._writer.abort()
            self._writer = None
        else:
            _safe_remove_temp_file(self._temp_store, self._path)


def _update_date_samples(
    key_df: pl.DataFrame,
    string_sort_col_ids: Sequence[str],
    date_samples: dict[str, list[str]],
    limit: int = 200,
) -> None:
    """Collect up to `limit` non-empty trimmed string samples per sort column in streaming order."""
    for cid in string_sort_col_ids:
        samples = date_samples[cid]
        need = limit - len(samples)
        if need <= 0:
            continue
        if key_df.schema.get(cid) != pl.String:
            continue
        col_s = key_df.get_column(cid).drop_nulls()
        if len(col_s) == 0:
            continue
        non_empty = col_s.filter(col_s.str.strip_chars() != "").head(need).to_list()
        if non_empty:
            samples.extend(non_empty)


def _build_sort_expressions(
    sorts: Sequence[SortSpec],
    col_map: Mapping[str, ColumnRef],
    schema: Mapping[str, pl.DataType],
    date_samples: Mapping[str, list[str]],
) -> tuple[list[pl.Expr], list[bool], list[bool]]:
    """Build identical Polars sort expressions for both RAM-First and Out-of-Core paths."""
    sort_exprs: list[pl.Expr] = []
    descending_flags: list[bool] = []
    nulls_last_flags: list[bool] = []
    for spec in sorts:
        col_dtype = schema[spec.col_id]
        orig_dtype = col_map[spec.col_id].dtype
        if orig_dtype in (pl.Int64, pl.Float64):
            if col_dtype in (pl.Int64, pl.Float64):
                sort_exprs.append(pl.col(spec.col_id))
            else:
                sort_exprs.append(build_parse_float_expr(pl.col(spec.col_id)))
        elif col_dtype == pl.String:
            date_sort_mode = detect_date_sort_mode(date_samples.get(spec.col_id, []))
            if date_sort_mode is not None:
                sort_exprs.append(
                    build_parse_datetime_expr(spec.col_id, date_sort_mode).dt.epoch("us")
                )
            else:
                sort_exprs.append(
                    pl.when(pl.col(spec.col_id) == "")
                    .then(None)
                    .otherwise(pl.col(spec.col_id))
                )
        else:
            sort_exprs.append(pl.col(spec.col_id))
        descending_flags.append(spec.descending)
        nulls_last_flags.append(spec.nulls_last)
    return sort_exprs, descending_flags, nulls_last_flags


def _build_le_cutoff_expr(
    key_cols: Sequence[str],
    dtypes: Sequence[pl.DataType],
    desc_flags: Sequence[bool],
    nl_flags: Sequence[bool],
    winner_row: Mapping[str, Any],
) -> pl.Expr:
    """Build an exact Polars lexicographical `<=` predicate matching Polars' sort order.

    Handles `descending`, `nulls_last`, and float `NaN` (`NaN > +inf` in Polars) identically
    to `DataFrame.sort(..., maintain_order=True)`.
    """
    lt_so_far: pl.Expr = pl.lit(False)
    eq_so_far: pl.Expr = pl.lit(True)
    for col_name, dt, desc, nl in zip(key_cols, dtypes, desc_flags, nl_flags, strict=True):
        w = winner_row[col_name]
        col = pl.col(col_name)
        if w is None:
            is_eq = col.is_null()
            is_lt = col.is_not_null() if nl else pl.lit(False)
        elif dt in (pl.Float32, pl.Float64) and isinstance(w, float) and math.isnan(w):
            is_eq = col.is_nan().fill_null(False)
            if desc:
                val_lt = pl.lit(False)
            else:
                val_lt = col.is_not_null() & (~col.is_nan().fill_null(False))
            is_lt = val_lt if nl else (col.is_null() | val_lt)
        elif dt in (pl.Float32, pl.Float64):
            not_nan = ~col.is_nan().fill_null(False)
            is_eq = not_nan & (col == pl.lit(w)).fill_null(False)
            if desc:
                val_lt = col.is_nan().fill_null(False) | (col > pl.lit(w)).fill_null(False)
            else:
                val_lt = not_nan & (col < pl.lit(w)).fill_null(False)
            is_lt = val_lt if nl else (col.is_null() | val_lt)
        else:
            is_eq = (col == pl.lit(w)).fill_null(False)
            val_lt = (
                (col > pl.lit(w)).fill_null(False)
                if desc
                else (col < pl.lit(w)).fill_null(False)
            )
            is_lt = val_lt if nl else (col.is_null() | val_lt)
        lt_so_far = lt_so_far | (eq_so_far & is_lt)
        eq_so_far = eq_so_far & is_eq
    return lt_so_far | eq_so_far


def _prepare_run_frame(
    frames: Sequence[pl.DataFrame],
    seq_offsets: Sequence[int],
    target_schema: Mapping[str, pl.DataType],
    sort_exprs: Sequence[pl.Expr],
    key_names: Sequence[str],
    desc_flags: Sequence[bool],
    nl_flags: Sequence[bool],
) -> pl.DataFrame:
    """Concatenate, attach monotonic `__seq__`, compute normalized sort keys, and sort one run."""
    parts: list[pl.DataFrame] = []
    for f, seq_start in zip(frames, seq_offsets, strict=True):
        aligned = _align_frame_to_schema(f, target_schema)
        seq_arr = np.arange(seq_start, seq_start + aligned.height, dtype=np.uint32)
        select_exprs = [
            pl.col("__row_id__"),
            pl.Series("__seq__", seq_arr, dtype=pl.UInt32),
            *[expr.alias(kname) for expr, kname in zip(sort_exprs, key_names, strict=True)],
        ]
        parts.append(aligned.select(select_exprs))
    combined = parts[0] if len(parts) == 1 else pl.concat(parts, rechunk=False)
    del parts
    return combined.sort(
        by=[*key_names, "__seq__"],
        descending=[*desc_flags, False],
        nulls_last=[*nl_flags, True],
    )


def _write_sorted_run_to_disk(
    run_df: pl.DataFrame,
    temp_store: TempStore,
    expected_pa_schema: pa.Schema | None,
) -> tuple[Path, pa.Schema]:
    """Write one sorted run to an LZ4 Arrow IPC file in `RUN_MERGE_BATCH_ROWS` chunks."""
    run_path = temp_store.next_path(prefix="sort_run", suffix=".arrow")
    tbl = run_df.to_arrow()
    if expected_pa_schema is not None and tbl.schema != expected_pa_schema:
        tbl = tbl.cast(expected_pa_schema)
    pa_schema = expected_pa_schema if expected_pa_schema is not None else tbl.schema
    with temp_store.create_writer(run_path, pa_schema, force_disk=True) as writer:
        for rb in tbl.to_batches(max_chunksize=RUN_MERGE_BATCH_ROWS):
            writer.write_batch(rb)
    return run_path, pa_schema


def _iter_merged_run_frames(
    run_paths: Sequence[Path],
    key_names: Sequence[str],
    desc_flags: Sequence[bool],
    nl_flags: Sequence[bool],
    temp_store: TempStore,
    cancel: CancelToken | None = None,
) -> Iterator[pl.DataFrame]:
    """Stream sorted `pl.DataFrame` blocks from `<= MAX_MERGE_FAN_IN` sorted Arrow IPC runs."""
    full_keys = [*key_names, "__seq__"]
    full_desc = [*desc_flags, False]
    full_nl = [*nl_flags, True]
    n_runs = len(run_paths)
    if n_runs == 0:
        return

    readers = [temp_store.open_reader(p) for p in run_paths]
    next_batch = [0] * n_runs
    bufs: list[pl.DataFrame | None] = [None] * n_runs

    def _refill(r: int) -> None:
        if next_batch[r] < readers[r].num_record_batches:
            rb = readers[r].get_batch(next_batch[r])
            next_batch[r] += 1
            df_b = pl.from_arrow(rb)
            bufs[r] = df_b if isinstance(df_b, pl.DataFrame) else None
        else:
            bufs[r] = None
            _safe_remove_temp_file(temp_store, run_paths[r])

    for r in range(n_runs):
        if cancel is not None:
            cancel.raise_if_cancelled()
        _refill(r)

    first_non_empty = next((b for b in bufs if b is not None and b.height > 0), None)
    if first_non_empty is None:
        return
    full_dtypes = [first_non_empty.schema[c] for c in full_keys]

    while True:
        if cancel is not None:
            cancel.raise_if_cancelled()
        active = [
            r
            for r in range(n_runs)
            if (buf := bufs[r]) is not None and buf.height > 0
        ]
        if not active:
            break
        if len(active) == 1:
            r0 = active[0]
            b0 = bufs[r0]
            assert b0 is not None
            yield b0
            _refill(r0)
            continue

        tail_frames: list[pl.DataFrame] = []
        for r in active:
            buf_r = bufs[r]
            if buf_r is not None:
                tail_frames.append(
                    buf_r.tail(1).with_columns(pl.lit(r, dtype=pl.Int32).alias("__run__"))
                )
        tails = pl.concat(tail_frames)
        winner_df = tails.sort(
            by=full_keys,
            descending=full_desc,
            nulls_last=full_nl,
        ).head(1)
        win_r = int(winner_df["__run__"][0])
        win_row = {c: winner_df[c][0] for c in full_keys}
        mask_expr = _build_le_cutoff_expr(full_keys, full_dtypes, full_desc, full_nl, win_row)

        parts: list[pl.DataFrame] = []
        for r in active:
            buf_r = bufs[r]
            assert buf_r is not None
            if r == win_r:
                parts.append(buf_r)
                _refill(r)
            else:
                # O(1) skip if run head is already strictly greater than cutoff
                if not bool(buf_r.head(1).select(mask_expr).item()):
                    continue
                take_len = int(buf_r.select(mask_expr.sum()).item())
                if take_len > 0:
                    parts.append(buf_r.head(take_len))
                    if take_len >= buf_r.height:
                        _refill(r)
                    else:
                        bufs[r] = buf_r.slice(take_len)

        if len(parts) == 1:
            yield parts[0]
        else:
            merged = pl.concat(parts, rechunk=False).sort(
                by=full_keys,
                descending=full_desc,
                nulls_last=full_nl,
            )
            yield merged
            del merged
        del parts


def _merge_sorted_runs_to_row_ids(
    run_paths: list[Path],
    key_names: Sequence[str],
    desc_flags: Sequence[bool],
    nl_flags: Sequence[bool],
    temp_store: TempStore,
    write_row_ids_fn: Callable[[Iterable[np.ndarray]], tuple[Path, int]],
    cancel: CancelToken | None = None,
    max_fan_in: int = MAX_MERGE_FAN_IN,
) -> tuple[Path, int]:
    """Multi-pass Min-Max Block Merge over `K` sorted Arrow IPC runs with bounded fan-in & RAM."""
    fan_in = max(2, int(max_fan_in))
    active_runs: list[Path] = list(run_paths)
    intermediate_paths: list[Path] = []

    try:
        with ExitStack() as pin_stack:
            if active_runs:
                pin_stack.enter_context(temp_store.pin_paths(*active_runs))

            # Reduce run fan-in in multi-pass batches so open FD & RAM stay bounded
            while len(active_runs) > fan_in:
                next_runs: list[Path] = []
                for start in range(0, len(active_runs), fan_in):
                    group = active_runs[start : start + fan_in]
                    if len(group) == 1:
                        next_runs.append(group[0])
                        continue
                    out_path = temp_store.next_path(prefix="sort_run", suffix=".arrow")
                    intermediate_paths.append(out_path)
                    pin_stack.enter_context(temp_store.pin_paths(out_path))
                    writer: ManagedIpcWriter | None = None
                    out_schema: pa.Schema | None = None
                    try:
                        for frame in _iter_merged_run_frames(
                            group, key_names, desc_flags, nl_flags, temp_store, cancel=cancel
                        ):
                            if frame.height == 0:
                                continue
                            tbl = frame.to_arrow()
                            if writer is None:
                                out_schema = tbl.schema
                                writer = temp_store.create_writer(
                                    out_path, out_schema, force_disk=True
                                )
                            elif out_schema is not None and tbl.schema != out_schema:
                                tbl = tbl.cast(out_schema)
                            for rb in tbl.to_batches(max_chunksize=RUN_MERGE_BATCH_ROWS):
                                writer.write_batch(rb)
                        if writer is not None:
                            writer.close()
                            writer = None
                            next_runs.append(out_path)
                    except BaseException:
                        if writer is not None:
                            writer.abort()
                        raise
                    finally:
                        for gp in group:
                            _safe_remove_temp_file(temp_store, gp)
                active_runs = next_runs

            def _merged_chunks() -> Iterator[np.ndarray]:
                for frame in _iter_merged_run_frames(
                    active_runs, key_names, desc_flags, nl_flags, temp_store, cancel=cancel
                ):
                    if frame.height > 0:
                        yield frame["__row_id__"].to_numpy().astype(np.uint32, copy=False)

            return write_row_ids_fn(_merged_chunks())
    finally:
        for rp in (*run_paths, *intermediate_paths):
            _safe_remove_temp_file(temp_store, rp)
        pa.default_memory_pool().release_unused()


def sort_key_batches_hybrid(
    key_batches: Iterable[pl.DataFrame],
    sorts: Sequence[SortSpec],
    sort_col_ids: Sequence[str],
    col_map: Mapping[str, ColumnRef],
    overlay: EditOverlay,
    temp_store: TempStore,
    write_row_ids_fn: Callable[[Iterable[np.ndarray]], tuple[Path, int]],
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    ooc_threshold_bytes: int | None = None,
    ooc_strategy: Literal["auto", "polars_ooc", "run_merge"] = "auto",
) -> tuple[Path, int, bool]:
    """Sort streamed key batches via RAM-First, Polars 2.2 OOC, or bounded-RAM Run-Merge.

    - Within `spill_threshold`: RAM-First Fast-Path (0 bytes Temp-Disk I/O).
    - On budget overflow:
      - `"eco"` profile (or `ooc_strategy="run_merge"`): bounded-RAM `TempStore` sorted runs
        + Polars Min-Max Block Merge (keeps continuous Peak-RSS tightly bounded even on 10M+
        long-text rows without Polars' 16-thread pipeline prefetch spike).
      - `"auto"` / `"turbo"` profiles (or `ooc_strategy="polars_ooc"`): Polars 2.2 streaming
        `pl.scan_ipc(...)` + `.sort(..., maintain_order=True)` + `.collect_batches(...)`.

    Returns `(view_row_ids_path, visible_count, used_out_of_core)`.
    """
    if temp_store.memory_mode == "eco":
        temp_store.evict_read_cache()
    spill_threshold = compute_ooc_key_budget_bytes(temp_store, override_bytes=ooc_threshold_bytes)
    unified_schema = predict_unified_key_schema(sort_col_ids, col_map, overlay)

    string_sort_col_ids = [
        cid for cid in sort_col_ids if col_map[cid].dtype not in (pl.Int64, pl.Float64)
    ]
    date_samples: dict[str, list[str]] = {cid: [] for cid in string_sort_col_ids}

    ram_frames: list[pl.DataFrame] = []
    ram_seq_offsets: list[int] = []
    ram_bytes = 0
    total_key_rows = 0

    spill_mode: Literal["none", "polars_ooc", "run_merge"] = "none"
    spill_writer: _KeyIpcSpillWriter | None = None

    # State for bounded-RAM TempStore Run-Merge mode
    run_paths: list[Path] = []
    run_pa_schema: pa.Schema | None = None
    run_key_names: list[str] = [f"__k{i}__" for i in range(len(sorts))]
    run_sort_exprs: list[pl.Expr] = []
    run_desc_flags: list[bool] = []
    run_nl_flags: list[bool] = []
    eff_threshold = spill_threshold if spill_threshold > 0 else ECO_RUN_MERGE_TARGET_BYTES
    run_target_bytes = max(1, min(ECO_RUN_MERGE_TARGET_BYTES, eff_threshold))

    def _can_use_run_merge() -> bool:
        if ooc_strategy == "polars_ooc":
            return False
        if ooc_strategy == "auto" and temp_store.memory_mode != "eco":
            return False
        # Require a full 200-value sample in auto/eco mode so date sort detection matches RAM path
        min_samples = 200 if ooc_strategy == "auto" else 1
        for cid in string_sort_col_ids:
            if len(date_samples[cid]) < min_samples:
                return False
        return True

    def _flush_current_run() -> None:
        nonlocal ram_bytes, run_pa_schema
        if not ram_frames:
            return
        run_df = _prepare_run_frame(
            ram_frames,
            ram_seq_offsets,
            unified_schema,
            run_sort_exprs,
            run_key_names,
            run_desc_flags,
            run_nl_flags,
        )
        ram_frames.clear()
        ram_seq_offsets.clear()
        ram_bytes = 0
        rp, run_pa_schema = _write_sorted_run_to_disk(run_df, temp_store, run_pa_schema)
        del run_df
        pa.default_memory_pool().release_unused()
        run_paths.append(rp)

    try:
        for key_df in key_batches:
            if cancel is not None:
                cancel.raise_if_cancelled()
            if key_df.height == 0:
                continue

            _update_date_samples(key_df, string_sort_col_ids, date_samples)
            batch_seq_start = total_key_rows
            total_key_rows += key_df.height
            batch_bytes = int(key_df.estimated_size())

            if spill_mode == "none":
                if ram_bytes + batch_bytes > spill_threshold:
                    temp_store.evict_read_cache()
                    if _can_use_run_merge():
                        spill_mode = "run_merge"
                        run_sort_exprs, run_desc_flags, run_nl_flags = _build_sort_expressions(
                            sorts, col_map, unified_schema, date_samples
                        )
                        if ram_frames:
                            _flush_current_run()
                        ram_frames.append(key_df)
                        ram_seq_offsets.append(batch_seq_start)
                        ram_bytes += batch_bytes
                        if ram_bytes >= run_target_bytes:
                            _flush_current_run()
                    else:
                        spill_mode = "polars_ooc"
                        spill_writer = _KeyIpcSpillWriter(
                            temp_store=temp_store,
                            prefix="sort_keys",
                            initial_schema=unified_schema,
                        )
                        for prev_df in ram_frames:
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            spill_writer.write_frame(prev_df, cancel=cancel)
                        ram_frames.clear()
                        ram_seq_offsets.clear()
                        ram_bytes = 0
                        spill_writer.write_frame(key_df, cancel=cancel)
                else:
                    ram_frames.append(key_df)
                    ram_seq_offsets.append(batch_seq_start)
                    ram_bytes += batch_bytes
            elif spill_mode == "run_merge":
                ram_frames.append(key_df)
                ram_seq_offsets.append(batch_seq_start)
                ram_bytes += batch_bytes
                if ram_bytes >= run_target_bytes:
                    _flush_current_run()
            else:
                assert spill_writer is not None
                spill_writer.write_frame(key_df, cancel=cancel)
    except BaseException:
        if spill_writer is not None:
            spill_writer.abort()
        for rp in run_paths:
            _safe_remove_temp_file(temp_store, rp)
        raise

    if cancel is not None and cancel.is_cancelled:
        if spill_writer is not None:
            spill_writer.abort()
        for rp in run_paths:
            _safe_remove_temp_file(temp_store, rp)
        cancel.raise_if_cancelled()

    if total_key_rows == 0:
        if spill_writer is not None:
            spill_writer.abort()
        for rp in run_paths:
            _safe_remove_temp_file(temp_store, rp)
        view_path, visible_count = write_row_ids_fn(())
        return view_path, visible_count, False

    progress(75, t("engine.operations.sorting_keys"))

    # Path A: RAM-First Fast-Path (0 bytes Temp-Disk I/O within budget)
    if spill_mode == "none":
        target_schema: dict[str, pl.DataType] = {"__row_id__": pl.UInt32()}
        for cid in sort_col_ids:
            dtypes = {f.schema[cid] for f in ram_frames}
            target_schema[cid] = pl.String() if len(dtypes) > 1 else next(iter(dtypes))

        aligned_frames = [_align_frame_to_schema(f, target_schema) for f in ram_frames]
        combined = pl.concat(aligned_frames, rechunk=False)
        del ram_frames, ram_seq_offsets, aligned_frames

        sort_exprs, desc_flags, nl_flags = _build_sort_expressions(
            sorts, col_map, combined.schema, date_samples
        )
        sorted_ids = combined.sort(
            by=sort_exprs,
            descending=desc_flags,
            nulls_last=nl_flags,
            maintain_order=True,
        )["__row_id__"].to_numpy()
        del combined

        progress(90, t("engine.operations.writing_sorted_index"))

        def _ram_sorted_chunks() -> Iterator[np.ndarray]:
            total_sorted = int(sorted_ids.size)
            for off in range(0, total_sorted, BATCH_SIZE):
                yield sorted_ids[off : off + BATCH_SIZE].astype(np.uint32, copy=False)

        view_path, visible_count = write_row_ids_fn(_ram_sorted_chunks())
        return view_path, visible_count, False

    # Path B: Bounded-RAM TempStore Run-Merge (eco profile / tight RAM)
    if spill_mode == "run_merge":
        try:
            _flush_current_run()
            progress(85, t("engine.operations.writing_sorted_index"))
            view_path, visible_count = _merge_sorted_runs_to_row_ids(
                run_paths=run_paths,
                key_names=run_key_names,
                desc_flags=run_desc_flags,
                nl_flags=run_nl_flags,
                temp_store=temp_store,
                write_row_ids_fn=write_row_ids_fn,
                cancel=cancel,
            )
            return view_path, visible_count, True
        except BaseException:
            for rp in run_paths:
                _safe_remove_temp_file(temp_store, rp)
            raise

    # Path C: Polars 2.2 Out-of-Core Streaming Sort over spilled Arrow IPC file
    assert spill_writer is not None
    keys_path = spill_writer.close()
    final_schema = spill_writer.schema
    lf: pl.LazyFrame | None = None
    query: pl.LazyFrame | None = None
    try:
        with temp_store.pin_paths(keys_path):
            sort_exprs, desc_flags, nl_flags = _build_sort_expressions(
                sorts, col_map, final_schema, date_samples
            )
            lf = scan_ipc_no_mmap(keys_path)
            query = lf.sort(
                by=sort_exprs,
                descending=desc_flags,
                nulls_last=nl_flags,
                maintain_order=True,
            ).select("__row_id__")

            progress(90, t("engine.operations.writing_sorted_index"))

            def _ooc_sorted_chunks() -> Iterator[np.ndarray]:
                assert query is not None
                batch_iter = iter(
                    query.collect_batches(
                        chunk_size=BATCH_SIZE,
                        maintain_order=True,
                        lazy=True,
                        engine="streaming",
                    )
                )
                try:
                    for out_df in batch_iter:
                        if cancel is not None:
                            cancel.raise_if_cancelled()
                        if out_df.height > 0:
                            yield out_df["__row_id__"].to_numpy().astype(np.uint32, copy=False)
                finally:
                    del batch_iter

            view_path, visible_count = write_row_ids_fn(_ooc_sorted_chunks())
            return view_path, visible_count, True
    finally:
        query = None
        lf = None
        _safe_remove_temp_file(temp_store, keys_path)
        pa.default_memory_pool().release_unused()


def deduplicate_key_batches_hybrid(
    key_batches: Iterable[pl.DataFrame],
    target_ids: Sequence[str],
    keep: Literal["first", "last"],
    total_base: int,
    col_map: Mapping[str, ColumnRef],
    overlay: EditOverlay,
    temp_store: TempStore,
    write_row_ids_fn: Callable[[Iterable[np.ndarray]], tuple[Path, int]],
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    ooc_threshold_bytes: int | None = None,
) -> tuple[Path | None, int, bool]:
    """Deduplicate streamed `(__row_id__, *target_ids)` batches via RAM-First or Polars 2.2 OOC.

    Returns `(new_base_row_ids_path_or_None, surviving_count, used_out_of_core)`.
    When zero duplicates are removed, returns `(None, total_base, used_out_of_core)`.
    """
    if temp_store.memory_mode == "eco":
        temp_store.evict_read_cache()
    spill_threshold = compute_ooc_key_budget_bytes(temp_store, override_bytes=ooc_threshold_bytes)
    unified_schema = predict_unified_key_schema(target_ids, col_map, overlay)

    ram_frames: list[pl.DataFrame] = []
    ram_bytes = 0
    total_seen = 0
    spill_writer: _KeyIpcSpillWriter | None = None

    try:
        for key_df in key_batches:
            if cancel is not None:
                cancel.raise_if_cancelled()
            if key_df.height == 0:
                continue
            total_seen += key_df.height

            if spill_writer is None:
                batch_bytes = int(key_df.estimated_size())
                if ram_bytes + batch_bytes > spill_threshold:
                    temp_store.evict_read_cache()
                    spill_writer = _KeyIpcSpillWriter(
                        temp_store=temp_store,
                        prefix="dedup_keys",
                        initial_schema=unified_schema,
                    )
                    for prev_df in ram_frames:
                        if cancel is not None:
                            cancel.raise_if_cancelled()
                        spill_writer.write_frame(prev_df, cancel=cancel)
                    ram_frames.clear()
                    ram_bytes = 0
                    spill_writer.write_frame(key_df, cancel=cancel)
                else:
                    ram_frames.append(key_df)
                    ram_bytes += batch_bytes
            else:
                spill_writer.write_frame(key_df, cancel=cancel)
    except BaseException:
        if spill_writer is not None:
            spill_writer.abort()
        raise

    if cancel is not None and cancel.is_cancelled:
        if spill_writer is not None:
            spill_writer.abort()
        cancel.raise_if_cancelled()

    if total_seen == 0:
        if spill_writer is not None:
            spill_writer.abort()
        return None, 0, False

    progress(80, t("engine.operations.dedup_removing"))

    # Path A: RAM-First Fast-Path
    if spill_writer is None:
        target_schema: dict[str, pl.DataType] = {"__row_id__": pl.UInt32()}
        for cid in target_ids:
            dtypes = {f.schema[cid] for f in ram_frames}
            target_schema[cid] = pl.String() if len(dtypes) > 1 else next(iter(dtypes))

        aligned = [_align_frame_to_schema(f, target_schema) for f in ram_frames]
        combined = pl.concat(aligned, rechunk=False)
        del ram_frames, aligned

        unique_ids = combined.unique(
            subset=list(target_ids),
            keep=keep,
            maintain_order=True,
        )["__row_id__"].to_numpy()
        del combined

        surviving_count = int(unique_ids.size)
        if surviving_count == total_base:
            return None, surviving_count, False

        def _ram_unique_chunks() -> Iterator[np.ndarray]:
            for off in range(0, surviving_count, BATCH_SIZE):
                yield unique_ids[off : off + BATCH_SIZE].astype(np.uint32, copy=False)

        new_base_path, written_base = write_row_ids_fn(_ram_unique_chunks())
        return new_base_path, written_base, False

    # Path B: Polars 2.2 Out-of-Core Streaming Unique over spilled Arrow IPC file
    keys_path = spill_writer.close()
    lf: pl.LazyFrame | None = None
    query: pl.LazyFrame | None = None
    try:
        with temp_store.pin_paths(keys_path):
            lf = scan_ipc_no_mmap(keys_path)
            query = lf.unique(
                subset=list(target_ids),
                keep=keep,
                maintain_order=True,
            ).select("__row_id__")

            def _ooc_unique_chunks() -> Iterator[np.ndarray]:
                assert query is not None
                batch_iter = iter(
                    query.collect_batches(
                        chunk_size=BATCH_SIZE,
                        maintain_order=True,
                        lazy=True,
                        engine="streaming",
                    )
                )
                try:
                    for out_df in batch_iter:
                        if cancel is not None:
                            cancel.raise_if_cancelled()
                        if out_df.height > 0:
                            yield out_df["__row_id__"].to_numpy().astype(np.uint32, copy=False)
                finally:
                    del batch_iter

            new_base_path, written_base = write_row_ids_fn(_ooc_unique_chunks())
            if written_base == total_base:
                _safe_remove_temp_file(temp_store, new_base_path)
                return None, written_base, True
            return new_base_path, written_base, True
    finally:
        query = None
        lf = None
        _safe_remove_temp_file(temp_store, keys_path)
        pa.default_memory_pool().release_unused()
