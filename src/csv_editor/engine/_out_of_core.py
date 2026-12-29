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

from csv_editor.engine._arrow_utils import (
    write_row_id_chunks,
    write_view_row_id_chunks_with_base_idx,
)
from csv_editor.engine.dates import build_parse_datetime_expr, detect_date_sort_mode
from csv_editor.engine.numbers import build_parse_float_expr, build_parse_int_expr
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
ECO_DEDUP_PARTITION_TARGET_BYTES: int = 24 * 1024 * 1024
MAX_HASH_PARTITIONS: int = 64
RUN_MERGE_BATCH_ROWS: int = 32_768
RUN_MERGE_TARGET_CHUNK_BYTES: int = 1_536 * 1024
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
        # Check if any column requires widening compared to current spill schema.
        # All-null (`pl.Null`) batches keep the existing target dtype instead of widening to String.
        widened: dict[str, pl.DataType] | None = None
        for col_name, target_dt in self._schema.items():
            if col_name in ("__row_id__", "__base_row_idx__"):
                continue
            cur_dt = df.schema[col_name]
            if cur_dt == pl.Null:
                continue
            if target_dt == pl.Null:
                if widened is None:
                    widened = dict(self._schema)
                widened[col_name] = cur_dt
            elif cur_dt != target_dt and target_dt != pl.String:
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
                sort_exprs.append(
                    build_parse_float_expr(pl.col(spec.col_id), allow_large_int_as_float=True)
                )
                if orig_dtype == pl.Int64:
                    # Exact Int64 tie-breaker preserves > 2^53 order on widened Int64 columns.
                    sort_exprs.append(build_parse_int_expr(pl.col(spec.col_id)))
                    descending_flags.append(spec.descending)
                    nulls_last_flags.append(spec.nulls_last)
        elif col_dtype == pl.String:
            date_sort_mode = detect_date_sort_mode(date_samples.get(spec.col_id, []))
            if date_sort_mode is not None:
                sort_exprs.append(
                    build_parse_datetime_expr(spec.col_id, date_sort_mode).dt.epoch("us")
                )
            else:
                sort_exprs.append(
                    pl.when(pl.col(spec.col_id).str.strip_chars() == "")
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


def _compute_run_chunk_rows(df: pl.DataFrame) -> int:
    """Target ~1.5 MB per run buffer chunk (capped at `RUN_MERGE_BATCH_ROWS`)."""
    if df.height <= 0:
        return RUN_MERGE_BATCH_ROWS
    avg_row_bytes = max(16.0, float(df.estimated_size()) / float(df.height))
    target_rows = int(RUN_MERGE_TARGET_CHUNK_BYTES // avg_row_bytes)
    return max(256, min(RUN_MERGE_BATCH_ROWS, target_rows))


def _scalar_sort_cmp(a: Any, b: Any, dt: pl.DataType, desc: bool, nl: bool) -> int:
    """Compare scalar `a` vs `b` matching Polars sort order (`-1` if `a < b`, `0`, `+1`)."""
    if a is None:
        if b is None:
            return 0
        return 1 if nl else -1
    if b is None:
        return -1 if nl else 1
    if dt in (pl.Float32, pl.Float64):
        a_nan = isinstance(a, float) and math.isnan(a)
        b_nan = isinstance(b, float) and math.isnan(b)
        if a_nan:
            if b_nan:
                return 0
            return -1 if desc else 1
        if b_nan:
            return 1 if desc else -1
    if a == b:
        return 0
    if a < b:
        return 1 if desc else -1
    return -1 if desc else 1


def _row_le_winner(
    cols: Sequence[pl.Series],
    row_idx: int,
    win_vals: Sequence[Any],
    dtypes: Sequence[pl.DataType],
    desc_flags: Sequence[bool],
    nl_flags: Sequence[bool],
) -> bool:
    """Return True iff row `row_idx` sorts `<= win_vals` under Polars sort order."""
    for s, w, dt, desc, nl in zip(cols, win_vals, dtypes, desc_flags, nl_flags, strict=True):
        c = _scalar_sort_cmp(s[row_idx], w, dt, desc, nl)
        if c != 0:
            return c < 0
    return True


def _find_le_cutoff_len(
    buf_r: pl.DataFrame,
    full_keys: Sequence[str],
    full_dtypes: Sequence[pl.DataType],
    full_desc: Sequence[bool],
    full_nl: Sequence[bool],
    win_row: Mapping[str, Any],
) -> int:
    """Find number of leading rows in sorted `buf_r` that are `<= win_row` in `O(log N)`."""
    n = buf_r.height
    if n == 0:
        return 0

    cols = [buf_r[c] for c in full_keys]
    win_vals = [win_row[c] for c in full_keys]

    # O(1) endpoint checks
    if not _row_le_winner(cols, 0, win_vals, full_dtypes, full_desc, full_nl):
        return 0
    if _row_le_winner(cols, n - 1, win_vals, full_dtypes, full_desc, full_nl):
        return n

    # Fast Rust search_sorted path for single ascending non-null key + __seq__ tie-breaker
    if len(full_keys) == 2 and not full_desc[0]:
        s0 = cols[0]
        dt0 = full_dtypes[0]
        w0 = win_vals[0]
        if w0 is not None and s0.null_count() == 0:
            is_clean_float = True
            if dt0 in (pl.Float32, pl.Float64):
                if (isinstance(w0, float) and math.isnan(w0)) or bool(s0.is_nan().any()):
                    is_clean_float = False
            if is_clean_float:
                left = int(s0.search_sorted(w0, side="left"))
                right = int(s0.search_sorted(w0, side="right"))
                if left == right:
                    return left
                seq_slice = cols[1].slice(left, right - left)
                return left + int(seq_slice.search_sorted(win_vals[1], side="right"))

    # General O(log N) binary search across all dtypes / descending / nulls / NaN / multi-keys
    lo = 1
    hi = n - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if _row_le_winner(cols, mid, win_vals, full_dtypes, full_desc, full_nl):
            lo = mid + 1
        else:
            hi = mid
    return lo


def _write_sorted_run_to_disk(
    run_df: pl.DataFrame,
    temp_store: TempStore,
    expected_pa_schema: pa.Schema | None,
) -> tuple[Path, pa.Schema]:
    """Write one sorted run to an LZ4 Arrow IPC file in byte-bounded chunks (~1.5 MB)."""
    run_path = temp_store.next_path(prefix="sort_run", suffix=".arrow")
    chunk_rows = _compute_run_chunk_rows(run_df)
    tbl = run_df.to_arrow()
    if expected_pa_schema is not None and tbl.schema != expected_pa_schema:
        tbl = tbl.cast(expected_pa_schema)
    pa_schema = expected_pa_schema if expected_pa_schema is not None else tbl.schema
    with temp_store.create_writer(run_path, pa_schema, force_disk=True) as writer:
        for rb in tbl.to_batches(max_chunksize=chunk_rows):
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

        parts: list[pl.DataFrame] = []
        for r in active:
            buf_r = bufs[r]
            assert buf_r is not None
            if r == win_r:
                parts.append(buf_r)
                _refill(r)
            else:
                take_len = _find_le_cutoff_len(
                    buf_r, full_keys, full_dtypes, full_desc, full_nl, win_row
                )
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
                            for rb in tbl.to_batches(max_chunksize=_compute_run_chunk_rows(frame)):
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
    run_key_names: list[str] = []
    run_sort_exprs: list[pl.Expr] = []
    run_desc_flags: list[bool] = []
    run_nl_flags: list[bool] = []
    unresolved_date_cids: set[str] = set()
    eff_threshold = spill_threshold if spill_threshold > 0 else ECO_RUN_MERGE_TARGET_BYTES
    run_target_bytes = max(1, min(ECO_RUN_MERGE_TARGET_BYTES, eff_threshold))

    def _can_use_run_merge() -> bool:
        if ooc_strategy == "polars_ooc":
            return False
        if ooc_strategy == "auto" and temp_store.memory_mode != "eco":
            return False
        return True

    def _retype_earlier_runs_for_schema(target_schema: pa.Schema) -> None:
        """Retype earlier all-null runs when a late date sample switches a key column to Int64."""
        for r_idx, old_rp in enumerate(list(run_paths)):
            reader = temp_store.open_reader(old_rp)
            if reader.schema == target_schema:
                continue
            new_rp = temp_store.next_path(prefix="sort_run", suffix=".arrow")
            writer: ManagedIpcWriter | None = None
            try:
                writer = temp_store.create_writer(new_rp, target_schema, force_disk=True)
                for b_idx in range(reader.num_record_batches):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    rb = reader.get_batch(b_idx)
                    out_cols: list[pa.Array] = []
                    for f_idx, target_field in enumerate(target_schema):
                        src_col = rb.column(f_idx)
                        if src_col.type == target_field.type:
                            out_cols.append(src_col)
                        elif src_col.null_count == len(src_col):
                            out_cols.append(pa.nulls(len(src_col), type=target_field.type))
                        else:
                            out_cols.append(src_col.cast(target_field.type, safe=False))
                    writer.write_batch(pa.RecordBatch.from_arrays(out_cols, schema=target_schema))
                writer.close()
                writer = None
            except BaseException:
                if writer is not None:
                    writer.abort()
                else:
                    _safe_remove_temp_file(temp_store, new_rp)
                raise
            run_paths[r_idx] = new_rp
            _safe_remove_temp_file(temp_store, old_rp)

    def _refresh_run_sort_exprs_if_needed() -> None:
        nonlocal run_sort_exprs, run_desc_flags, run_nl_flags, run_key_names
        if not unresolved_date_cids:
            return
        newly_resolved = [cid for cid in unresolved_date_cids if date_samples.get(cid)]
        if not newly_resolved:
            return
        for cid in newly_resolved:
            unresolved_date_cids.discard(cid)
        run_sort_exprs, run_desc_flags, run_nl_flags = _build_sort_expressions(
            sorts, col_map, unified_schema, date_samples
        )
        run_key_names = [f"__k{i}__" for i in range(len(run_sort_exprs))]

    def _flush_current_run() -> None:
        nonlocal ram_bytes, run_pa_schema
        if not ram_frames:
            return
        _refresh_run_sort_exprs_if_needed()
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
        new_schema = run_df.to_arrow().schema
        if run_pa_schema is not None and new_schema != run_pa_schema:
            _retype_earlier_runs_for_schema(new_schema)
            run_pa_schema = new_schema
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
                        unresolved_date_cids.update(
                            cid for cid in string_sort_col_ids if not date_samples.get(cid)
                        )
                        run_sort_exprs, run_desc_flags, run_nl_flags = _build_sort_expressions(
                            sorts, col_map, unified_schema, date_samples
                        )
                        run_key_names = [f"__k{i}__" for i in range(len(run_sort_exprs))]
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
        with temp_store.pin_paths(keys_path), temp_store.polars_ooc_query():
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


def _flush_partition_buffer(
    p_idx: int,
    buffers: list[list[pl.DataFrame]],
    buf_bytes: list[int],
    writers: list[ManagedIpcWriter | None],
    paths: list[Path | None],
    part_bytes: list[int],
    temp_store: TempStore,
    pa_schema: pa.Schema | None,
) -> pa.Schema | None:
    """Flush buffered sub-frames for partition `p_idx` into its disk-backed LZ4 IPC file."""
    chunks = buffers[p_idx]
    if not chunks:
        return pa_schema
    df_out = chunks[0] if len(chunks) == 1 else pl.concat(chunks, rechunk=False)
    chunks.clear()
    buf_bytes[p_idx] = 0
    part_bytes[p_idx] += int(df_out.estimated_size())

    tbl = df_out.to_arrow()
    if pa_schema is None:
        pa_schema = tbl.schema
    elif tbl.schema != pa_schema:
        tbl = tbl.cast(pa_schema)

    writer = writers[p_idx]
    if writer is None:
        p_path = temp_store.next_path(prefix="dedup_part", suffix=".arrow")
        paths[p_idx] = p_path
        writer = temp_store.create_writer(p_path, pa_schema, force_disk=True)
        writers[p_idx] = writer
    for rb in tbl.to_batches(max_chunksize=BATCH_SIZE):
        writer.write_batch(rb)
    return pa_schema


def _deduplicate_single_partition(
    part_path: Path,
    est_bytes: int,
    target_ids: list[str],
    keep: Literal["first", "last"],
    target_part_bytes: int,
    keep_seq_mask: np.ndarray,
    temp_store: TempStore,
    cancel: CancelToken | None,
    *,
    seed: int = 0,
    depth: int = 0,
) -> None:
    """Deduplicate one hash partition `(__seq__, *target_ids)` into `keep_seq_mask`."""
    try:
        # Case 1: Fits comfortably in RAM budget -> direct Polars unique
        if est_bytes <= target_part_bytes:
            reader = temp_store.open_reader(part_path)
            frames: list[pl.DataFrame] = []
            for b_idx in range(reader.num_record_batches):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                rb = reader.get_batch(b_idx)
                df_b = pl.from_arrow(rb)
                if isinstance(df_b, pl.DataFrame) and df_b.height > 0:
                    frames.append(df_b)
            if not frames:
                return
            part_df = frames[0] if len(frames) == 1 else pl.concat(frames, rechunk=False)
            del frames
            surviving_seqs = part_df.unique(
                subset=target_ids,
                keep=keep,
                maintain_order=True,
            )["__seq__"].to_numpy()
            del part_df
            if surviving_seqs.size > 0:
                keep_seq_mask[surviving_seqs] = True
            return

        # Case 2: Oversized partition -> try one level of re-hashing with a new seed
        if depth < 2:
            sub_p = max(
                2,
                min(MAX_HASH_PARTITIONS, int(math.ceil(est_bytes / max(target_part_bytes, 1)))),
            )
            sub_paths: list[Path | None] = [None] * sub_p
            sub_writers: list[ManagedIpcWriter | None] = [None] * sub_p
            sub_bufs: list[list[pl.DataFrame]] = [[] for _ in range(sub_p)]
            sub_buf_bytes = [0] * sub_p
            sub_est_bytes = [0] * sub_p
            sub_rows = [0] * sub_p
            total_sub_rows = 0
            sub_pa_schema: pa.Schema | None = None
            flush_thresh = max(64 * 1024, min(256 * 1024, target_part_bytes // max(sub_p, 1)))
            try:
                reader = temp_store.open_reader(part_path)
                for b_idx in range(reader.num_record_batches):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    rb = reader.get_batch(b_idx)
                    df_b = pl.from_arrow(rb)
                    if not isinstance(df_b, pl.DataFrame) or df_b.height == 0:
                        continue
                    total_sub_rows += df_b.height
                    part_expr = (pl.struct(target_ids).hash(seed=seed + 1) % sub_p).alias("__p__")
                    part_col = df_b.select(part_expr).to_series()
                    split_map = df_b.with_columns(part_col).partition_by(
                        "__p__", as_dict=True, include_key=False
                    )
                    for key_tuple, sub_df in split_map.items():
                        p_idx = int(key_tuple[0])
                        sub_rows[p_idx] += sub_df.height
                        sub_bufs[p_idx].append(sub_df)
                        sub_buf_bytes[p_idx] += int(sub_df.estimated_size())
                        if sub_buf_bytes[p_idx] >= flush_thresh:
                            sub_pa_schema = _flush_partition_buffer(
                                p_idx,
                                sub_bufs,
                                sub_buf_bytes,
                                sub_writers,
                                sub_paths,
                                sub_est_bytes,
                                temp_store,
                                sub_pa_schema,
                            )
                for p_idx in range(sub_p):
                    sub_pa_schema = _flush_partition_buffer(
                        p_idx,
                        sub_bufs,
                        sub_buf_bytes,
                        sub_writers,
                        sub_paths,
                        sub_est_bytes,
                        temp_store,
                        sub_pa_schema,
                    )
                    w = sub_writers[p_idx]
                    if w is not None:
                        w.close()
                        sub_writers[p_idx] = None
            except BaseException:
                for w in sub_writers:
                    if w is not None:
                        try:
                            w.abort()
                        except Exception:
                            pass
                for sp in sub_paths:
                    _safe_remove_temp_file(temp_store, sp)
                raise

            # Free parent partition before recursing on children
            _safe_remove_temp_file(temp_store, part_path)
            pa.default_memory_pool().release_unused()

            max_child_ratio = (
                max(sub_rows) / max(total_sub_rows, 1) if total_sub_rows > 0 else 1.0
            )
            next_depth = 2 if max_child_ratio > 0.85 else (depth + 1)
            try:
                for p_idx in range(sub_p):
                    sp = sub_paths[p_idx]
                    if sp is None:
                        continue
                    _deduplicate_single_partition(
                        sp,
                        sub_est_bytes[p_idx],
                        target_ids,
                        keep,
                        target_part_bytes,
                        keep_seq_mask,
                        temp_store,
                        cancel,
                        seed=seed + 1,
                        depth=next_depth,
                    )
                    sub_paths[p_idx] = None
            finally:
                for sp in sub_paths:
                    _safe_remove_temp_file(temp_store, sp)
            return

        # Case 3: Heavy-hitter duplicate key (skew could not be split) -> incremental batch dedup
        reader = temp_store.open_reader(part_path)
        acc: pl.DataFrame | None = None
        for b_idx in range(reader.num_record_batches):
            if cancel is not None:
                cancel.raise_if_cancelled()
            rb = reader.get_batch(b_idx)
            df_b = pl.from_arrow(rb)
            if not isinstance(df_b, pl.DataFrame) or df_b.height == 0:
                continue
            b_uniq = df_b.unique(subset=target_ids, keep=keep, maintain_order=True)
            if acc is None:
                acc = b_uniq
            else:
                acc = pl.concat([acc, b_uniq], rechunk=False).unique(
                    subset=target_ids, keep=keep, maintain_order=True
                )
        if acc is not None and acc.height > 0:
            surviving_seqs = acc["__seq__"].to_numpy()
            if surviving_seqs.size > 0:
                keep_seq_mask[surviving_seqs] = True
    finally:
        _safe_remove_temp_file(temp_store, part_path)
        pa.default_memory_pool().release_unused()


def _deduplicate_hash_partitioned(
    keys_path: Path,
    total_seen: int,
    total_key_bytes: int,
    target_ids: list[str],
    keep: Literal["first", "last"],
    total_base: int,
    target_part_bytes: int,
    temp_store: TempStore,
    write_row_ids_fn: Callable[[Iterable[np.ndarray]], tuple[Path, int]],
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> tuple[Path | None, int, bool]:
    """Bounded-RAM `eco` deduplication via hash partitioning (`<= 24 MB` partitions) + `__seq__`."""
    num_parts = max(
        2,
        min(
            MAX_HASH_PARTITIONS,
            int(math.ceil(max(total_key_bytes, 1) / max(target_part_bytes, 1))),
        ),
    )
    part_paths: list[Path | None] = [None] * num_parts
    part_writers: list[ManagedIpcWriter | None] = [None] * num_parts
    part_bufs: list[list[pl.DataFrame]] = [[] for _ in range(num_parts)]
    part_buf_bytes = [0] * num_parts
    part_est_bytes = [0] * num_parts
    part_pa_schema: pa.Schema | None = None
    flush_thresh = max(64 * 1024, min(256 * 1024, target_part_bytes // max(num_parts, 1)))

    rids_path = temp_store.next_path(prefix="dedup_rids", suffix=".arrow")
    rids_schema = pa.schema([pa.field("__row_id__", pa.uint32())])
    rids_writer: ManagedIpcWriter | None = None

    try:
        with ExitStack() as pin_stack:
            pin_stack.enter_context(temp_store.pin_paths(keys_path, rids_path))
            rids_writer = temp_store.create_writer(rids_path, rids_schema, force_disk=True)

            # Pass 1: Hash-partition `keys_path` into `P` partitions & save compact `__row_id__`
            reader = temp_store.open_reader(keys_path)
            n_batches = reader.num_record_batches
            seq_cursor = 0
            for b_idx in range(n_batches):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                rb = reader.get_batch(b_idx)
                df_b = pl.from_arrow(rb)
                if not isinstance(df_b, pl.DataFrame) or df_b.height == 0:
                    continue
                n_here = df_b.height
                rids_arr = df_b["__row_id__"].to_arrow().cast(pa.uint32())
                rids_writer.write_batch(pa.RecordBatch.from_arrays([rids_arr], schema=rids_schema))

                seq_arr = np.arange(seq_cursor, seq_cursor + n_here, dtype=np.uint32)
                seq_cursor += n_here
                df_part_in = df_b.select(
                    [
                        pl.Series("__seq__", seq_arr, dtype=pl.UInt32),
                        *(pl.col(c) for c in target_ids),
                        (pl.struct(target_ids).hash(seed=0) % num_parts).alias("__p__"),
                    ]
                )
                split_map = df_part_in.partition_by("__p__", as_dict=True, include_key=False)
                for key_tuple, sub_df in split_map.items():
                    p_idx = int(key_tuple[0])
                    part_bufs[p_idx].append(sub_df)
                    part_buf_bytes[p_idx] += int(sub_df.estimated_size())
                    if part_buf_bytes[p_idx] >= flush_thresh:
                        part_pa_schema = _flush_partition_buffer(
                            p_idx,
                            part_bufs,
                            part_buf_bytes,
                            part_writers,
                            part_paths,
                            part_est_bytes,
                            temp_store,
                            part_pa_schema,
                        )
                pct = 80 + min(7, int(((b_idx + 1) * 7) // max(n_batches, 1)))
                progress(pct, t("engine.operations.dedup_removing"))

            for p_idx in range(num_parts):
                part_pa_schema = _flush_partition_buffer(
                    p_idx,
                    part_bufs,
                    part_buf_bytes,
                    part_writers,
                    part_paths,
                    part_est_bytes,
                    temp_store,
                    part_pa_schema,
                )
                w = part_writers[p_idx]
                if w is not None:
                    w.close()
                    part_writers[p_idx] = None
            rids_writer.close()
            rids_writer = None

            # Delete raw keys_path immediately before per-partition dedup
            _safe_remove_temp_file(temp_store, keys_path)
            pa.default_memory_pool().release_unused()

            # Pass 2: Deduplicate each partition (<= 24 MB) independently into `keep_seq_mask`
            keep_seq_mask = np.zeros(total_seen, dtype=np.bool_)
            for p_idx in range(num_parts):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                p_path = part_paths[p_idx]
                if p_path is None:
                    continue
                _deduplicate_single_partition(
                    p_path,
                    part_est_bytes[p_idx],
                    target_ids,
                    keep,
                    target_part_bytes,
                    keep_seq_mask,
                    temp_store,
                    cancel,
                    seed=0,
                    depth=0,
                )
                part_paths[p_idx] = None
                pct = 87 + min(8, int(((p_idx + 1) * 8) // max(num_parts, 1)))
                progress(pct, t("engine.operations.dedup_removing"))

            surviving_count = int(np.count_nonzero(keep_seq_mask))
            if surviving_count == total_base:
                return None, surviving_count, True

            # Pass 3: Emit surviving `__row_id__`s in exact original `__seq__` order
            def _ordered_unique_chunks() -> Iterator[np.ndarray]:
                r_reader = temp_store.open_reader(rids_path)
                pos = 0
                for b_idx in range(r_reader.num_record_batches):
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    col_arr = r_reader.get_batch(b_idx).column(0).to_numpy(zero_copy_only=False)
                    if col_arr.dtype != np.uint32:
                        col_arr = col_arr.astype(np.uint32, copy=False)
                    n_here = int(col_arr.size)
                    sub_m = keep_seq_mask[pos : pos + n_here]
                    pos += n_here
                    if np.all(sub_m):
                        yield col_arr
                    elif np.any(sub_m):
                        yield col_arr[sub_m]

            new_base_path, written_base = write_row_ids_fn(_ordered_unique_chunks())
            return new_base_path, written_base, True
    except BaseException:
        if rids_writer is not None:
            try:
                rids_writer.abort()
            except Exception:
                pass
        for w in part_writers:
            if w is not None:
                try:
                    w.abort()
                except Exception:
                    pass
        raise
    finally:
        for p in part_paths:
            _safe_remove_temp_file(temp_store, p)
        _safe_remove_temp_file(temp_store, rids_path)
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
    ooc_strategy: Literal["auto", "polars_ooc", "hash_partition"] = "auto",
) -> tuple[Path | None, int, bool]:
    """Deduplicate streamed key batches via RAM-First, Eco Hash-Partition, or Polars OOC.

    Returns `(new_base_row_ids_path_or_None, surviving_count, used_out_of_core)`.
    When zero duplicates are removed, returns `(None, total_base, used_out_of_core)`.
    """
    if temp_store.memory_mode == "eco":
        temp_store.evict_read_cache()
    spill_threshold = compute_ooc_key_budget_bytes(temp_store, override_bytes=ooc_threshold_bytes)
    unified_schema = predict_unified_key_schema(target_ids, col_map, overlay)

    ram_frames: list[pl.DataFrame] = []
    ram_bytes = 0
    total_key_bytes = 0
    total_seen = 0
    spill_writer: _KeyIpcSpillWriter | None = None

    try:
        for key_df in key_batches:
            if cancel is not None:
                cancel.raise_if_cancelled()
            if key_df.height == 0:
                continue
            total_seen += key_df.height
            batch_bytes = int(key_df.estimated_size())
            total_key_bytes += batch_bytes

            if spill_writer is None:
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

    keys_path = spill_writer.close()

    # Path B: Bounded-RAM Eco Hash-Partitioned Deduplication (<= 24 MB partitions)
    use_hash_partition = ooc_strategy == "hash_partition" or (
        ooc_strategy == "auto" and temp_store.memory_mode == "eco"
    )
    if use_hash_partition:
        eff_part_target = (
            min(ECO_DEDUP_PARTITION_TARGET_BYTES, max(64 * 1024, spill_threshold))
            if ooc_threshold_bytes is not None
            else ECO_DEDUP_PARTITION_TARGET_BYTES
        )
        return _deduplicate_hash_partitioned(
            keys_path=keys_path,
            total_seen=total_seen,
            total_key_bytes=total_key_bytes,
            target_ids=list(target_ids),
            keep=keep,
            total_base=total_base,
            target_part_bytes=eff_part_target,
            temp_store=temp_store,
            write_row_ids_fn=write_row_ids_fn,
            cancel=cancel,
            progress=progress,
        )

    # Path C: Polars 2.2 Out-of-Core Streaming Unique over spilled Arrow IPC file
    lf: pl.LazyFrame | None = None
    query: pl.LazyFrame | None = None
    try:
        with temp_store.pin_paths(keys_path), temp_store.polars_ooc_query():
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


# ---------------------------------------------------------------------------
# Hybrid RAM-First / Polars-2.2 Out-of-Core Unique / Non-Unique Column Filter
# ---------------------------------------------------------------------------


def _normalize_unique_key_frame(
    df: pl.DataFrame,
    col_id: str,
    target_dtype: pl.DataType,
    case_sensitive: bool,
    track_base_idx: bool,
) -> pl.DataFrame:
    """Normalize `col_id` into `__key__`, dropping empty (`None`/`""`) rows."""
    cur_dt = df.schema[col_id]
    col_expr = pl.col(col_id)

    if target_dtype == pl.String or cur_dt == pl.String:
        if cur_dt == pl.Boolean:
            str_expr = (
                pl.when(col_expr)
                .then(pl.lit("True"))
                .when(~col_expr)
                .then(pl.lit("False"))
                .otherwise(None)
            )
        elif cur_dt == pl.String:
            str_expr = col_expr
        else:
            str_expr = col_expr.cast(pl.String, strict=False)
        key_expr = (
            pl.when(str_expr.is_null() | (str_expr == ""))
            .then(None)
            .otherwise(str_expr if case_sensitive else str_expr.str.to_lowercase())
            .alias("__key__")
        )
    else:
        cast_expr = (
            col_expr
            if cur_dt == target_dtype
            else col_expr.cast(target_dtype, strict=False)
        )
        key_expr = cast_expr.alias("__key__")

    select_cols: list[pl.Expr] = [pl.col("__row_id__")]
    if track_base_idx:
        select_cols.append(pl.col("__base_row_idx__"))
    select_cols.append(key_expr)
    return df.select(select_cols).filter(pl.col("__key__").is_not_null())


def filter_unique_key_batches_hybrid(
    key_batches: Iterable[pl.DataFrame],
    *,
    col_id: str,
    mode: Literal["non_unique", "is_unique"],
    case_sensitive: bool,
    col_map: Mapping[str, ColumnRef],
    overlay: EditOverlay,
    temp_store: TempStore,
    track_base_idx: bool,
    output_prefix: str = "view_row_ids",
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    progress_start: int = 0,
    progress_end: int = 99,
    ooc_threshold_bytes: int | None = None,
) -> tuple[Path, int, bool]:
    """Filter candidate row batches by `non_unique` (`count > 1`) or `is_unique` (`count == 1`).

    - Empty cells (`None` / `""`) are excluded from both modes.
    - **RAM-First Fast-Path (within budget):** keeps normalized keys in RAM (`0` temp disk writes).
    - **Out-of-Core Spill Path (budget overflow or eco threshold):** spills normalized keys to an
      LZ4-compressed Arrow IPC file via `TempStore`, computes `duplicated_keys` (`count > 1`)
      with Polars streaming (`engine="streaming"`), and filters via in-RAM `is_in` or streaming
      `semi`/`anti` join (so `is_unique` never collects all N unique values in RAM).
    """
    target_dtype = predict_unified_key_schema([col_id], col_map, overlay)[col_id]
    spill_threshold = compute_ooc_key_budget_bytes(temp_store, ooc_threshold_bytes)

    spill_schema: dict[str, pl.DataType] = {"__row_id__": pl.UInt32()}
    if track_base_idx:
        spill_schema["__base_row_idx__"] = pl.UInt32()
    spill_schema["__key__"] = target_dtype

    out_cols = ["__row_id__", "__base_row_idx__"] if track_base_idx else ["__row_id__"]

    def _write_frames_to_output(frames: Iterable[pl.DataFrame]) -> tuple[Path, int]:
        if track_base_idx:
            def _pair_chunks() -> Iterator[tuple[np.ndarray, np.ndarray]]:
                for f in frames:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    if f.height > 0:
                        yield (
                            f["__row_id__"].to_numpy().astype(np.uint32, copy=False),
                            f["__base_row_idx__"].to_numpy().astype(np.uint32, copy=False),
                        )

            return write_view_row_id_chunks_with_base_idx(
                _pair_chunks(),
                temp_store=temp_store,
                prefix=output_prefix,
                cancel=cancel,
            )

        def _id_chunks() -> Iterator[np.ndarray]:
            for f in frames:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                if f.height > 0:
                    yield f["__row_id__"].to_numpy().astype(np.uint32, copy=False)

        return write_row_id_chunks(
            _id_chunks(),
            temp_store=temp_store,
            prefix=output_prefix,
            cancel=cancel,
        )

    ram_frames: list[pl.DataFrame] = []
    ram_bytes = 0
    total_non_empty = 0
    spill_writer: _KeyIpcSpillWriter | None = None

    try:
        for raw_df in key_batches:
            if cancel is not None:
                cancel.raise_if_cancelled()
            if raw_df.height == 0:
                continue
            norm_df = _normalize_unique_key_frame(
                raw_df, col_id, target_dtype, case_sensitive, track_base_idx
            )
            if norm_df.height == 0:
                continue
            total_non_empty += norm_df.height
            batch_bytes = int(norm_df.estimated_size())

            if spill_writer is None:
                if ram_bytes + batch_bytes > spill_threshold:
                    temp_store.evict_read_cache()
                    spill_writer = _KeyIpcSpillWriter(
                        temp_store=temp_store,
                        prefix="uniq_keys",
                        initial_schema=spill_schema,
                    )
                    for prev_df in ram_frames:
                        if cancel is not None:
                            cancel.raise_if_cancelled()
                        spill_writer.write_frame(prev_df, cancel=cancel)
                    ram_frames.clear()
                    ram_bytes = 0
                    spill_writer.write_frame(norm_df, cancel=cancel)
                else:
                    ram_frames.append(norm_df)
                    ram_bytes += batch_bytes
            else:
                spill_writer.write_frame(norm_df, cancel=cancel)
    except BaseException:
        if spill_writer is not None:
            spill_writer.abort()
        raise

    if cancel is not None and cancel.is_cancelled:
        if spill_writer is not None:
            spill_writer.abort()
        cancel.raise_if_cancelled()

    if total_non_empty == 0:
        if spill_writer is not None:
            spill_writer.abort()
        out_path, out_count = _write_frames_to_output(())
        return out_path, out_count, False

    mid_pct = progress_start + max(1, (progress_end - progress_start) * 2 // 3)
    progress(mid_pct, t("engine.operations.filtering_unique_counting"))

    # Path A: RAM-First Fast-Path (0 temp disk writes)
    if spill_writer is None:
        key_dtypes = {f.schema["__key__"] for f in ram_frames}
        if len(key_dtypes) > 1:
            unified_ram: dict[str, pl.DataType] = {"__row_id__": pl.UInt32()}
            if track_base_idx:
                unified_ram["__base_row_idx__"] = pl.UInt32()
            unified_ram["__key__"] = pl.String()
            aligned = [_align_frame_to_schema(f, unified_ram) for f in ram_frames]
            combined = pl.concat(aligned, rechunk=False)
            if not case_sensitive:
                combined = combined.with_columns(pl.col("__key__").str.to_lowercase())
            del aligned
        else:
            combined = pl.concat(ram_frames, rechunk=False)
        del ram_frames

        is_dup_expr = pl.col("__key__").is_duplicated()
        matched = combined.filter(is_dup_expr if mode == "non_unique" else (~is_dup_expr))
        del combined

        progress(progress_end, t("engine.operations.filtering_unique_applying"))
        out_path, out_count = _write_frames_to_output((matched.select(out_cols),))
        del matched
        return out_path, out_count, False

    # Path B: Out-of-Core Streaming Path via spilled LZ4 Arrow IPC scratch file
    keys_path = spill_writer.close()
    key_dtype = spill_writer.schema["__key__"]
    dup_keys_path: Path | None = None
    dup_spill_writer: _KeyIpcSpillWriter | None = None
    dup_lf: pl.LazyFrame | None = None
    join_lf: pl.LazyFrame | None = None
    try:
        with temp_store.pin_paths(keys_path), temp_store.polars_ooc_query():
            dup_lf = (
                scan_ipc_no_mmap(keys_path)
                .select("__key__")
                .group_by("__key__")
                .len()
                .filter(pl.col("len") > 1)
                .select("__key__")
            )

            dup_ram_frames: list[pl.DataFrame] = []
            dup_ram_bytes = 0
            dup_total_rows = 0

            dup_iter = iter(
                dup_lf.collect_batches(
                    chunk_size=BATCH_SIZE,
                    lazy=True,
                    engine="streaming",
                )
            )
            try:
                for dup_batch in dup_iter:
                    if cancel is not None:
                        cancel.raise_if_cancelled()
                    if dup_batch.height == 0:
                        continue
                    dup_total_rows += dup_batch.height
                    b_bytes = int(dup_batch.estimated_size())
                    if dup_spill_writer is None:
                        if dup_ram_bytes + b_bytes > spill_threshold:
                            dup_spill_writer = _KeyIpcSpillWriter(
                                temp_store=temp_store,
                                prefix="uniq_dups",
                                initial_schema={"__key__": key_dtype},
                            )
                            for prev_dup in dup_ram_frames:
                                if cancel is not None:
                                    cancel.raise_if_cancelled()
                                dup_spill_writer.write_frame(prev_dup, cancel=cancel)
                            dup_ram_frames.clear()
                            dup_ram_bytes = 0
                            dup_spill_writer.write_frame(dup_batch, cancel=cancel)
                        else:
                            dup_ram_frames.append(dup_batch)
                            dup_ram_bytes += b_bytes
                    else:
                        dup_spill_writer.write_frame(dup_batch, cancel=cancel)
            finally:
                del dup_iter
            dup_lf = None

            if dup_spill_writer is not None:
                dup_keys_path = dup_spill_writer.close()
                dup_spill_writer = None

            progress(progress_end, t("engine.operations.filtering_unique_applying"))

            # Subcase B1: No duplicated keys at all
            if dup_total_rows == 0:
                if mode == "non_unique":
                    out_path, out_count = _write_frames_to_output(())
                    return out_path, out_count, True

                # Every row in `keys_path` is non-empty and unique
                def _iter_all_non_empty() -> Iterator[pl.DataFrame]:
                    batch_iter = iter(
                        scan_ipc_no_mmap(keys_path)
                        .select(out_cols)
                        .collect_batches(
                            chunk_size=BATCH_SIZE,
                            maintain_order=True,
                            lazy=True,
                            engine="streaming",
                        )
                    )
                    try:
                        yield from batch_iter
                    finally:
                        del batch_iter

                out_path, out_count = _write_frames_to_output(_iter_all_non_empty())
                return out_path, out_count, True

            # Subcase B2: Duplicated keys fit in RAM -> single streaming scan over `keys_path`
            if dup_keys_path is None:
                dup_series = pl.concat(dup_ram_frames, rechunk=False)["__key__"]
                dup_ram_frames.clear()

                def _iter_filtered_by_ram_dups() -> Iterator[pl.DataFrame]:
                    batch_iter = iter(
                        scan_ipc_no_mmap(keys_path).collect_batches(
                            chunk_size=BATCH_SIZE,
                            maintain_order=True,
                            lazy=True,
                            engine="streaming",
                        )
                    )
                    try:
                        for batch_df in batch_iter:
                            if cancel is not None:
                                cancel.raise_if_cancelled()
                            if batch_df.height == 0:
                                continue
                            in_dup = pl.col("__key__").is_in(dup_series.implode())
                            matched_b = batch_df.filter(
                                in_dup if mode == "non_unique" else (~in_dup)
                            )
                            if matched_b.height > 0:
                                yield matched_b.select(out_cols)
                    finally:
                        del batch_iter

                try:
                    out_path, out_count = _write_frames_to_output(_iter_filtered_by_ram_dups())
                finally:
                    del dup_series
                return out_path, out_count, True

            # Subcase B3: Even duplicated keys spilled -> Polars 2.2 streaming semi/anti join
            with temp_store.pin_paths(dup_keys_path):
                join_how: Literal["semi", "anti"] = "semi" if mode == "non_unique" else "anti"
                join_lf = (
                    scan_ipc_no_mmap(keys_path)
                    .join(
                        scan_ipc_no_mmap(dup_keys_path),
                        on="__key__",
                        how=join_how,
                        maintain_order="left",
                    )
                    .select(out_cols)
                )

                def _iter_joined_batches() -> Iterator[pl.DataFrame]:
                    assert join_lf is not None
                    batch_iter = iter(
                        join_lf.collect_batches(
                            chunk_size=BATCH_SIZE,
                            maintain_order=True,
                            lazy=True,
                            engine="streaming",
                        )
                    )
                    try:
                        yield from batch_iter
                    finally:
                        del batch_iter

                out_path, out_count = _write_frames_to_output(_iter_joined_batches())
                return out_path, out_count, True
    finally:
        if dup_spill_writer is not None:
            dup_spill_writer.abort()
        join_lf = None
        dup_lf = None
        _safe_remove_temp_file(temp_store, dup_keys_path)
        _safe_remove_temp_file(temp_store, keys_path)
        pa.default_memory_pool().release_unused()
