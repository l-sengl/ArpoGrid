"""Out-of-core streaming table operations facade.

Re-exports all domain operations from:
- `_ops_filter_sort.py`: regex validation, filtering, sorting, distinct sampling
- `_ops_find_replace.py`: find-next, replace-all, replace-in-selection
- `_ops_stats_mass.py`: selection statistics and mass/bulk row & text operations

All operations adhere strictly to the 8 GB RAM budget:
- Projection pushdown: only referenced columns are read from Arrow IPC files.
- Streaming in fixed `BATCH_SIZE = 65_536` row chunks with cooperative cancellation.
- No PySide6 / Qt imports permitted in this module.
"""

from __future__ import annotations

from typing import Literal

from csv_editor.engine._ops_filter_sort import (
    MAX_REGEX_PATTERN_LEN as MAX_REGEX_PATTERN_LEN,
)
from csv_editor.engine._ops_filter_sort import (
    apply_filters_and_sort_op as _apply_filters_and_sort_impl,
)
from csv_editor.engine._ops_filter_sort import (
    distinct_column_sample_op as distinct_column_sample_op,
)
from csv_editor.engine._ops_filter_sort import (
    get_regex_fallback_warning as get_regex_fallback_warning,
)
from csv_editor.engine._ops_filter_sort import (
    is_polars_regex_supported as is_polars_regex_supported,
)
from csv_editor.engine._ops_filter_sort import (
    reconcile_view_after_column_drop as reconcile_view_after_column_drop,
)
from csv_editor.engine._ops_filter_sort import (
    validate_regex_pattern as validate_regex_pattern,
)
from csv_editor.engine._ops_find_replace import (
    SelectionBlocks as SelectionBlocks,
)
from csv_editor.engine._ops_find_replace import (
    find_next_op as find_next_op,
)
from csv_editor.engine._ops_find_replace import (
    replace_all_op as replace_all_op,
)
from csv_editor.engine._ops_find_replace import (
    replace_in_selection_op as replace_in_selection_op,
)
from csv_editor.engine._ops_stats_mass import (
    compute_selection_stats_op as compute_selection_stats_op,
)
from csv_editor.engine._ops_stats_mass import (
    deduplicate_op as deduplicate_op,
)
from csv_editor.engine._ops_stats_mass import (
    delete_every_nth_row_op as delete_every_nth_row_op,
)
from csv_editor.engine._ops_stats_mass import (
    delete_filtered_rows_op as delete_filtered_rows_op,
)
from csv_editor.engine._ops_stats_mass import (
    split_cell_text as split_cell_text,
)
from csv_editor.engine._ops_stats_mass import (
    split_text_to_columns_op as split_text_to_columns_op,
)
from csv_editor.engine._ops_stats_mass import (
    transform_text_op as transform_text_op,
)
from csv_editor.engine._out_of_core import (
    sort_key_batches_hybrid as sort_key_batches_hybrid,
)
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    CancelToken,
    FilterCondition,
    ProgressCallback,
    SortSpec,
    TableSnapshot,
    noop_progress,
)


def apply_filters_and_sort_op(
    snapshot: TableSnapshot,
    filters: list[FilterCondition],
    sorts: list[SortSpec],
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    *,
    ooc_threshold_bytes: int | None = None,
    ooc_strategy: Literal["auto", "polars_ooc", "run_merge"] = "auto",
) -> TableSnapshot:
    """Filter and/or sort `snapshot` into a compact `UInt32` `view_row_ids_XXXX.arrow`."""
    return _apply_filters_and_sort_impl(
        snapshot=snapshot,
        filters=filters,
        sorts=sorts,
        overlay=overlay,
        temp_store=temp_store,
        cancel=cancel,
        progress=progress,
        ooc_threshold_bytes=ooc_threshold_bytes,
        ooc_strategy=ooc_strategy,
        sort_fn=sort_key_batches_hybrid,
    )


__all__ = [
    "MAX_REGEX_PATTERN_LEN",
    "SelectionBlocks",
    "apply_filters_and_sort_op",
    "compute_selection_stats_op",
    "deduplicate_op",
    "delete_every_nth_row_op",
    "delete_filtered_rows_op",
    "distinct_column_sample_op",
    "find_next_op",
    "get_regex_fallback_warning",
    "is_polars_regex_supported",
    "reconcile_view_after_column_drop",
    "replace_all_op",
    "replace_in_selection_op",
    "sort_key_batches_hybrid",
    "split_cell_text",
    "split_text_to_columns_op",
    "transform_text_op",
    "validate_regex_pattern",
]
