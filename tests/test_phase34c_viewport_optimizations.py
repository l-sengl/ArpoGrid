"""Tests for Phase 34c: Viewport timer coalescing, atomic page+formula fetch & date cache."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import Qt

from csv_editor.engine import _arrow_utils
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.types import CsvImportConfig, FilterCondition, SortSpec
from csv_editor.ui.table_model import VirtualCsvTableModel, _is_recognized_date_text
from csv_editor.ui.workers import DebouncedPageFetcher, _PageFetchRunnable, _PageFetchSignals


def _make_sample_csv(tmp_path: Path, rows: int = 50) -> Path:
    p = tmp_path / "sample.csv"
    lines = ["id;val;calc"]
    for i in range(rows):
        lines.append(f"{i};{i * 2};0")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_debounced_fetcher_coalesces_same_page_timer_starts(qtbot, tmp_path: Path) -> None:
    """Repeated request_page() calls for the same pending page must not restart QTimer."""
    csv_path = _make_sample_csv(tmp_path, rows=200)
    with CsvEngine() as engine:
        engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        fetcher = DebouncedPageFetcher(engine, page_size=16, debounce_ms=50)
        fetcher.set_generation(1)

        start_calls: list[int] = []
        orig_start = fetcher._timer.start

        def _counting_start(*args: object) -> None:
            start_calls.append(len(args))
            orig_start(*args)  # type: ignore[arg-type]

        with patch.object(fetcher._timer, "start", side_effect=_counting_start):
            for _ in range(50):
                fetcher.request_page(5, generation=1, max_page=12, cached_pages=set())

        assert len(start_calls) == 1
        assert fetcher._pending_page == 5
        fetcher.set_generation(2)


def test_debounced_fetcher_preserves_lifo_on_different_page(qtbot, tmp_path: Path) -> None:
    """Switching to a different page_idx must restart the timer and dispatch the latest page."""
    csv_path = _make_sample_csv(tmp_path, rows=300)
    with CsvEngine() as engine:
        engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        fetcher = DebouncedPageFetcher(engine, page_size=16, debounce_ms=25)
        fetcher.set_generation(1)

        loaded_pages: list[int] = []
        fetcher.page_loaded.connect(lambda _gen, p_idx, _payload: loaded_pages.append(p_idx))

        start_calls: list[int] = []
        orig_start = fetcher._timer.start

        def _counting_start(*args: object) -> None:
            start_calls.append(1)
            orig_start(*args)  # type: ignore[arg-type]

        with patch.object(fetcher._timer, "start", side_effect=_counting_start):
            fetcher.request_page(2, generation=1, max_page=18, cached_pages=set())
            fetcher.request_page(2, generation=1, max_page=18, cached_pages=set())
            fetcher.request_page(9, generation=1, max_page=18, cached_pages=set())
            fetcher.request_page(9, generation=1, max_page=18, cached_pages=set())
            fetcher.request_page(14, generation=1, max_page=18, cached_pages=set())

        # Timer started once for 2, once for 9, once for 14 (not 5 times)
        assert len(start_calls) == 3
        qtbot.waitUntil(lambda: 14 in loaded_pages, timeout=3000)
        assert 2 not in loaded_pages
        assert 9 not in loaded_pages


def test_table_model_cache_miss_coalesces_requests(qtbot, tmp_path: Path) -> None:
    """Multiple cell cache misses on the same page in VirtualCsvTableModel start timer once."""
    csv_path = _make_sample_csv(tmp_path, rows=120)
    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        model = VirtualCsvTableModel(engine, page_size=16, debounce_ms=100)
        model.set_snapshot(snap)
        # Cancel initial page 0 timer so we measure page 3 cleanly
        model._fetcher._timer.stop()
        model._fetcher._pending_page = None

        start_calls: list[int] = []
        orig_start = model._fetcher._timer.start

        def _counting_start(*args: object) -> None:
            start_calls.append(1)
            orig_start(*args)  # type: ignore[arg-type]

        with patch.object(model._fetcher._timer, "start", side_effect=_counting_start):
            for r in range(48, 60):  # all on page 3 (48 // 16 == 3)
                for c in range(3):
                    assert model.data(model.index(r, c), Qt.ItemDataRole.DisplayRole) == ""

        assert len(start_calls) == 1
        model._fetcher.set_generation(999)


def test_fetch_page_with_formulas_reads_row_ids_once_and_matches_split_calls(
    tmp_path: Path,
) -> None:
    """Filtered+sorted table with Calc formulas reads row IDs only once in atomic fetch."""
    csv_path = _make_sample_csv(tmp_path, rows=40)
    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        col_id_0 = snap.columns[0].col_id
        col_id_2 = snap.columns[2].col_id

        # Set a few Calc formulas in column C
        engine.set_cells([(r, col_id_2, f"=B{r + 1}*10") for r in range(0, 30, 3)])

        # Apply filter + sort so view_row_ids_path is populated
        snap2 = engine.apply_filters_and_sort(
            filters=[FilterCondition(col_id=col_id_0, op="gte", value=5)],
            sorts=[SortSpec(col_id=col_id_0, descending=True)],
        )
        assert snap2.view_row_ids_path is not None

        expected_data = engine.fetch_page(0, 20)
        expected_formulas = engine.fetch_page_formulas(0, 20)
        assert len(expected_formulas) > 0

        with patch(
            "csv_editor.engine._arrow_utils.read_row_ids_slice",
            wraps=_arrow_utils.read_row_ids_slice,
        ) as spy_slice:
            atomic_data, atomic_formulas = engine.fetch_page_with_formulas(0, 20)
            assert spy_slice.call_count == 1

        assert atomic_data == expected_data
        assert atomic_formulas == expected_formulas


def test_page_fetch_runnable_uses_atomic_fetch(qtbot, tmp_path: Path) -> None:
    """_PageFetchRunnable calls fetch_page_with_formulas once instead of two separate fetches."""
    csv_path = _make_sample_csv(tmp_path, rows=30)
    with CsvEngine() as engine:
        snap = engine.load_csv(CsvImportConfig(path=csv_path, delimiter=";"))
        col_c = snap.columns[2].col_id
        engine.set_cells([(0, col_c, "=B1+5")])

        signals = _PageFetchSignals()
        received: list[object] = []
        signals.loaded.connect(lambda _g, _p, payload: received.append(payload))

        with (
            patch.object(
                engine, "fetch_page_with_formulas", wraps=engine.fetch_page_with_formulas
            ) as spy_atomic,
            patch.object(engine, "fetch_page", wraps=engine.fetch_page) as spy_data,
            patch.object(
                engine, "fetch_page_formulas", wraps=engine.fetch_page_formulas
            ) as spy_form,
        ):
            runnable = _PageFetchRunnable(
                engine=engine, generation=1, page_idx=0, page_size=16, signals=signals
            )
            runnable.run()

        assert spy_atomic.call_count == 1
        assert spy_data.call_count == 0
        assert spy_form.call_count == 0
        assert len(received) == 1
        data, formulas = received[0]  # type: ignore[misc]
        assert formulas[(0, col_c)] == "=B1+5"
        assert data[col_c][0] == 5


def test_is_recognized_date_text_lru_cache() -> None:
    """Date text alignment helper uses lru_cache cleanly and classifies values accurately."""
    _is_recognized_date_text.cache_clear()
    assert _is_recognized_date_text("2024-05-17") is True
    assert _is_recognized_date_text("31.12.2023 14:30:00") is True
    assert _is_recognized_date_text("not a date") is False
    assert _is_recognized_date_text("2024-05-17") is True
    assert _is_recognized_date_text.cache_info().hits >= 1
