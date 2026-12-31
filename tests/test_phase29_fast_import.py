"""Phase 29 tests: 10M-row fast-import EOL routing, Eco streaming, and Gang-2 C csv.reader."""

from __future__ import annotations

import gc
import os
from pathlib import Path

import polars as pl
import psutil
import pytest

from csv_editor import i18n
from csv_editor.engine import importer as importer_mod
from csv_editor.engine.csv_engine import CsvEngine
from csv_editor.engine.importer import (
    _can_use_polars_fast_import,
    _choose_fast_import_backend,
    _gang2_needs_explicit_eol,
    import_csv_to_ipc,
)
from csv_editor.engine.sniffer import sniff_csv
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import BATCH_SIZE, CsvImportConfig
from csv_editor.ui.dialogs.import_wizard import ImportWizardDialog


def test_import_wizard_eol_auto_label_de_and_en(qtbot, tmp_csv_dir: Path, tmp_path: Path) -> None:
    """Import Wizard labels 'auto' EOL as 'Alle Zeilenenden' (DE) / 'All line endings' (EN)."""
    csv_path = tmp_csv_dir / "sample.csv"
    csv_path.write_text("a;b\n1;2\n", encoding="utf-8")

    prev_lang = i18n.get_language()
    try:
        for lang, expected_label in (("de", "Alle Zeilenenden"), ("en", "All line endings")):
            i18n.set_language(lang)
            with CsvEngine(temp_root=tmp_path / f"t_{lang}") as eng:
                dlg = ImportWizardDialog(eng, csv_path)
                qtbot.addWidget(dlg)
                idx = dlg.eol_combo.findData("auto")
                assert idx >= 0
                assert dlg.eol_combo.itemText(idx) == expected_label
                dlg.close()
    finally:
        i18n.set_language(prev_lang)


@pytest.mark.parametrize(
    ("eol_name", "eol"),
    [("lf", "\n"), ("crlf", "\r\n"), ("auto", "auto")],
)
@pytest.mark.parametrize("memory_mode", ["eco", "auto", "turbo"])
def test_fast_import_handles_lf_crlf_and_auto_in_all_memory_modes(
    monkeypatch,
    tmp_csv_dir: Path,
    tmp_path: Path,
    eol_name: str,
    eol: str,
    memory_mode: str,
) -> None:
    """Clean UTF-8 CSVs with LF, CRLF, or 'auto' use Gang-1 fast import across Eco/Auto/Turbo."""
    monkeypatch.setattr("csv_editor.engine.importer._FAST_IMPORT_MIN_FREE_RAM", 1024)
    monkeypatch.setattr("csv_editor.engine.importer._FAST_IMPORT_ECO_MIN_FREE_RAM", 1024)

    p = tmp_csv_dir / f"clean_{memory_mode}_{eol_name}.csv"
    raw_eol = "\r\n" if eol == "\r\n" else "\n"
    rows = [
        "id;code;note;amount",
        '1;000123;"Zeile 1\nZeile 2";12.50',
        "2;000456;Normal;99.00",
        "3;000789;;0.25",
    ]
    p.write_bytes((raw_eol.join(rows) + raw_eol).encode("utf-8"))

    # 1. all_as_text=True preserves leading zeros and quoted multiline cells
    cfg_text = CsvImportConfig(
        path=p,
        encoding="utf-8",
        delimiter=";",
        quote_char='"',
        line_terminator=eol,  # type: ignore[arg-type]
        has_header=True,
        all_as_text=True,
    )
    backend, has_qnl = _choose_fast_import_backend(
        cfg_text, p, p.stat().st_size, memory_mode  # type: ignore[arg-type]
    )
    assert backend == ("pyarrow" if memory_mode == "eco" else "polars")
    assert has_qnl is True

    with CsvEngine(
        temp_root=tmp_path / f"t_text_{memory_mode}_{abs(hash(eol))}",
        memory_mode=memory_mode,  # type: ignore[arg-type]
    ) as eng:
        snap = eng.load_csv(cfg_text)
        assert "Turbo" in snap.description
        assert snap.total_rows == 3
        assert all(c.dtype == pl.String() for c in snap.columns)
        page = eng.fetch_page(0, 3, [c.col_id for c in snap.columns])
        assert page[snap.columns[1].col_id] == ["000123", "000456", "000789"]
        assert page[snap.columns[2].col_id][0] == "Zeile 1\nZeile 2"

    # 2. all_as_text=False infers Int64 / Float64 / String
    cfg_typed = CsvImportConfig(
        path=p,
        encoding="utf-8",
        delimiter=";",
        quote_char='"',
        line_terminator=eol,  # type: ignore[arg-type]
        has_header=True,
        all_as_text=False,
    )
    with CsvEngine(
        temp_root=tmp_path / f"t_typed_{memory_mode}_{abs(hash(eol))}",
        memory_mode=memory_mode,  # type: ignore[arg-type]
    ) as eng:
        snap = eng.load_csv(cfg_typed)
        assert "Turbo" in snap.description
        assert snap.total_rows == 3
        assert snap.columns[0].dtype == pl.Int64()
        assert snap.columns[3].dtype == pl.Float64()
        page = eng.fetch_page(0, 3, [c.col_id for c in snap.columns])
        assert page[snap.columns[0].col_id] == [1, 2, 3]
        assert page[snap.columns[3].col_id] == [12.5, 99.0, 0.25]


def test_sniff_then_load_uses_gang1_turbo_for_lf_and_crlf(
    monkeypatch, tmp_csv_dir: Path, tmp_path: Path
) -> None:
    """Real workflow (sniff_csv -> load_csv) must route detected LF and CRLF files to Gang-1."""
    monkeypatch.setattr("csv_editor.engine.importer._FAST_IMPORT_MIN_FREE_RAM", 1024)
    monkeypatch.setattr("csv_editor.engine.importer._FAST_IMPORT_ECO_MIN_FREE_RAM", 1024)

    for label, eol in (("lf", "\n"), ("crlf", "\r\n")):
        p = tmp_csv_dir / f"sniff_{label}.csv"
        lines = ["a,b,c"] + [f"{i},val_{i},{i * 1.5:.1f}" for i in range(500)]
        p.write_bytes((eol.join(lines) + eol).encode("utf-8"))

        sniffed = sniff_csv(p)
        assert sniffed.detected_config.line_terminator == eol

        with CsvEngine(temp_root=tmp_path / f"t_{label}", memory_mode="auto") as eng:
            snap = eng.load_csv(sniffed.detected_config)
            assert "Turbo" in snap.description
            assert snap.total_rows == 500


def test_strict_crlf_with_unquoted_lf_and_classic_mac_cr_use_explicit_fallback(
    tmp_csv_dir: Path,
) -> None:
    """Edge-case explicit EOLs must bypass Gang-1 and C csv.reader to preserve exact semantics."""
    # 1. Explicit CRLF with unquoted bare LF inside a cell
    p_crlf = tmp_csv_dir / "strict_crlf_bare_lf.csv"
    p_crlf.write_bytes(b"a,b\r\n1,line1\nline2\r\n2,ok\r\n")
    cfg_crlf = CsvImportConfig(
        path=p_crlf,
        encoding="utf-8",
        delimiter=",",
        quote_char='"',
        line_terminator="\r\n",
        has_header=True,
        all_as_text=True,
    )
    assert _can_use_polars_fast_import(cfg_crlf, p_crlf, p_crlf.stat().st_size, "turbo") is False
    assert _gang2_needs_explicit_eol(cfg_crlf, p_crlf) is True

    with TempStore(temp_root=tmp_csv_dir / "s1") as store:
        snap = import_csv_to_ipc(cfg_crlf, store, memory_mode="turbo")
        assert "Turbo" not in snap.description
        assert snap.total_rows == 2
        reader = store.open_reader(snap.columns[0].ipc_path)  # type: ignore[arg-type]
        batch = reader.get_batch(0)
        assert batch.column(1).to_pylist() == ["line1\nline2", "ok"]

    # 2. Classic Mac CR (\r)
    p_cr = tmp_csv_dir / "classic_mac.csv"
    p_cr.write_bytes(b"a,b\r1,x\ny\r2,ok\r")
    cfg_cr = CsvImportConfig(
        path=p_cr,
        encoding="utf-8",
        delimiter=",",
        quote_char='"',
        line_terminator="\r",
        has_header=True,
        all_as_text=True,
    )
    assert _can_use_polars_fast_import(cfg_cr, p_cr, p_cr.stat().st_size, "turbo") is False
    assert _gang2_needs_explicit_eol(cfg_cr, p_cr) is True

    with TempStore(temp_root=tmp_csv_dir / "s2") as store:
        snap = import_csv_to_ipc(cfg_cr, store, memory_mode="turbo")
        assert snap.total_rows == 2
        reader = store.open_reader(snap.columns[0].ipc_path)  # type: ignore[arg-type]
        assert reader.get_batch(0).column(1).to_pylist() == ["x\ny", "ok"]

    # 3. Explicit LF on a CRLF file falls back to explicit EOL parser
    p_crlf_as_lf = tmp_csv_dir / "crlf_as_lf.csv"
    p_crlf_as_lf.write_bytes(b"a,b\r\n1,2\r\n3,4\r\n")
    cfg_lf = CsvImportConfig(
        path=p_crlf_as_lf,
        encoding="utf-8",
        delimiter=",",
        quote_char='"',
        line_terminator="\n",
        has_header=True,
        all_as_text=True,
    )
    assert (
        _can_use_polars_fast_import(cfg_lf, p_crlf_as_lf, p_crlf_as_lf.stat().st_size, "turbo")
        is False
    )
    assert _gang2_needs_explicit_eol(cfg_lf, p_crlf_as_lf) is True


def test_gang2_cp1252_lf_and_crlf_use_c_csv_reader_not_python_state_machine(
    monkeypatch, tmp_csv_dir: Path
) -> None:
    """CP1252 files with standard LF/CRLF must route through C csv.reader, not explicit-EOL loop."""

    def _forbid_explicit_eol(*args, **kwargs):
        raise AssertionError(
            "iter_csv_rows_explicit_eol must not be called for clean CP1252 LF/CRLF"
        )

    monkeypatch.setattr(importer_mod, "iter_csv_rows_explicit_eol", _forbid_explicit_eol)

    for label, eol in (("lf", "\n"), ("crlf", "\r\n")):
        p = tmp_csv_dir / f"cp1252_{label}.csv"
        rows = [
            "id;kunde;notiz;betrag",
            '1;Müller;"Zeile 1\nZeile 2";12,50 €',
            "2;Bäcker;Normal;9,99 €",
        ]
        p.write_bytes((eol.join(rows) + eol).encode("cp1252"))

        cfg = CsvImportConfig(
            path=p,
            encoding="cp1252",
            delimiter=";",
            quote_char='"',
            line_terminator=eol,  # type: ignore[arg-type]
            has_header=True,
            all_as_text=True,
        )
        # Phase 40b: clean CP1252 LF/CRLF uses Gang-1 PyArrow streaming (never explicit-EOL loop);
        # Gang-2 fallback also uses C csv.reader rather than the explicit-EOL state machine.
        backend, _ = _choose_fast_import_backend(cfg, p, p.stat().st_size, "turbo")
        assert backend == "pyarrow"
        assert _gang2_needs_explicit_eol(cfg, p) is False

        with TempStore(temp_root=tmp_csv_dir / f"s_{label}") as store:
            snap = import_csv_to_ipc(cfg, store, memory_mode="turbo")
            assert snap.total_rows == 2
            reader = store.open_reader(snap.columns[0].ipc_path)  # type: ignore[arg-type]
            b = reader.get_batch(0)
            assert b.column(1).to_pylist() == ["Müller", "Bäcker"]
            assert b.column(2).to_pylist() == ["Zeile 1\nZeile 2", "Normal"]
            assert b.column(3).to_pylist() == ["12,50 €", "9,99 €"]


def test_huge_file_in_auto_mode_switches_to_pyarrow_streaming_backend(
    monkeypatch, tmp_csv_dir: Path
) -> None:
    """When file size exceeds safe Polars RAM ratio, auto/turbo selects PyArrow O(1) streaming."""
    p = tmp_csv_dir / "tiny_sim_huge.csv"
    p.write_bytes(b"a,b\n1,2\n")

    class _FakeVM:
        available = 1024 * 1024 * 1024  # 1 GB available

    monkeypatch.setattr("csv_editor.engine.importer.psutil.virtual_memory", lambda: _FakeVM())
    cfg = CsvImportConfig(path=p, delimiter=",", line_terminator="\n")

    # Simulate a 700 MB file on 1 GB available RAM (> 45% threshold -> PyArrow streaming)
    backend_huge, _ = _choose_fast_import_backend(cfg, p, 700 * 1024 * 1024, "auto")
    assert backend_huge == "pyarrow"

    # Simulate a 50 MB file on 1 GB available RAM -> Polars Multi-Core
    backend_small, _ = _choose_fast_import_backend(cfg, p, 50 * 1024 * 1024, "auto")
    assert backend_small == "polars"


def test_eco_fast_import_1m_rows_stays_under_750mb_rss(
    monkeypatch, tmp_path: Path
) -> None:
    """Eco-mode PyArrow streaming fast-import on 1M clean UTF-8 rows stays well under 750 MB RSS."""
    monkeypatch.setattr("csv_editor.engine.importer._FAST_IMPORT_MIN_FREE_RAM", 1024)
    monkeypatch.setattr("csv_editor.engine.importer._FAST_IMPORT_ECO_MIN_FREE_RAM", 1024)

    rows = 1_000_000
    csv_path = tmp_path / "clean_1m_lf.csv"
    with open(csv_path, "wb") as fh:
        fh.write(b"id,code,cat,val\n")
        chunk: list[bytes] = []
        for i in range(rows):
            chunk.append(f"{i},00{i:06d},CAT_{i % 10},{i * 0.25:.2f}\n".encode())
            if len(chunk) >= 50_000:
                fh.write(b"".join(chunk))
                chunk.clear()
        if chunk:
            fh.write(b"".join(chunk))

    proc = psutil.Process(os.getpid())
    peak_rss_mb = 0.0

    def _track_rss(_pct: int, _msg: str) -> None:
        nonlocal peak_rss_mb
        rss = proc.memory_info().rss / (1024 * 1024)
        if rss > peak_rss_mb:
            peak_rss_mb = rss

    cfg = CsvImportConfig(
        path=csv_path,
        encoding="utf-8",
        delimiter=",",
        quote_char='"',
        line_terminator="\n",
        has_header=True,
        all_as_text=True,
    )

    with CsvEngine(temp_root=tmp_path / "temp", memory_mode="eco") as eng:
        snap = eng.load_csv(cfg, progress=_track_rss)
        gc.collect()
        rss_after = proc.memory_info().rss / (1024 * 1024)
        peak_rss_mb = max(peak_rss_mb, rss_after)

        assert "Turbo" in snap.description
        assert snap.total_rows == rows
        assert peak_rss_mb < 750.0, f"Eco fast-import exceeded 750 MB RSS: {peak_rss_mb:.1f} MB"

        st = eng.get_memory_status()
        assert st.mode == "eco"
        assert st.in_memory_files == 0
        assert st.disk_write_count >= rows // BATCH_SIZE

        ipc_path = snap.columns[0].ipc_path
        assert ipc_path is not None
        reader = eng._temp_store.open_reader(ipc_path)
        assert reader.get_batch(0).num_rows == BATCH_SIZE

        first_page = eng.fetch_page(0, 2, [c.col_id for c in snap.columns])
        assert first_page[snap.columns[1].col_id] == ["00000000", "00000001"]
        last_page = eng.fetch_page(rows - 1, 1, [c.col_id for c in snap.columns])
        assert last_page[snap.columns[0].col_id] == [str(rows - 1)]


@pytest.mark.parametrize("all_as_text", [True, False])
def test_fast_import_wide_rows_progress_reflects_bytes(
    tmp_path: Path,
    all_as_text: bool,
) -> None:
    from csv_editor.engine.importer import import_csv_to_ipc
    from csv_editor.engine.temp_store import TempStore

    csv_path = tmp_path / f"wide_{all_as_text}.csv"
    payload = "x" * 500
    rows = 10_000
    with csv_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("id,text\n")
        for i in range(rows):
            fh.write(f"{i},{payload}\n")

    cfg = CsvImportConfig(
        path=csv_path,
        encoding="utf-8",
        delimiter=",",
        quote_char='"',
        line_terminator="\n",
        has_header=True,
        all_as_text=all_as_text,
    )
    reported: list[int] = []

    def _on_progress(pct: int, _msg: str) -> None:
        reported.append(pct)

    with TempStore(temp_root=tmp_path / "temp", memory_mode="turbo") as store:
        snap = import_csv_to_ipc(
            cfg,
            temp_store=store,
            progress=_on_progress,
            batch_size=4_096,
            memory_mode="turbo",
        )

    assert snap.total_rows == rows
    assert reported[-1] == 100
    # Must be monotonically non-decreasing
    assert reported == sorted(reported)
    # With ~500-byte rows, intermediate progress before 100% must climb far beyond ~9%
    intermediate = [p for p in reported if p < 100]
    assert intermediate and max(intermediate) >= 60, f"Unexpected progress curve: {reported}"
