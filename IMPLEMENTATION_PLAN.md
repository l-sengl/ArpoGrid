# Architektur- & Implementierungs-Fahrplan: High-Performance CSV-Editor (1M–10M+ Zeilen)

> **Zielsystem & harte Rahmenbedingungen (Dual-Target-Architektur)**
> - **Dateigrößen:** Typisch < 2 GB, Spitze bis **5 GB** (1M bis 10M+ Zeilen, 10–50+ Spalten).
> - **Profil A – 8 GB System-RAM (`"eco"`):** Eigenes RAM-Budget der App: **Ziel < 400 MB im Normalbetrieb, striktes Maximum < 750 MB unter Volllast** durch enges Block-Budget (`128 MB`) und sofortiges LZ4-Disk-Spilling.
> - **Profil B – 16–32 GB Workstations & Amazon WorkSpaces mit langsamer Disk (`"auto"` / `"turbo"`):** **RAM-First (Write-Back)** – innerhalb des freien RAM-Budgets entstehen **0 Bytes Temp-Disk-Writes**; erst bei Überlauf lagert `TempStore` kalte Blöcke automatisch LZ4-komprimiert auf Disk aus (**Spill-to-Disk**).
> - **Plattformen:** **Windows & Linux** (identische Codebasis, strikte Vermeidung von Windows-`mmap`-Dateisperren `[WinError 32]`, atomares Speichern per Temp-Datei + `os.replace()`).
> - **Bedienreferenz:** LibreOffice Calc (Import-Assistent, intensives Zell-/Bereichs-Editieren, Auto-Fill-Kästchen, Copy/Paste, Autofilter, Massen-Löschen, Formelleiste `=A2*B2` + Python/Polars-Ausdrücke).
> - **Entwicklungsmodus:** Phasenweise KI-gestützte Umsetzung über stabile Schnittstellen-Verträge.

---

## 0. Dauerhafter System-Kontext für ausführende KI-Modelle (`AGENTS.md`)

> **Status im Workspace:** Die verbindlichen Projekt-Regeln liegen stets aktuell in `AGENTS.md` im Projekt-Root und werden automatisch geladen (siehe dort für die Dual-Target-Architektur-Gesetze sowie die verbindlichen Regeln zu Phasen-Format, gezieltem Dateilesen und Test-Disziplin).

---

## 1. Architektur-Review & Hybride Speicherschicht

### 1.1 Stack-Bewertung: Ein Tool für „5 GB auf 8 GB RAM“ UND „Amazon WorkSpaces mit langsamer Disk“
Der Stack (**Python 3.11+ / PySide6 / Polars / PyArrow**) löst zwei gegensätzliche Praxis-Engpässe in **einer einzigen gemeinsamen Engine**:

* **Warum naives Polars (`pl.read_csv` / monolithisches `.collect()`) scheitert:** Auf einem 8-GB-PC sprengt eine 5-GB-Text-CSV sofort den Arbeitsspeicher; selbst auf 16-GB-Maschinen erzeugt monolithisches Laden mit anschließender Typkonvertierung unnötige doppelte RAM-Spitzen (3,5–5× Dateigröße).
* **Warum reines Disk-Write-Through auf Amazon WorkSpaces / VDI ausbremst:** Standard-Cloud-Volumes (z. B. gedrosseltes EBS mit ~125 MB/s / 3.000 IOPS plus Windows-Defender-Echtzeitscan auf `%TEMP%`) machen unnötiges Schreiben unkomprimierter Multi-GB-Temp-Dateien zum Hauptflaschenhals, obwohl oft 6–20 GB schneller RAM frei sind.
* **Die Lösung – Hybrider Spillable `TempStore` (`RecordBatch` = 65.536 Zeilen, RAM-First + LZ4-Spillover):**
  Alle Datenströme (Basis-Import, `UInt32`-RowIndex, berechnete Sidecar-Spalten) laufen durch `TempStore.create_writer()` in festen Blöcken à `65_536` Zeilen:
  * **Im `"auto"`/`"turbo"`-Modus (viel freier RAM):** Blöcke bleiben direkt im byte-budgetierten RAM-Store (`0 Bytes` Schreibzugriff auf `%TEMP%`!). Erst wenn das Budget überschritten wird, lagert der Store die ältesten Datenblöcke automatisch mit **`LZ4`-Kompression** (~60–80 % kleiner, > 2 GB/s C++-Durchsatz) auf Disk aus.
  * **Im `"eco"`-Modus (8-GB-Laptop, 128 MB Budget):** Blöcke jenseits des 128-MB-Puffers fließen sofort LZ4-komprimiert in `.arrow`-Dateien auf Disk -> Gesamt-RSS bleibt garantiert **< 750 MB**, selbst bei 5-GB-Dateien!
  * **O(1)-Zufallszugriff für das Scrollen:** Sowohl im RAM als auch in LZ4-komprimierten Arrow-IPC-Dateien liefert `get_batch(9_500_000 // 65_536)` in **O(1) (~0,1–2 ms)** exakt den angeforderten 65k-Block.

```mermaid
flowchart LR
    CSV["Roh-CSV (bis 5 GB, kaputtes Encoding, Mixed EOL)"] -->|"65k-Batch Stream (Polars collect_batches / C-csv)"| STORE["Spillable TempStore (RAM-First innerhalb Budget)"]
    STORE <-->|"Nur bei Budget-Überlauf: LZ4 .arrow"| DISK["Session-Temp-Disk (LZ4 Arrow IPC)"]
    STORE -->|"O(1) Batch-Zugriff + Projektion"| ENGINE["CsvEngine (Snapshot + RowIndex + Sidecars)"]
    ENGINE -->|"1.024-Zeilen-Seiten (reine Python-Listen)"| CACHE["LRU PageCache (8–64 Seiten)"]
    OVERLAY["EditOverlay (Zell-Edits im RAM < 100k Zellen)"] --> MODEL["VirtualCsvTableModel (QAbstractTableModel)"]
    CACHE --> MODEL
    MODEL -->|"60 FPS (< 1 µs / Zelle)"| VIEW["SpreadsheetTableView (QTableView + FillHandle)"]
```

### 1.2 Speicherschonende Undo/Redo-Strategie bei 10M+ Zeilen
Vollkopien auf Disk (5 GB pro Klick) wären zu langsam und würden die SSD füllen; Vollkopien im RAM sprengen 8 GB sofort. Stattdessen nutzen wir eine **dreistufige unveränderliche `TableSnapshot`-Architektur**:

1. **Stufe 1 – `EditOverlay` (In-Memory Copy-on-Write für manuelles Editieren):**
   Einzelzell-Edits, Bereichs-Überschreiben, kurzes Auto-Fill und Copy/Paste (< 100.000 geänderte Zellen) landen in einer schlanken Overlay-Struktur `dict[col_id, dict[physical_row_id, value]]`.
   * *Kosten:* **0 ms Disk-I/O**, wenige KB bis wenige MB RAM, sofortiges Undo/Redo in **< 1 ms**.
   * Überschreitet ein Paste/Auto-Fill `100_000` Zellen, wird die betroffene Spalte automatisch in Stufe 3 (Spalten-Sidecar) überführt.
2. **Stufe 2 – `RowIndex` (`UInt32`-Zeilenvektor für Lösch-, Filter- & Sortier-Operationen):**
   Jede physische Zeile hat eine implizite `UInt32`-ID (`0 .. N-1`; bis 2,14 Mrd. Zeilen; neu eingefügte Leerzeilen erhalten IDs ab `0x8000_0000`).
   * Werden bei 10M Zeilen z. B. **4 Millionen gefilterte Zeilen gelöscht**, jede n-te Zeile entfernt oder Duplikate gelöscht, wird **keine einzige String-Spalte neu geschrieben**!
   * Es wird lediglich der Vektor der verbleibenden `UInt32`-Zeilen-IDs (`6M × 4 Byte = 24 MB`) als kompakte Datei `rows_0004.arrow` abgelegt.
   * *Kosten:* Löschen von Millionen Zeilen dauert **< 0,5 s**, Undo stellt in **0,1 ms** den Zeiger auf den vorherigen `TableSnapshot` wieder her!
3. **Stufe 3 – Spalten-Sidecar-IPC (`ColumnRef` für Berechnungen & Spalten-Transformationen):**
   Jede Spalte im `TableSnapshot` verweist über ein `ColumnRef(col_id, display_name, ipc_path, physical_name, dtype)` auf genau die `.arrow`-Datei, in der ihre Daten liegen.
   * **Spalte umbenennen / verschieben / löschen:** Reines Metadaten-Update im `TableSnapshot` (**0 Bytes I/O, 0,01 ms**).
   * **Neue berechnete Spalte / Formel auf 10M Zeilen / Trimmen / Suchen & Ersetzen in Spalte B:** Es wird **nur diese eine geänderte Spalte** (~80–150 MB statt 5 GB!) in eine neue Sidecar-Datei `sidecar_0005.arrow` geschrieben (identische 65.536er Batch-Teilung wie `base_0000.arrow`).
4. **Ref-Counted Temp Garbage Collector:**
   Der `UndoManager` hält maximal `MAX_UNDO = 25` Snapshots. Fällt ein alter Snapshot unten aus dem Stack (oder wird bei neuem Edit der Redo-Zweig verworfen), prüft der `TempStore`, auf welche `.arrow`-Dateien noch mindestens ein aktiver Snapshot verweist, schließt deren Reader und löscht verwaiste Dateien sofort von der Platte.

### 1.3 Thread-Sicherheit (Qt <-> Polars/PyArrow) & Windows-Spezifika
* **Unveränderliche Snapshots (Copy-on-Write):** Die GUI liest immer einen eingefrorenen `ViewState`. Hintergrund-Worker (`QRunnable` im `QThreadPool`) mutieren niemals Strukturen, auf die die GUI zugreift, sondern erzeugen im Hintergrund neue `.arrow`-Sidecars / `RowIndex`-Dateien und übergeben am Ende per `Qt.QueuedConnection`-Signal ein fertiges neues `TableSnapshot`-Objekt an den Main-Thread.
* **Viewport-Nachladen ohne Ruckler:** Bei einem Cache-Miss in `TableModel.data()` (z. B. schnelles Ziehen des Scrollbalkens von Zeile 0 auf Zeile 8.000.000) gibt `data()` sofort `""` zurück und reiht einen entprellten (`15 ms` Debounce, LIFO – nur die aktuell sichtbare Zielseite zählt!) `PageFetchJob` ein. Sobald die 1.024 Zeilen (~2 ms von SSD) als Python-Listen vorliegen, feuert `dataChanged(topLeft, bottomRight)`. Der UI-Thread blockiert **0,0 ms** – selbst auf langsamen Netzlaufwerken.
* **Windows `[WinError 32]` Vermeidung:** Unter Windows sperrt `mmap` Dateien hart gegen Löschen. Unser `BatchStore` kapselt Dateizugriffe hinter einem kleinen Pool normaler Datei-Reader (`pa.OSFile(str(path), "rb")` + `pa.ipc.open_file`), die im `TempStore.release_unused()` deterministisch per `.close()` geschlossen werden, bevor `Path.unlink(missing_ok=True)` aufgerufen wird.

### 1.4 Fehlertolerantes CSV-Einlesen (Zwei-Gang-Architektur)
Polars’ nativer Rust-CSV-Parser ist extrem schnell, unterstützt aber **nur UTF-8 / UTF-8-lossy**, nur **einzelne EOL-Bytes** (`\n` inkl. `\r\n`, aber **kein** klassisches `\r` oder gemischte `\r` + `\n`) und bricht bei **unescaped Quotes** (`24" Monitor`) häufig mit `ComputeError` ab. Deshalb nutzt der Importer zwei Gänge:

1. **Sniffer (`sniff_csv`, erste 256 KB):**
   * **Encoding:** Prüft BOM (`UTF-8-SIG`, `UTF-16LE/BE`), testet inkrementelles UTF-8 (`codecs.getincrementaldecoder("utf-8")().decode(sample, final=False)` – wichtig, damit ein genau an der 256-KB-Grenze abgeschnittener Umlaut nicht fälschlich als kaputtes UTF-8 gewertet wird!) und nutzt sonst `charset-normalizer` mit Vorzug für `cp1252` bei westeuropäischen Sonderzeichen (`€`, `–`, `äöüß`).
   * **Zeilenenden (`\r\n`, `\n`, `\r`, `mixed`):** Quote-bewusste Zählung außerhalb von Anführungszeichen.
   * **Trennzeichen & Quote-Char:** Bewertet Kandidaten (`[";", ",", "\t", "|"]` × `['"', "'", None]`) anhand minimaler Spaltenanzahl-Varianz über die ersten 150 logischen Zeilen.
2. **Gang 1 – Turbo-Pfad (Polars nativ):**
   Nur aktiv, wenn Encoding kompatibel zu UTF-8 ist, Zeilenenden `\n` oder `\r\n` sind und Quote-Char Standard ist. Falls Polars mitten in Zeile 4.200.000 auf ein kaputtes Quote stößt, fängt der Importer den Fehler ab und schaltet nahtlos auf Gang 2 um.
3. **Gang 2 – Universeller Fehlertoleranz-Pfad (Streaming C-`_csv` -> PyArrow IPC):**
   * Streamt die Datei über einen gepufferten Binär-Wrapper (entfernt `\x00`-NUL-Bytes bzw. ersetzt sie, zählt exakte gelesene Bytes für `0–100 %` Fortschrittsanzeige!) durch `io.TextIOWrapper(..., encoding=enc, errors="replace", newline="")`.
   * `errors="replace"` wandelt jedes defekte Byte verlustfrei und absturzsicher in das Unicode-Ersatzzeichen `\ufffd` (`U+FFFD`, „Fragezeichen in Raute“) um – exakt wie LibreOffice.
   * `newline=""` (bzw. ein benutzerdefinierter EOL-Splitter bei explizitem Override im Dialog) verarbeitet `\r`, `\n`, `\r\n` **gemischt in derselben Datei** und erhält echte Zeilenumbrüche innerhalb gequoteter mehrzeiliger Zellen!
   * `csv.reader(..., strict=False)` akzeptiert unescaped Quotes mitten im Text (`24" Monitor`), füllt zu kurze Zeilen mit `None` auf und schneidet überlange Zeilen entweder ab oder legt automatisch Zusatzspalten (`Spalte_N+1`) an.
   * Sammelt je `65_536` Zeilen, inferiert Datentypen (oder lässt bei **„Alles als Text laden“** alles strikt als `pa.string()` / `pl.String`, sodass führende Nullen wie `00123` garantiert erhalten bleiben!) und schreibt direkt in `base_0000.arrow`.

### 1.5 Duale Formel- & Python-Engine (ohne Speicherpflicht, Wert-Export)
Da beim Speichern nur der berechnete Ergebniswert in der CSV landen muss, speichern wir Ergebnisse direkt als Werte (kein schwerer Abhängigkeits-Graph über 10M Zellen nötig!), bieten aber exakt den Calc-Bedienkomfort:
1. **Calc-Modus (`=...` in Zelle / Formelleiste + Auto-Fill):**
   * Spaltenköpfe zeigen `A: Spaltenname`, `B: Preis` usw.
   * Unterstützt Zellbezüge (`A2`, `$B$1`), Bereiche (`SUM(B2:B5000)` / `SUMME(B:B)`) sowie englische **und deutsche** Calc-Funktionsnamen (`IF`/`WENN`, `SUM`/`SUMME`, `AVG`/`MITTELWERT`, `ROUND`/`RUNDEN`, `LEFT`/`LINKS`, `RIGHT`/`RECHTS`, `MID`/`TEIL`, `LEN`/`LÄNGE`, `TRIM`/`GLÄTTEN`, `UPPER`/`GROSS`, `LOWER`/`KLEIN`, `CONCAT`/`VERKETTEN`, `;` oder `,` als Argumenttrenner!).
   * **Der Auto-Fill-Trick für 10M Zeilen (`FormulaCompiler`):** Zieht der Nutzer das Ausfüllkästchen (oder macht einen **Doppelklick auf das kleine Quadrat unten rechts an der Zelle**), übersetzt ein kleiner `ast`-Compiler die Zellformel `=WENN(B2>100; RUNDEN(B2*1.19; 2); 0)` automatisch in einen nativen Polars-Ausdruck `pl.when(pl.col("c1") > 100).then((pl.col("c1") * 1.19).round(2)).otherwise(0)`. Damit werden **10 Millionen Zeilen in < 0,5 Sekunden** berechnet statt in 30 Sekunden Python-Schleife!
2. **Python-/Polars-Modus (Spalten-Transformation & Skript-Ausdruck):**
   * Dialog/Leiste mit Live-Vorschau auf den ersten 20 Zeilen (`Alt -> Neu` inkl. sofortiger Fehleranzeige).
   * Akzeptiert sowohl schnelle **Polars-Ausdrücke** (`c("Preis") * 1.19`, `c("PLZ").str.zfill(5)`) als auch **reinen Python-Code** (`val.strip().split("-")[0]` oder `f"{row['Vorname']} {row['Nachname']}"`), der sicher in 65k-Blöcken mit Fortschrittsbalken und Abbruch-Button ausgeführt wird.

---

## 2. Projekt- & Modulstruktur + Schnittstellen-Verträge

> **Status im Workspace (Contract-First Scaffolding bereits angelegt):**
> `AGENTS.md`, `pyproject.toml`, die Paketstruktur unter `src/csv_editor/`, die Dataclasses in `src/csv_editor/engine/types.py`, das Methodensignatur-Skelett `src/csv_editor/engine/csv_engine.py` sowie `tools/generate_torture_csv.py` existieren bereits fertig auf der Platte. Alle nachfolgenden Phasen füllen diese stabilen Verträge aus, ohne öffentliche Signaturen umzubenennen.

### 2.1 Verzeichnisstruktur
```text
csv_editor/
├── AGENTS.md                        # Dauerhafte Architektur-Regeln für KI-Modelle
├── IMPLEMENTATION_PLAN.md           # Dieser Fahrplan
├── pyproject.toml                   # Abhängigkeiten & Tooling (uv / pip)
├── tools/
│   └── generate_torture_csv.py      # Schneller Generator für 5–10M Zeilen Test-CSVs
├── src/
│   └── csv_editor/
│       ├── __init__.py
│       ├── main.py                  # QApplication Entrypoint, Theme, Exception-Hook
│       ├── engine/                  # KEINE Qt-Abhängigkeit (100 % headless testbar!)
│       │   ├── __init__.py
│       │   ├── types.py             # Dataclasses: CsvImportConfig, ColumnRef, TableSnapshot, FilterSpec, SortSpec
│       │   ├── sniffer.py           # Auto-Erkennung: Encoding, Delimiter, EOL (\r,\n,\r\n), Quote-Char
│       │   ├── importer.py          # Zwei-Gang Streaming-CSV -> 65k-Batch Arrow IPC Writer
│       │   ├── exporter.py          # Streaming IPC + Overlay + RowIndex -> CSV Writer
│       │   ├── temp_store.py        # Session-Temp-Ordner, Windows-sicherer Reader-Pool & RefCount-GC
│       │   ├── overlay.py           # Sparse In-Memory EditOverlay + Promotion zu Sidecar ab 100k Edits
│       │   ├── formulas.py          # Calc-Formelparser (=A2*B2, WENN/SUMME), Polars-Vektorisierer & Python-Eval
│       │   ├── operations.py        # Filter, Sort, Massen-Löschen, Dedup, Text-in-Spalten, Suchen/Ersetzen
│       │   └── csv_engine.py        # Zentrale Fassade: CsvEngine inkl. Undo/Redo-Stack & Page-Fetching
│       └── ui/                      # PySide6 GUI-Schicht
│           ├── __init__.py
│           ├── workers.py           # CancelToken, TaskWorker (QRunnable), ProgressDialog, DebouncedPageFetcher
│           ├── table_model.py       # VirtualCsvTableModel (QAbstractTableModel) + LRU PageCache
│           ├── table_view.py        # SpreadsheetTableView (Fill-Handle, Multi-Overwrite, Calc TSV Copy/Paste, Freeze)
│           ├── formula_bar.py       # Calc-Formelleiste ([Zelladresse] [fx | py] [Eingabe])
│           ├── dialogs/
│           │   ├── import_wizard.py # LibreOffice-artiger CSV-Import-Dialog mit Live-Vorschau
│           │   ├── export_dialog.py # CSV-Export-Optionen (Delimiter, Encoding, EOL, Quote)
│           │   ├── autofilter.py    # Spalten-Filter-Popup (Werte-Liste, Text-/Zahlen-/Leer-Filter)
│           │   ├── sort_dialog.py   # Multi-Spalten-Sortierdialog
│           │   ├── find_replace.py  # Suchen & Ersetzen (Ctrl+F / Ctrl+H)
│           │   ├── text_to_cols.py  # „Text in Spalten“-Assistent mit Vorschau
│           │   └── python_calc.py   # Berechnete Spalte / Python-Transformation mit 20-Zeilen-Live-Vorschau
│           └── main_window.py       # MainWindow: Menüs, Toolbar, Formelleiste, Frozen-Table-Container, Statusbar
└── tests/
    ├── conftest.py
    ├── test_sniffer_and_importer.py
    ├── test_engine_editoops_undo.py
    ├── test_filter_sort_mass_ops.py
    ├── test_formulas_and_python.py
    ├── test_ui_table_and_clipboard.py
    └── test_memory_and_scale.py     # Prüft < 750 MB RSS Limit via psutil
```

### 2.2 Abhängigkeiten (`pyproject.toml`)
```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "csv-editor"
version = "0.1.0"
description = "High-Performance CSV Editor (LibreOffice Calc Alternative for 10M+ Rows)"
readme = "IMPLEMENTATION_PLAN.md"
requires-python = ">=3.11"
dependencies = [
    "PySide6>=6.7.0",
    "polars>=1.20.0",
    "pyarrow>=17.0.0",
    "numpy>=1.26.0",
    "charset-normalizer>=3.3.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.2.0",
    "pytest-qt>=4.4.0",
    "psutil>=6.0.0",
    "ruff>=0.6.0",
    "pyinstaller>=6.10.0",
]

[project.scripts]
csv-editor = "csv_editor.main:main"

[tool.hatch.build.targets.wheel]
packages = ["src/csv_editor"]

[tool.pytest.ini_options]
testpaths = ["tests"]
qt_api = "pyside6"

[tool.ruff]
line-length = 100
target-version = "py311"
```

### 2.3 Zentrale Schnittstellen-Verträge (`src/csv_editor/engine/types.py` & `csv_engine.py`)
> **Wichtig für KI-gestützte Entwicklung:** Wenn diese Datentypen und Methodensignaturen in Phase 1 & 2 exakt so angelegt werden, passen alle späteren Dialoge und UI-Komponenten ohne Refactoring zusammen.

```python
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal
import threading
import polars as pl

BATCH_SIZE: int = 65_536          # Feste RecordBatch-Größe aller .arrow Dateien
INSERTED_ROW_BIT: int = 1 << 31   # Physische IDs >= 2^31 kennzeichnen manuell eingefügte Zeilen
ProgressCallback = Callable[[int, str], None]  # (percent: 0..100, status_text: str) -> None


@dataclass(slots=True)
class CancelToken:
    _event: threading.Event = field(default_factory=threading.Event)
    def cancel(self) -> None: self._event.set()
    @property
    def is_cancelled(self) -> bool: return self._event.is_set()
    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise OperationCancelledError("Operation abgebrochen.")


class OperationCancelledError(Exception):
    """Wird geworfen, wenn der Nutzer eine laufende Hintergrundoperation abbricht."""


@dataclass(slots=True)
class CsvImportConfig:
    path: Path
    encoding: str = "utf-8"                              # z.B. 'utf-8', 'utf-8-sig', 'cp1252', 'iso-8859-1', 'utf-16'
    delimiter: str = ";"                                 # ',', ';', '\t', '|', oder Einzelzeichen
    quote_char: str | None = '"'                         # '"', "'", oder None (Quoting deaktiviert)
    line_terminator: Literal["auto", "\r\n", "\n", "\r"] = "auto"
    has_header: bool = True
    skip_rows: int = 0
    all_as_text: bool = False                            # True => alle Spalten strikt pl.String (erhält führende Nullen!)


@dataclass(slots=True)
class CsvExportConfig:
    path: Path
    encoding: str = "utf-8"
    delimiter: str = ";"
    quote_char: str = '"'
    line_terminator: Literal["\r\n", "\n", "\r"] = "\r\n"
    include_header: bool = True


@dataclass(slots=True)
class SniffResult:
    detected_config: CsvImportConfig
    detected_eol_display: str                            # z.B. 'CRLF (\\r\\n)', 'LF (\\n)', 'CR (\\r)', 'Gemischt'
    preview_headers: list[str]
    preview_rows: list[list[str]]                        # Erste ~100 Zeilen für den Import-Assistenten
    had_encoding_replacements: bool                      # True, falls '\ufffd' (U+FFFD) im Sample auftrat


@dataclass(frozen=True, slots=True)
class SelectionStats:
    cell_count: int
    non_empty_count: int
    numeric_count: int
    sum_val: float | None = None
    avg_val: float | None = None
    min_val: float | None = None
    max_val: float | None = None


@dataclass(frozen=True, slots=True)
class ColumnRef:
    col_id: str                 # Stabile interne UUID/ID (bleibt bei Umbenennung gleich!)
    name: str                   # Sichtbarer Spaltenname im Header
    ipc_path: Path | None       # Pfad zur .arrow Datei (None bei rein leerer neu eingefügter Spalte)
    physical_name: str          # Spaltenname innerhalb der .arrow Datei
    dtype: pl.DataType          # pl.String, pl.Int64, pl.Float64, pl.Boolean


@dataclass(frozen=True, slots=True)
class FilterCondition:
    col_id: str
    op: Literal[
        "contains", "not_contains", "equals", "not_equals", "starts_with", "ends_with", "regex",
        "gt", "gte", "lt", "lte", "between", "is_empty", "not_empty", "in_set"
    ]
    value: Any = None
    value2: Any = None
    case_sensitive: bool = False


@dataclass(frozen=True, slots=True)
class SortSpec:
    col_id: str
    descending: bool = False
    nulls_last: bool = True


@dataclass(frozen=True, slots=True)
class TableSnapshot:
    """Unveränderlicher Dokumentzustand für O(1) Undo/Redo."""
    description: str                          # Beschreibung für 'Rückgängig: <description>'
    physical_row_count: int                   # Zeilenanzahl der Basis-/Sidecar-Batches
    columns: tuple[ColumnRef, ...]            # Aktive Spalten in Anzeigereihenfolge
    base_row_ids_path: Path | None            # None => 0..physical_row_count-1; sonst Pfad zu UInt32 .arrow
    total_rows: int                           # Anzahl existierender Zeilen (vor aktivem UI-Filter)
    view_row_ids_path: Path | None            # None => identisch zu base_row_ids; sonst gefilterte/sortierte UInt32 .arrow
    visible_rows: int                         # Aktuell im Grid sichtbare Zeilenanzahl
    active_filters: tuple[FilterCondition, ...] = ()
    active_sorts: tuple[SortSpec, ...] = ()
    overlay_version: int = 0                  # Verweist auf unveränderlichen EditOverlay-Snapshot
```

**Zentrale Fassade `CsvEngine` (Methoden-Signatur-Vertrag):**
```python
class CsvEngine:
    """Thread-sichere Backend-Fassade. Alle schweren Methoden akzeptieren CancelToken & ProgressCallback."""

    # Lifecycle & I/O
    def sniff(self, path: Path, override: CsvImportConfig | None = None) -> SniffResult: ...
    def load_csv(self, cfg: CsvImportConfig, cancel: CancelToken, progress: ProgressCallback) -> TableSnapshot: ...
    def export_csv(self, cfg: CsvExportConfig, only_visible: bool, cancel: CancelToken, progress: ProgressCallback) -> None: ...
    def close(self) -> None: ...  # Räumt alle Reader & Session-Temp-Dateien restlos ab

    # Schneller Viewport-Zugriff für VirtualCsvTableModel
    @property
    def current_snapshot(self) -> TableSnapshot: ...
    def fetch_page(self, start_visual_row: int, count: int, col_ids: list[str] | None = None) -> dict[str, list[Any]]: ...
    def get_cell_formula(self, visual_row: int, col_id: str) -> str | None: ...

    # Undo / Redo
    def can_undo(self) -> bool: ...
    def can_redo(self) -> bool: ...
    def undo(self) -> TableSnapshot: ...
    def redo(self) -> TableSnapshot: ...

    # Manuelles Grid-Editing (synchron < 10 ms bei kleinen Bereichen, Worker ab > 50k Zellen)
    def set_cells(self, edits: list[tuple[int, str, Any]], description: str = "Zellen bearbeiten") -> TableSnapshot: ...
    def fill_selection(self, row_slice: slice, col_ids: list[str], value_or_formula: str,
                       cancel: CancelToken, progress: ProgressCallback) -> TableSnapshot: ...
    def auto_fill(self, source_rows: slice, target_rows: slice, col_ids: list[str],
                  cancel: CancelToken, progress: ProgressCallback) -> TableSnapshot: ...
    def paste_tsv_block(self, start_row: int, start_col_idx: int, tsv_text: str,
                        cancel: CancelToken, progress: ProgressCallback) -> TableSnapshot: ...
    def insert_rows(self, visual_row: int, count: int) -> TableSnapshot: ...
    def delete_visual_rows(self, row_ranges: list[slice], cancel: CancelToken, progress: ProgressCallback) -> TableSnapshot: ...
    def rename_column(self, col_id: str, new_name: str) -> TableSnapshot: ...
    def insert_column(self, at_idx: int, name: str) -> TableSnapshot: ...
    def delete_columns(self, col_ids: list[str]) -> TableSnapshot: ...

    # Filtern, Sortieren, Suchen & Statistik
    def apply_filters_and_sort(self, filters: list[FilterCondition], sorts: list[SortSpec],
                               cancel: CancelToken, progress: ProgressCallback) -> TableSnapshot: ...
    def distinct_column_sample(self, col_id: str, limit: int = 1_000, cancel: CancelToken | None = None) -> tuple[list[str], bool]: ...
    def find_next(self, query: str, start_row: int, start_col: int, col_ids: list[str] | None,
                  regex: bool, case_sensitive: bool, cancel: CancelToken) -> tuple[int, str] | None: ...
    def replace_all(self, query: str, replacement: str, col_ids: list[str] | None,
                    regex: bool, case_sensitive: bool, cancel: CancelToken, progress: ProgressCallback) -> tuple[TableSnapshot, int]: ...
    def compute_selection_stats(self, row_ranges: list[slice], col_ids: list[str], cancel: CancelToken) -> SelectionStats: ...

    # Massen-Operationen & Berechnungen
    def delete_filtered_rows(self, keep_instead_of_delete: bool, cancel: CancelToken, progress: ProgressCallback) -> TableSnapshot: ...
    def delete_every_nth_row(self, n: int, offset: int, on_visible_only: bool, cancel: CancelToken, progress: ProgressCallback) -> TableSnapshot: ...
    def deduplicate(self, subset_col_ids: list[str], keep: Literal["first", "last"], cancel: CancelToken, progress: ProgressCallback) -> tuple[TableSnapshot, int]: ...
    def transform_text(self, col_ids: list[str], mode: Literal["trim", "upper", "lower", "title"], cancel: CancelToken, progress: ProgressCallback) -> TableSnapshot: ...
    def split_text_to_columns(self, col_id: str, delimiter: str, max_splits: int, cancel: CancelToken, progress: ProgressCallback) -> TableSnapshot: ...
    def preview_expression(self, expr_text: str, mode: Literal["calc", "polars", "python"], sample_rows: int = 20) -> list[tuple[Any, Any]]: ...
    def apply_expression_column(self, target_col_name: str, overwrite_col_id: str | None,
                                expr_text: str, mode: Literal["calc", "polars", "python"],
                                only_visible: bool, cancel: CancelToken, progress: ProgressCallback) -> TableSnapshot: ...
```

---

## 3. Phasenplan (~40 Stunden in 7 einzeln testbaren Arbeitspaketen)

| Phase | Fokus | Zeitbudget | Haupt-Artefakte |
| :--- | :--- | :---: | :--- |
| **Phase 1** | Setup, Torture-CSV-Generator, Sniffer & Streaming-Importer | **6 h** | `pyproject.toml`, `sniffer.py`, `importer.py`, `temp_store.py`, Generator |
| **Phase 2** | `CsvEngine`, Undo/Redo, 10M-Zeilen-Grid, Import-Assistent & Export | **6 h** | `csv_engine.py`, `table_model.py`, `import_wizard.py`, `exporter.py`, `workers.py` |
| **Phase 3** | Intensives Grid-Editing, Copy/Paste (Calc/Excel) & Spalten-Freeze | **6 h** | `overlay.py`, `table_view.py`, Spalten-Kontextmenüs, Dual-View-Freeze |
| **Phase 4** | Autofilter, Multi-Sortierung, Suchen/Ersetzen & Live-Statusleiste | **6 h** | `operations.py` (Teil 1), `autofilter.py`, `sort_dialog.py`, `find_replace.py` |
| **Phase 5** | Massen-Operationen (Gefilterte/n-te löschen, Dedup, Text-in-Spalten) | **5 h** | `operations.py` (Teil 2), `text_to_cols.py`, Aktions-Dialoge |
| **Phase 6** | Duale Formel- & Python-Engine + Calc-Auto-Fill (Ziehen/Doppelklick) | **7 h** | `formulas.py`, `formula_bar.py`, `python_calc.py`, Fill-Handle in `table_view.py` |
| **Phase 7** | 5-GB/8-GB-RAM-Härtetest, Windows-Lock-Audit, Shortcuts & Packaging | **4 h** | `test_memory_and_scale.py`, Startup-Crash-Cleanup, PyInstaller-Konfiguration |
| **Gesamt** | | **40 h** | |

---

### Phase 1 (6 h): Projekt-Fundament, Sniffer & Fehlertolerante Streaming-CSV-Ingestion

* **Ziel:** Beliebig defekte CSV-Dateien (bis 5 GB) werden rein im Backend (noch ohne GUI) zuverlässig analysiert (Encoding, Delimiter, EOL, Quote) und mit minimalem RAM-Bedarf (< 250 MB) in 65.536er Arrow-IPC-Batches überführt.
* **Akzeptanzkriterien:**
  1. `sniff_csv()` erkennt auf synthetischen Testdateien automatisch `,`, `;`, `\t`, `|`, Encodings (`UTF-8`, `UTF-8-SIG`, `CP1252`, `UTF-16LE`), Zeilenenden (`\r\n`, `\n`, `\r`, gemischt) und Quote-Zeichen (`"`, `'`, deaktiviert). Jede Option lässt sich per `CsvImportConfig` übersteuern.
  2. Ungültige Bytes in UTF-8/CP1252 werfen **niemals** eine Exception, sondern erscheinen als Unicode-Ersatzzeichen `\ufffd` (`U+FFFD`).
  3. „Alles als Text laden“ (`all_as_text=True`) erhält `"000123"` exakt als String `"000123"`.
  4. Jagged Rows (zu wenige oder zu viele Spalten in einzelnen Zeilen), unescaped Quotes (`24" Monitor`) und mehrzeilige gequotete Zellen werden fehlerfrei in `base_0000.arrow` (`BATCH_SIZE = 65_536`, `compression=None`) importiert.
  5. Import einer 5M-Zeilen-Testdatei bricht bei gesetztem `CancelToken` innerhalb von < 100 ms sauber ab und räumt seine Temp-Datei weg.
* **Worauf beim Prompten zu achten ist:**
  * Bestehe darauf, dass `csv.field_size_limit(min(sys.maxsize, 2_147_483_647))` gesetzt wird (sonst `OverflowError` unter Windows!).
  * Bestehe beim Encoding-Sniffing auf `codecs.getincrementaldecoder("utf-8")().decode(sample, final=False)`, damit ein am Ende des 256-KB-Samples halbierter Mehrbyte-Umlaut nicht als defektes UTF-8 fehlinterpretiert wird.
  * Verlange einen Binär-Stream-Wrapper, der `\x00`-Bytes entfernt/ersetzt und über die gelesene Dateiposition (`raw_stream.tell()`) den echten Fortschritt in Prozent meldet.

#### Copy-Paste-Prompt für Phase 1
```text
Kontext: Lies zuerst `AGENTS.md`, `src/csv_editor/engine/types.py`, `src/csv_editor/engine/csv_engine.py` und `tools/generate_torture_csv.py` (dieses Projekt-Skelett liegt bereits im Workspace – verändere KEINE bestehenden öffentlichen Klassennamen, Felder oder Methodensignaturen!).
Aufgabe – Implementiere Phase 1 (Backend-Ingestion & Sniffer, noch KEIN Qt-Code):

1. Richte falls nötig die virtuelle Umgebung gemäß `pyproject.toml` ein (`uv sync --extra dev` bzw. `pip install -e ".[dev]"`).
2. Implementiere `src/csv_editor/engine/temp_store.py`:
   - Verwaltet ein eindeutiges Session-Verzeichnis unter `tempfile.gettempdir() / f"csv_editor_{pid}_{uuid}"`.
   - Vergibt streng monoton steigende, unveränderliche Dateinamen (`base_0000.arrow`, `sidecar_0001.arrow`, `rows_0002.arrow`).
   - Verwaltet geöffnete `pyarrow.ipc.RecordBatchFileReader` über `pa.OSFile(str(path), "rb")` (KEIN dauerhaftes `mmap`, damit Windows keine `[WinError 32]`-Locks beim Löschen wirft!) mit deterministischem `release_unreferenced(referenced_paths: set[Path])` und `close_all()`.
3. Implementiere `src/csv_editor/engine/sniffer.py` (`sniff_csv`):
   - Liest maximal die ersten 256 KB binär.
   - Erkennt BOMs (`utf-8-sig`, `utf-16-le`, `utf-16-be`), prüft UTF-8 über `getincrementaldecoder("utf-8")().decode(sample, final=False)` und nutzt sonst `charset-normalizer` (bevorzuge `cp1252` gegenüber exotischen Codepages bei westeuropäischen Bytes 0x80–0x9F).
   - Erkennt quote-bewusst das Zeilenende (`\r\n`, `\n`, `\r` oder `Gemischt`).
   - Bewertet Delimiter `[";", ",", "\t", "|"]` und Quote-Chars `['"', "'", None]` über Konsistenz der Spaltenanzahl in den ersten 150 Zeilen.
   - Unterstützt das Übersteuern jedes einzelnen Parameters über ein übergebenes `CsvImportConfig` und liefert `SniffResult` mit 100 Vorschauzeilen.
4. Implementiere `src/csv_editor/engine/importer.py` (`import_csv_to_ipc`):
   - Nutzt `csv.field_size_limit(min(sys.maxsize, 2_147_483_647))`.
   - Streamt über einen Byte-Counting-Wrapper (ersetzt `\x00` durch `\ufffd`, meldet `progress(pct, msg)` und prüft `cancel.raise_if_cancelled()`) + `io.TextIOWrapper(..., encoding=cfg.encoding, errors="replace", newline="" if cfg.line_terminator == "auto" else cfg.line_terminator)`.
   - Liest Zeilen fehlertolerant (`strict=False`), behandelt `skip_rows` und `has_header=False` (generiert `Spalte_1..N`), füllt kürzere Jagged Rows mit `None` auf und erweitert/kappt längere Jagged Rows sauber auf die Header-Breite (bzw. legt bei längeren Zeilen im ersten Batch `Spalte_k` an).
   - Bei `all_as_text=True` werden alle Spalten strikt als `pa.string()` gespeichert (führende Nullen bleiben erhalten!). Bei `all_as_text=False` erfolgt saubere Typ-Inferenz (`Int64`/`Float64`/`String`) ohne Datenverlust bei gemischten Spalten.
   - Schreibt feste `RecordBatch`-Blöcke von exakt `BATCH_SIZE = 65_536` Zeilen unkomprimiert nach Arrow IPC.
5. Nutze das vorhandene `tools/generate_torture_csv.py` und erstelle `tests/test_sniffer_and_importer.py` mit umfassenden Pytest-Tests für alle genannten Edge-Cases. Führe `pytest` und `ruff check` aus, bis alles grün ist.
```

---

### Phase 2 (6 h): Core-Engine, Undo/Redo, 10M-Zeilen-Viewport-GUI, Import-Assistent & Export

* **Ziel:** Ein vollständiger vertikaler Durchstich: Eine 5M–10M-Zeilen-CSV im LibreOffice-artigen Import-Assistenten konfigurieren, öffnen, butterweich mit 60 FPS bis Zeile 10.000.000 scrollen und als CSV mit wählbarem Format wieder exportieren.
* **Akzeptanzkriterien:**
  1. Import-Assistent zeigt Dateivorschau (erste 100 Zeilen), erkannte Werte für Encoding, Trennzeichen, Zeilenende, Quote-Char sowie Checkboxen „Erste Zeile als Spaltenköpfe“, „Zeilen überspringen (N)“ und **„Alles als Text laden“**; jede Änderung aktualisiert sofort (< 100 ms) die Vorschautabelle.
  2. Scrollbar direkt von Zeile 1 auf Zeile 10.000.000 ziehen friert das Fenster **0 ms** ein; Anzeige erscheint innerhalb weniger Millisekunden.
  3. Fortschrittsdialog mit echtem Prozentbalken und funktionierendem „Abbrechen“-Button beim Laden und Exportieren.
  4. CSV-Export schreibt korrekte CSVs mit frei wählbarem Trennzeichen, Encoding, Quote-Char und Zeilenende (`\r\n` oder `\n`).
* **Worauf beim Prompten zu achten ist:**
  * `QTableView` **muss** `verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)` und `verticalHeader().setDefaultSectionSize(22)` setzen! Wenn das Modell `ResizeToContents` verwendet, friert Qt bei 10M Zeilen sofort komplett ein.
  * `VirtualCsvTableModel.data()` darf bei Cache-Miss **nicht** synchron im UI-Thread von Disk lesen, wenn das Lesen länger als 1 ms dauern könnte – nutze einen `LRU-PageCache` (8 Seiten à 1.024 Zeilen als Python-`dict[col_id, list]`) mit asynchronem Nachladen + Prefetch der Nachbarseite (`page - 1`, `page + 1`) und `dataChanged`-Signal.
  * Achte beim Schema-Upgrade aus Phase 1 darauf: Falls Batch 0 einer Spalte `Int64` war, aber Batch 50 plötzlich `"N/A"` enthält, speichere beim Import ohne `all_as_text` entweder nach Schema-Inferenz der ersten 2 Batches mit lossem Cast oder halte Rohwerte konsistent kompatibel (am saubersten: Typ-Inferenz über die ersten 131.072 Zeilen; tritt später ein unparsbarer String in einer Zahlenspalte auf, konvertiert der Importer die bisherigen Batches einmalig oder speichert gemischte Spalten direkt als `String`).

#### Copy-Paste-Prompt für Phase 2
```text
Kontext: Lies AGENTS.md und IMPLEMENTATION_PLAN.md. Phase 1 ist abgeschlossen und getestet.
Aufgabe – Implementiere Phase 2 (CsvEngine Basis, Exporter, Worker-Infrastruktur & Viewport-GUI):

1. Implementiere `src/csv_editor/engine/exporter.py`:
   - Streamt den aktuellen `TableSnapshot` (unter Berücksichtigung von `base_row_ids_path` bzw. `view_row_ids_path` bei `only_visible=True` sowie dem `EditOverlay`) in 65.536-Zeilen-Blöcken in eine Ziel-CSV mit konfigurierbarem Delimiter, Quote-Char, Encoding (`errors="replace"`) und Zeilenende (`\r\n`, `\n`, `\r`), inkl. `ProgressCallback` und `CancelToken`.
2. Fülle in der bestehenden `src/csv_editor/engine/csv_engine.py` die Methoden für Phase 2 aus (behalte alle vorhandenen Methodensignaturen unverändert bei!):
   - Verwaltet `TempStore`, aktuellen `TableSnapshot`, `undo_stack` und `redo_stack` (max. `MAX_UNDO_STEPS = 25`; ruft nach Push/Trim `temp_store.release_unreferenced(...)` auf).
   - Implementiert `sniff`, `load_csv`, `export_csv`, `fetch_page(start_visual_row, count, col_ids)` -> `dict[str, list[Any]]` (reine Python-Listen, KEINE lebenden PyArrow-Buffer zurückgeben!), `get_cell_formula` (gibt vorläufig `None` zurück), `can_undo()`, `can_redo()`, `undo()`, `redo()`, `close()`.
3. Implementiere `src/csv_editor/ui/workers.py`:
   - `TaskWorker(QRunnable)` für Hintergrundjobs mit Signalen `progress(int, str)`, `finished(object)`, `cancelled()`, `failed(str)`.
   - Modaler/nicht-modaler Fortschrittsbalken mit sofort wirksamem „Abbrechen“-Button (`CancelToken.cancel()`).
4. Implementiere `src/csv_editor/ui/table_model.py` (`VirtualCsvTableModel(QAbstractTableModel)`):
   - Hält einen `OrderedDict` LRU-`PageCache` von max. 8 Seiten (`PAGE_SIZE = 1024` Zeilen).
   - Header zeigt Calc-Stil `A: Name`, `B: Name` ... (`excel_col_name(idx)`).
   - Bei Cache-Hit in `data(index, Qt.DisplayRole)` reiner Listen-Lookup in < 1 µs. Bei Cache-Miss Rückgabe von `""` und Start eines entprellten Hintergrund-PageFetchers (LIFO, lädt Zielseite + benachbarte Seite) mit anschließendem `dataChanged.emit(...)`.
5. Implementiere `src/csv_editor/ui/dialogs/import_wizard.py`, `export_dialog.py`, `main_window.py` und `main.py`:
   - LibreOffice-inspirierter Import-Dialog mit Live-Vorschautabelle und Übersteuerungsmöglichkeit für Encoding, Delimiter (inkl. Freitextfeld), Quote-Char, Zeilenende (`Auto`, `CRLF \r\n`, `LF \n`, `CR \r`), Skip-Rows, Header-Checkbox und „Alles als Text laden“.
   - `MainWindow` mit Menü (Datei Öffnen, Speichern/Exportieren, Rückgängig, Wiederholen, Beenden), Toolbar, `QTableView` (`setUniformRowHeights(True)`, fixe Zeilenhöhe 22 px!) und Statusleiste (Zeilenanzahl + aktueller Prozess-RAM).
6. Schreibe Tests für Export, `fetch_page` am Dateiende und Undo/Redo-GC. Prüfe mit `pytest`.
```

---

### Phase 3 (6 h): Intensives Grid-Editing, Calc/Excel Copy-Paste & Spalten-Management

* **Ziel:** Echtes Tabellenkalkulations-Gefühl wie in LibreOffice Calc bei Einzelzellen, großen Mehrfachselektionen, Copy/Paste aus Calc/Excel und fixierten Spalten – ohne bei 10M Zeilen RAM zu verschwenden.
* **Akzeptanzkriterien:**
  1. Doppelklick oder `F2` / direktes Tippen editiert eine Zelle sofort; `Ctrl+Z` / `Ctrl+Y` macht den Edit in < 5 ms rückgängig/wiederherstellbar.
  2. Mehrfachselektion (z. B. 5.000 Zellen oder ganze Spalte): `Entf`/`Backspace` leert alle gewählten Zellen; Wert eingeben + `Ctrl+Enter` (oder Kontextmenü „Auswahl füllen“) schreibt den Wert in alle gewählten Zellen (ab > 100.000 Zellen automatische Promotion in eine Sidecar-`.arrow`-Datei im Worker!).
  3. `Ctrl+C` / `Ctrl+V` kompatibel mit LibreOffice Calc & Excel (RFC-4180 TSV mit `\t` und Anführungszeichen für mehrzeilige Zellen!). Paste von 50.000 Zeilen läuft stabil mit Undo-Support.
  4. Zeilen und Spalten manuell einfügen/löschen, Spalten umbenennen, ausblenden/einblenden und **erste N Spalten links fixieren („Spalten fixieren“)**.
* **Worauf beim Prompten zu achten ist:**
  * **Niemals** `text.split("\n")` für die Zwischenablage nutzen! Kopiert man aus LibreOffice Calc eine Zelle mit Zeilenumbruch, steht sie in `"..."`. Immer `csv.reader(io.StringIO(text), delimiter="\t")` und `csv.writer(..., delimiter="\t", lineterminator="\n")` verwenden!
  * Schutz bei `Ctrl+A` + `Ctrl+C` auf 10M Zeilen: Bei > 200.000 ausgewählten Zeilen Rückfrage-Dialog zeigen („Wirklich X Zeilen in die Zwischenablage kopieren?“), damit das Betriebssystem-Clipboard nicht einfriert.
  * Für „Spalten fixieren“ das bewährte Qt-Muster mit einer überlagerten linken `QTableView` (gleiches `TableModel`, gekoppelte vertikale `verticalScrollBar()`) verwenden.

#### Copy-Paste-Prompt für Phase 3
```text
Kontext: Lies AGENTS.md und IMPLEMENTATION_PLAN.md. Phasen 1–2 sind abgeschlossen.
Aufgabe – Implementiere Phase 3 (EditOverlay, Intensives Grid-Editing, TSV Copy/Paste & Spalten-Features):

1. Implementiere `src/csv_editor/engine/overlay.py` (`EditOverlay`):
   - Unveränderliche/Copy-on-Write Struktur `dict[col_id, dict[int, Any]]` (gekeyt über `physical_row_id`, NICHT `visual_row`, damit Edits auch nach späterem Filtern/Sortieren an der richtigen Zeile haften!).
   - Überschreitet eine Spalte im Overlay `100_000` Einträge, materialisiert eine Hilfsfunktion diese Spalte automatisch als neue Sidecar-`.arrow`-Datei (`BATCH_SIZE = 65_536`) und leert das Overlay dieser Spalte.
2. Erweitere `CsvEngine` um:
   - `set_cells`, `fill_selection`, `paste_tsv_block` (parst RFC-4180 TSV via `csv.reader(..., delimiter="\t")`; wächst über das Tabellenende hinaus automatisch per `insert_rows`), `insert_rows` (nutzt synthetische Row-IDs `INSERTED_ROW_BIT | idx`), `delete_visual_rows` (schreibt aktualisierten `UInt32` `base_row_ids_path`), `rename_column`, `insert_column`, `delete_columns`.
3. Implementiere `src/csv_editor/ui/table_view.py` (`SpreadsheetTableView(QTableView)`):
   - Flüssige Tastaturnavigation (`Tab`, `Enter`, `F2`, direktes Lostippen).
   - `Delete`/`Backspace` leert die gesamte Selektion; `Ctrl+Enter` im Editor schreibt den Wert in alle aktuell selektierten Zellen.
   - `Ctrl+C` / `Ctrl+V` / `Ctrl+X` im RFC-4180-TSV-Format (exakt kompatibel mit LibreOffice Calc & Excel inkl. mehrzeiliger Zellen; Warnung bei Copy > 200.000 Zeilen).
   - Spaltenkopf-Kontextmenü: Spalte umbenennen, Spalte links/rechts einfügen, Spalte löschen, Spalte ausblenden, „Alle Spalten einblenden“, **„Spalten bis hierher fixieren / Fixierung aufheben“** (sauberes Qt Frozen-Column-Overlay-View mit synchronisierter `verticalScrollBar`).
   - Zeilenkopf-Kontextmenü: N Zeilen oberhalb/unterhalb einfügen, ausgewählte Zeilen löschen.
4. Schreibe Unit- und `pytest-qt`-Tests in `tests/test_engine_editoops_undo.py` und `tests/test_ui_table_and_clipboard.py` (inkl. Multi-Line-Calc-Paste, Promotion > 100k Zellen und Undo/Redo über Zeilenlöschung + Zell-Edit hinweg).
```

---

### Phase 4 (6 h): Autofilter, Multi-Spalten-Sortierung, Suchen/Ersetzen & Live-Statusleiste

* **Ziel:** Millionen Zeilen blitzschnell wie in LibreOffice Calc filtern, mehrstufig sortieren, durchsuchen/ersetzen und in der Statusleiste sofort Auswertungen zur aktuellen Markierung sehen.
* **Akzeptanzkriterien:**
  1. Klick auf das Filter-Symbol im Spaltenkopf öffnet ein **Autofilter-Popup** mit Suchfeld, Checkbox-Werteliste (erste 1.000 eindeutige Werte + Hinweis bei mehr Werten), „(Leer)“ / „(Nicht leer)“ sowie Bedingungsfilter (`enthält`, `beginnt mit`, `=`, `!=`, `>`, `<`, `zwischen`, `Regex`). Aktive Filterspalten sind im Header visuell markiert (Trichter-Icon).
  2. Multi-Spalten-Sortierung (z. B. `Land ASC`, `Umsatz DESC`, numerisch korrekt statt lexikografisch bei Zahlenspalten, leere Zellen am Ende) sortiert 10M Zeilen in wenigen Sekunden rein über die benötigten Schlüsselspalten + `UInt32`-RowIndex (`<= 40 MB`).
  3. `Ctrl+F` / `Ctrl+H` (Suchen & Ersetzen): „Weitersuchen“ springt zur nächsten Fundstelle und scrollt das Grid dorthin; „Alle ersetzen“ (auf gesamter Tabelle oder gewählten Spalten, inkl. Regex-Option) erzeugt Sidecar-Spalten und ist voll Undo-fähig.
  4. **Statusleiste unten rechts (wie Calc):** Zeigt `Zeilen: 142.300 von 10.000.000 (gefiltert)` sowie für die aktuelle Zellmarkierung live `Anzahl`, `Numerisch`, `Summe`, `Mittelwert`, `Min`, `Max` (bei großen Selektionen > 50k Zellen asynchron im Hintergrund berechnet, sodass Spaltenklicks nie ruckeln!).
* **Worauf beim Prompten zu achten ist:**
  * **Kritischer Unterschied `base_row_ids` vs. `view_row_ids`:** Ein Filter verändert **nur** `view_row_ids_path` (`visible_rows`), löscht aber natürlich keine Daten! Editiert der Nutzer im gefilterten Zustand Zeile 3, muss `VirtualCsvTableModel` über `view_row_ids[3]` die echte `physical_row_id` nachschlagen, damit der Edit beim Aufheben des Filters erhalten bleibt!
  * Beim Sortieren von 10M Zeilen **nur** die 1–3 Sortierspalten + `__row_id__` (`UInt32`) in Polars laden (`projection pushdown`), niemals alle 50 Spalten!

#### Copy-Paste-Prompt für Phase 4
```text
Kontext: Lies AGENTS.md und IMPLEMENTATION_PLAN.md. Phasen 1–3 sind abgeschlossen.
Aufgabe – Implementiere Phase 4 (Autofilter, Multi-Sortierung, Suchen/Ersetzen & Statusbar-Schnellstatistik):

1. Implementiere in `src/csv_editor/engine/operations.py` (Teil 1) und binde in `CsvEngine` ein:
   - `apply_filters_and_sort(filters, sorts, cancel, progress)`: Streamt in 65.536er Batches NUR die in `filters` und `sorts` referenzierten Spalten (inkl. Merge von `EditOverlay` für diese Spalten!), wertet alle `FilterCondition`-Regeln vektorisiert mit Polars aus, sortiert falls `sorts` aktiv nur das kompakte Schlüssel-DataFrame + `__row_id__` (`pl.UInt32`) und schreibt das Ergebnis nach `view_row_ids_XXXX.arrow`.
   - `distinct_column_sample(col_id, limit=1000)`: Sammelt schnell bis zu `limit` eindeutige Werte für das Autofilter-Popup.
   - `find_next(...)` und `replace_all(...)`: Batch-basierte Suche ab `(start_row, start_col)` mit Wrap-Around sowie vektorisiertes `str.replace_all` (Literal & Regex) in neue Sidecar-`.arrow`-Spalten, inkl. Rückgabe der Trefferanzahl und vollem Undo.
   - `compute_selection_stats(...)`: Berechnet Anzahl, Numerische Anzahl, Summe, Mittelwert, Min, Max für beliebige Selektionsbereiche (versucht auch numerisch aussehende Textzellen inkl. deutschem Komma optional oder Punkt-Dezimalzahlen zu summieren).
2. Implementiere die UI-Dialoge `autofilter.py` (Header-Filter-Button pro Spalte + Popup), `sort_dialog.py` (beliebig viele Sortierebenen hinzufügen/entfernen + Direkt-Sortierung per Header-Klick), `find_replace.py` (`Ctrl+F` / `Ctrl+H`, nicht-modal).
3. Erweitere die Statusleiste in `MainWindow` um die entprellte (`100 ms`), asynchrone Auswahl-Schnellstatistik + Anzeige „X von Y Zeilen“ + Button „Alle Filter zurücksetzen“.
4. Ergänze umfassende Tests in `tests/test_filter_sort_mass_ops.py` (insbesondere: Filtern -> Zelle editieren -> Filter aufheben -> Edit sitzt an der korrekten Originalzeile!).
```

---

### Phase 5 (5 h): LibreOffice Massen-Operationen

* **Ziel:** Genau die Operationen, bei denen LibreOffice Calc im Alltag abstürzt („Gefilterte Zeilen löschen“, „Jede n-te Zeile löschen“, Duplikate entfernen, Textbereinigung, Text-in-Spalten), laufen auf 10M Zeilen stabil in Sekundenbruchteilen bis wenigen Sekunden.
* **Akzeptanzkriterien:**
  1. **„Gefilterte Zeilen löschen“** UND **„Nur gefilterte Zeilen behalten (Rest löschen)“** funktionieren auf 10M Zeilen in **< 1 Sekunde** über reines `UInt32`-RowIndex-Rechnen (`base_row_ids` abzüglich bzw. gleich `view_row_ids`, danach Filter zurücksetzen) und sind sofort per `Ctrl+Z` umkehrbar!
  2. **„Jede n-te Zeile löschen“** (mit einstellbarem `n >= 2`, Start-Offset z. B. ab Zeile 1 oder 2, wahlweise auf allen Zeilen oder nur auf aktuell sichtbaren/gefilterten Zeilen).
  3. **„Duplikate entfernen“** (Auswahl einer oder mehrerer Schlüsselspalten, Option „Erste behalten“ / „Letzte behalten“, Anzeige „X Duplikate entfernt“).
  4. **Text-Massenpflege:** Leerzeichen trimmen (`strip`), GROSSBUCHSTABEN, kleinbuchstaben, Titel-Schreibweise auf einer oder mehreren Spalten.
  5. **„Text in Spalten“:** Teilt eine Spalte anhand eines Trennzeichens (z. B. `,`, `;`, `-`, Leerzeichen) mit Live-Vorschau in `K` neue Sidecar-Spalten rechts neben der Quellspalte auf.
* **Worauf beim Prompten zu achten ist:**
  * Prüfe genau die Semantik von **„Gefilterte Zeilen löschen“** (wie in LibreOffice, wenn man alle sichtbaren Zeilen eines Filters löscht): Der Nutzer filtert z. B. `Status == "FEHLER"` -> sieht 200.000 Fehlerzeilen -> klickt **„Sichtbare/gefilterte Zeilen löschen“** -> diese 200.000 Zeilen verschwinden aus `base_row_ids`, der Filter wird geleert und die 9.800.000 guten Zeilen werden wieder angezeigt! Biete im Menü unmissverständlich beide Aktionen mit klarem Text an:
    * *„Aktuell sichtbare (gefilterte) Zeilen löschen“*
    * *„Nicht sichtbare Zeilen löschen (nur gefilterte behalten)“*

#### Copy-Paste-Prompt für Phase 5
```text
Kontext: Lies AGENTS.md und IMPLEMENTATION_PLAN.md. Phasen 1–4 sind abgeschlossen.
Aufgabe – Implementiere Phase 5 (Massen-Operationen inkl. Dialogen & Undo):

1. Erweitere `src/csv_editor/engine/operations.py` (Teil 2) und `CsvEngine`:
   - `delete_filtered_rows(keep_instead_of_delete, cancel, progress)`: Arbeitet rein auf den `UInt32`-Row-ID-Vektoren (`base_row_ids` vs. `view_row_ids`), schreibt einen neuen `base_row_ids_XXXX.arrow` OHNE eine einzige String-Spalte neu zu schreiben, hebt den erledigten Filter auf und legt einen Undo-Snapshot an.
   - `delete_every_nth_row(n, offset, on_visible_only, cancel, progress)`: Entfernt jede `n`-te Zeile (0-basiert ab `offset`) über Vektor-Maskierung auf dem `UInt32`-RowIndex.
   - `deduplicate(subset_col_ids, keep, cancel, progress)`: Lädt/streamt nur `subset_col_ids` + `__row_id__`, bestimmt per Polars `.unique(subset=..., keep=keep, maintain_order=True)` die überlebenden `UInt32`-IDs und gibt `(new_snapshot, removed_count)` zurück.
   - `transform_text(col_ids, mode, cancel, progress)`: Streamt die gewählten Spalten in 65.536er Blöcken durch Polars String-Methoden (`strip_chars`, `to_uppercase`, `to_lowercase`, `to_titlecase`) in neue Sidecar-`.arrow`-Dateien.
   - `split_text_to_columns(col_id, delimiter, max_splits, cancel, progress)`: Bestimmt die Zielspaltenanzahl (oder nutzt `max_splits`), teilt batchweise per Polars `.str.split_exact` / `.str.splitn` auf und fügt die neuen `ColumnRef`s direkt rechts neben `col_id` in den `TableSnapshot` ein.
2. Erstelle in `src/csv_editor/ui/dialogs/` kompakte, selbsterklärende Dialoge für:
   - „Jede n-te Zeile löschen“ (inkl. Vorschau, welche Zeilennummern betroffen sind),
   - „Duplikate entfernen“ (Spalten-Checkboxen mit „Alle auswählen/abwählen“),
   - „Text in Spalten“ (`text_to_cols.py` mit 20-Zeilen-Live-Vorschau).
   Binde alle Operationen ins Menü „Daten“ und die Toolbar ein (inkl. unmissverständlicher Beschriftung für „Gefilterte Zeilen löschen“ vs. „Nur gefilterte Zeilen behalten“).
3. Erweitere `tests/test_filter_sort_mass_ops.py` um Tests für alle 5 Massen-Operationen inkl. Undo/Redo.
```

---

### Phase 6 (7 h): Duale Formel- & Python-Engine + Auto-Fill (Ziehen & Doppelklick)

* **Ziel:** Sowohl klassische LibreOffice-Formeln (`=A2*B2`, `=WENN(C2>0; B2/C2; 0)`, `=SUMME(B2:B1000)`) inkl. Auto-Fill-Quadrat auf 10M Zeilen als auch direkte Python-/Polars-Ausdrücke ausführen. Beim Export wird sauber das berechnete Endergebnis gespeichert.
* **Akzeptanzkriterien:**
  1. **Formelleiste oberhalb des Grids** (wie LibreOffice Calc): Zeigt aktuelle Zelladresse (`C2`), Modus-Umschalter (`fx Formel` / `py Python`) und Eingabefeld.
  2. Eingabe von `=A2+B2` oder `=VERKETTEN(A2; "-"; B2)` oder `=SUMME(B2:B50000)` direkt in eine Zelle oder die Formelleiste berechnet sofort den Ergebniswert und zeigt ihn in der Zelle an (die zuletzt eingegebene Formel der Zelle bleibt während der Session im Speicher für die Formelleiste und Auto-Fill abrufbar; beim CSV-Speichern zählt allein der Ergebniswert).
  3. **Calc Auto-Fill-Kästchen (kleines Quadrat unten rechts an der Auswahl):**
     * Ziehen mit der Maus oder **Doppelklick auf das Quadrat** füllt Werte, Zahlenreihen (`1, 2 -> 3, 4, ...`) oder Formeln (`=B2*1.19` -> `=B3*1.19` ... bis Zeile 10.000.000!) nach unten aus.
     * Auf 10M Zeilen kompiliert `FormulaCompiler` Standard-Zeilenformeln automatisch in einen nativen Polars-Ausdruck (`pl.Expr`) und berechnet 10M Zeilen in **< 1 Sekunde** in eine Sidecar-`.arrow`-Spalte!
  4. **Dialog / Leiste „Berechnete Spalte & Python-Transformation“ (`Ctrl+E`):**
     * Modus **Polars-Ausdruck**: z. B. `(c("Netto").cast(pl.Float64) * 1.19).round(2)` oder `c("PLZ").str.zfill(5)`.
     * Modus **Python-Ausdruck**: z. B. `val.strip()[:5]` oder `f"{row['A']}_{row['B']}"` oder ein kleiner `def transform(batch_df): ...`-Block.
     * Zeigt vor dem Start auf Millionen Zeilen eine **sofortige 20-Zeilen-Live-Vorschau (`Alt -> Neu`)** inkl. verständlicher Fehlermeldung bei Tippfehlern!
* **Worauf beim Prompten zu achten ist:**
  * **Deutsche + Englische Calc-Syntax unterstützen:** In Deutschland trennt man in LibreOffice Calc Funktionsargumente mit Semikolon (`=RUNDEN(A2*1,19; 2)` bzw. Punkt/Komma-Toleranz!). Ein 25-zeiliger Tokenizer vor `ast.parse`, der außerhalb von String-Literalen `;` in `,` übersetzt und deutsche Funktionsnamen (`SUMME`->`SUM`, `MITTELWERT`->`AVG`, `WENN`->`IF`, `RUNDEN`->`ROUND`, `VERKETTEN`->`CONCAT`, `LINKS`->`LEFT`, `RECHTS`->`RIGHT`, `TEIL`->`MID`, `LÄNGE`->`LEN`, `GLÄTTEN`->`TRIM`, `GROSS`->`UPPER`, `KLEIN`->`LOWER`) mappt, macht die Bedienung 10x natürlicher!
  * Kein `eval()` ohne klaren lokalen Scope; im Python-Modus laufen Benutzer-Snippets lokal auf der eigenen Maschine (gewünscht!), aber immer eingepackt in `try/except` mit Zeilenvorschau und `CancelToken` zwischen jedem 65.536-Zeilen-Batch, sodass Endlosschleifen oder `ZeroDivisionError`/`TypeError` die App niemals zum Absturz bringen (`Fehler -> None` oder `#WERT!`-Option).

#### Copy-Paste-Prompt für Phase 6
```text
Kontext: Lies AGENTS.md und IMPLEMENTATION_PLAN.md. Phasen 1–5 sind abgeschlossen.
Aufgabe – Implementiere Phase 6 (Duale Formel- & Python-Engine + Calc Auto-Fill):

1. Implementiere `src/csv_editor/engine/formulas.py`:
   - Calc-Formel-Parser für Ausdrücke beginnend mit `=`:
     - Unterstützt Zellreferenzen (`A2`, `$A$2`, `AA100` -> 0-basierter Spaltenindex + Zeilenindex) und Bereichsreferenzen (`B2:B1000`, `B:B`) für Aggregate (`SUM`/`SUMME`, `AVG`/`MITTELWERT`, `MIN`, `MAX`, `COUNT`/`ANZAHL`).
     - Normalisiert `;` außerhalb von Strings zu `,`, `&` (String-Verkettung wie in Calc) und mappt sowohl englische als auch deutsche Calc-Funktionsnamen (`IF/WENN`, `ROUND/RUNDEN`, `ABS`, `LEFT/LINKS`, `RIGHT/RECHTS`, `MID/TEIL`, `LEN/LÄNGE`, `TRIM/GLÄTTEN`, `UPPER/GROSS`, `LOWER/KLEIN`, `CONCAT/VERKETTEN`, `REPLACE/ERSETZEN`).
   - `FormulaCompiler`: Übersetzt relative Zeilenformeln (z. B. `=WENN(B2>100; RUNDEN(B2*1.19; 2); 0)`) beim Auto-Fill nach unten direkt in einen vektorisierten Polars `pl.Expr`! Falls eine Formel nicht direkt vektorisierbar ist, automatischer Fallback auf 65.536er Batch-Evaluation.
   - Python-/Polars-Evaluator für Spaltenberechnungen:
     - Modus `polars`: Evaluiert `pl.Expr` mit Komfort-Hilfsfunktion `c("Spaltenname")` / `col_A`, `col_B` ...
     - Modus `python`: Unterstützt Zeilenausdrücke (`row["Name"]`, `A`, `B`, `val`, `math`, `re`, `datetime`) chunkweise über 65k-Batches; fängt Zeilenfehler optional als `None` oder `"#FEHLER"` ab statt abzubrechen.
2. Erweitere `CsvEngine` um `get_cell_formula`, `auto_fill` (Formel-Fill, Konstanten-Fill und lineare Zahlenreihen `1, 2 -> 3, 4...`), `preview_expression` und `apply_expression_column`.
3. Erweitere `SpreadsheetTableView` um das **Calc-Ausfüllkästchen** (6x6 px Quadrat unten rechts an der Selektion):
   - Ziehen nach unten/rechts zeigt Zielrahmen und ruft `auto_fill` auf.
   - **Doppelklick auf das Quadrat** füllt automatisch bis zum Ende der angrenzenden nicht-leeren Nachbarspalte (bzw. `visible_rows`) aus!
4. Implementiere `src/csv_editor/ui/formula_bar.py` und `src/csv_editor/ui/dialogs/python_calc.py` (`Ctrl+E`, mit 20-Zeilen-Live-Vorschau `Vorher -> Nachher`, Zielwahl „Neue Spalte“ / „Spalte überschreiben“ / „Nur sichtbare Zeilen“).
5. Schreibe umfangreiche Tests in `tests/test_formulas_and_python.py` (Einzelzelle, Bereichs-SUMME, 1M-Zeilen vektorisiertes Auto-Fill, deutsche `WENN`-Syntax, Polars- & Python-Transformation + CSV-Export des Endwerts).
```

---

### Phase 7 (4 h): 8-GB-RAM-Härtetest, Windows/Linux-Audit, UX-Polishing & Packaging

* **Ziel:** Produktionsreife Stabilität unter Extrembedingungen (5-GB-CSV bei knappem RAM), sauberes Aufräumen veralteter Temp-Ordner nach Abstürzen/Stromausfall und optionaler Build als ausführbare Anwendung.
* **Akzeptanzkriterien:**
  1. Automatisierter Härtetest (`tests/test_memory_and_scale.py`) generiert eine **5M-Zeilen-CSV (~1,5–2 GB)** mit allen Defekten, führt nacheinander *Import -> Filter -> Sortierung -> Formel-Auto-Fill auf 5M Zeilen -> Gefilterte Zeilen löschen -> 3x Undo -> CSV-Export* aus und verifiziert per `psutil`, dass der **Peak-RSS-Speicher der Python-Prozessinstanz zu jedem Zeitpunkt < 750 MB** bleibt!
  2. Nach `engine.close()` existieren **0 offene Datei-Handles** und das Session-Temp-Verzeichnis ist vollständig gelöscht (entscheidend für Windows!). Beim App-Start werden zudem verwaiste `csv_editor_<tote_pid>_*`-Ordner älter als 24h automatisch bereinigt.
  3. Vollständige Tastaturkürzel-Übersicht (`Ctrl+O`, `Ctrl+S`, `Ctrl+Z`, `Ctrl+Y`, `Ctrl+F`, `Ctrl+H`, `Ctrl+C`, `Ctrl+V`, `Ctrl+E`, `Ctrl+Space` Spalte markieren, `Shift+Space` Zeile markieren, `Home`/`Ctrl+Home`/`Ctrl+End`).
* **Worauf beim Prompten zu achten ist:**
  * Lass das Modell explizit prüfen, ob irgendwo noch ein Polars `DataFrame` oder `Series` unnötig in einer Instanzvariable gehalten wird oder ob `gc.collect()` vor dem Löschen großer Temp-Dateien aufgerufen werden sollte.

#### Copy-Paste-Prompt für Phase 7
```text
Kontext: Lies AGENTS.md und IMPLEMENTATION_PLAN.md. Phasen 1–6 sind abgeschlossen.
Aufgabe – Implementiere Phase 7 (RAM-Härtetest, Windows-File-Lock-Prüfung, UX-Feinschliff & Packaging):

1. Schreibe `tests/test_memory_and_scale.py`:
   - Erzeugt über `generate_torture_csv` eine große Testdatei (konfigurierbar über Env-Var `TORTURE_ROWS`, Default im schnellen CI-Lauf `1_000_000`, im Stresstest `5_000_000`).
   - Führt die komplette Kette aus: `load_csv` -> `apply_filters_and_sort` -> `auto_fill` (`=WENN(B2>50; RUNDEN(B2*1.19; 2); 0)`) -> `delete_filtered_rows` -> `undo` -> `redo` -> `export_csv` -> `close`.
   - Misst nach jedem Schritt mit `psutil.Process().memory_info().rss` den RAM-Verbrauch und prüft strikt `rss_mb < 750`.
   - Prüft nach `engine.close()`, dass das Session-Temp-Verzeichnis physisch nicht mehr existiert (beweist, dass auch unter Windows kein Datei-Handle geleakt ist!).
2. Baue in `temp_store.py` beim Start eine sichere Bereinigung verwaister alter `csv_editor_*`-Temp-Ordner ein (prüft per `psutil.pid_exists(pid)`, ob der erzeugende Prozess noch lebt).
3. Vervollständige alle LibreOffice-typischen Shortcuts (`Ctrl+Home`, `Ctrl+End`, `Ctrl+Space`, `Shift+Space`, Drag-&-Drop einer `.csv`-Datei direkt ins Hauptfenster zum Öffnen des Import-Assistenten) sowie einen globalen `sys.excepthook`-Fehlerdialog, damit unerwartete Ausnahmen niemals zum kommentarlosen Schließen des Fensters führen.
4. Erstelle ein kurzes `README.md` mit Startanleitung (`uv run csv-editor`) und einem PyInstaller-Einzeiler für Windows (`.exe`) und Linux. Führe die gesamte Test-Suite inkl. `ruff check` aus.
```

---

## 4. Test-Strategie & Synthetischer Torture-CSV-Generator

### 4.1 Referenz-Generator für 5–10M Zeilen mit Praxis-Defekten (`tools/generate_torture_csv.py`)
Dieser Generator schreibt **5–10 Millionen Zeilen in wenigen Sekunden** mit minimalem Speicherverbrauch (~20 MB RAM) direkt als Binärstream, damit gezielt **kaputte Byte-Sequenzen, gemischte Zeilenenden (`\r`, `\n`, `\r\n`), unescaped Quotes, mehrzeilige Zellen, führende Nullen und Jagged Rows** reproduzierbar erzeugt werden können:

```python
#!/usr/bin/env python3
"""Schneller Generator für riesige synthetische Torture-CSVs (1M–10M+ Zeilen)."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import time


def generate_torture_csv(
    out_path: Path,
    rows: int = 5_000_000,
    delimiter: bytes = b";",
    inject_chaos: bool = True,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Vorab gebaute Zeilen-Vorlagen für maximalen Durchsatz (~500 MB/s in reinem Python!)
    header = delimiter.join([
        b"id", b"artikel_nr", b"kunde", b"land", b"netto_preis", b"menge", b"status", b"kommentar"
    ]) + b"\r\n"

    # 10 realistische Basis-Muster, die zyklisch mit Zeilennummer kombiniert werden
    countries = [b"DE", b"AT", b"CH", b"NL", b"FR", b""]
    statuses = [b"OK", b"OK", b"OK", b"FEHLER", b"STORNO", b"   ungetrimmt   "]

    with open(out_path, "wb", buffering=8 * 1024 * 1024) as f:
        f.write(header)
        buf = bytearray()

        for i in range(1, rows + 1):
            id_b = str(i).encode("ascii")
            # Führende Nullen zum Testen von "Alles als Text laden"
            art_b = f"{i % 99999:08d}".encode("ascii")
            country = countries[i % len(countries)]
            price_b = f"{(i % 50000) * 0.37:.2f}".encode("ascii")
            qty_b = str((i % 25) + 1).encode("ascii")
            status = statuses[i % len(statuses)]

            # Wechselnde Zeilenenden (\r\n, \n, \r) in derselben Datei!
            if inject_chaos:
                eol = b"\r\n" if (i & 3) == 0 else (b"\n" if (i & 3) != 1 else b"\r")
            else:
                eol = b"\r\n"

            if inject_chaos and i % 97 == 0:
                # Fall A: Kaputtes UTF-8 Byte (0xFF, 0xFE) + CP1252 Euro (0x80) mitten im Namen
                kunde = b"M\xffller & S\xf6hne \x80 GmbH"
                note = b"Defektes Encoding muss als Platzhalter erscheinen"
                cols = [id_b, art_b, kunde, country, price_b, qty_b, status, note]
            elif inject_chaos and i % 131 == 0:
                # Fall B: Unescaped Quote mitten im Feld ("24" Monitor")
                kunde = b"TechCorp"
                note = b'24" Zoll Monitor ohne Escaping mitten im Satz'
                cols = [id_b, art_b, kunde, country, price_b, qty_b, status, note]
            elif inject_chaos and i % 257 == 0:
                # Fall C: Mehrzeilige gequotete Zelle inkl. eingebettetem Trennzeichen
                kunde = b'"Schmidt; Dr. Anna"'
                note = b'"Zeile 1 in Zelle\nZeile 2 mit ; Semikolon\r\nZeile 3"'
                cols = [id_b, art_b, kunde, country, price_b, qty_b, status, note]
            elif inject_chaos and i % 509 == 0:
                # Fall D: Jagged Row (zu WENIGE Spalten)
                cols = [id_b, art_b, b"KurzZeile"]
            elif inject_chaos and i % 997 == 0:
                # Fall E: Jagged Row (zu VIELE Spalten)
                cols = [id_b, art_b, b"LangZeile", country, price_b, qty_b, status, b"ok", b"EXTRA_1", b"EXTRA_2"]
            else:
                kunde = f"Kunde_{i % 250_000}".encode("ascii")
                note = b"" if (i % 5 == 0) else b"Standardauftrag"
                cols = [id_b, art_b, kunde, country, price_b, qty_b, status, note]

            buf.extend(delimiter.join(cols))
            buf.extend(eol)

            if len(buf) >= 4 * 1024 * 1024:
                f.write(buf)
                buf.clear()

        if buf:
            f.write(buf)

    dt = time.perf_counter() - t0
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Fertig: {rows:,} Zeilen ({size_mb:,.1f} MB) in {dt:.1f}s -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Erzeugt synthetische Groß-CSVs mit Edge-Cases.")
    parser.add_argument("--out", type=Path, default=Path("torture_5m.csv"))
    parser.add_argument("--rows", type=int, default=5_000_000)
    parser.add_argument("--clean", action="store_true", help="Deaktiviert defekte Bytes/Quotes/Jagged-Rows")
    args = parser.parse_args()
    generate_torture_csv(args.out, rows=args.rows, inject_chaos=not args.clean)
```

### 4.2 Test-Pyramide für die KI-Entwicklung

1. **Engine-Unit-Tests (schnell, < 3 Sekunden Laufzeit, nach jeder Phase Pflicht):**
   * **Encoding & EOL Matrix:** Testet alle Kombinationen aus `UTF-8`, `UTF-8-SIG`, `CP1252`, `ISO-8859-1`, `UTF-16LE` × `\r\n`, `\n`, `\r`, `mixed` × kaputte Bytes `\x81\xff\xfe` -> prüft, dass `load_csv` nie wirft und `\ufffd` im Zieltext steht.
   * **Führende Nullen:** Prüft `"00700"` mit `all_as_text=True` -> bleibt `"00700"` nach Import, Filter, Formel-Edit und Re-Export.
   * **Zeilen-Identität unter Filter & Sortierung:** Erzeugt 100.000 Zeilen, filtert auf 500 Zeilen, sortiert absteigend, editiert die erste sichtbare Zeile, löscht Zeile 2–10 der gefilterten Sicht, hebt Filter & Sortierung auf -> prüft exakt, dass die 9 Zeilen weg sind und der Edit auf der richtigen Ursprungs-ID liegt.
   * **Undo/Redo-Invarianz:** Für *jede* Engine-Methode gilt der generische Property-Test:
     `snap0 = engine.current_snapshot` -> Operation -> `snap1` -> `engine.undo()` -> Dateninhalt entspricht Bit-genau `snap0` -> `engine.redo()` -> Dateninhalt entspricht Bit-genau `snap1`.
2. **UI- & Integrations-Tests (`pytest-qt` im Offscreen-Modus `QT_QPA_PLATFORM=offscreen`):**
   * Prüft Viewport-Scrolling (`scrollToBottom()`, `scrollToTop()`), `Ctrl+C` / `Ctrl+V` mit mehrzeiligen LibreOffice-Zellen, `Ctrl+Enter` Mehrfach-Überschreiben und Ausfüllkästchen-Doppelklick.
3. **Speicher- & Skalierungs-Gate (`tests/test_memory_and_scale.py`):**
   * Harter Abnahmetest mit `psutil`: Öffnen, Filtern, Berechnen und Löschen auf 5M+ Zeilen darf **niemals mehr als 750 MB Prozess-RAM (RSS)** belegen und darf nach `.close()` keine offenen `.arrow`-Dateien hinterlassen.

---

## 5. Roadmap & Optionale Add-ons

### Phase 8 (Add-on, ~4–5 h): Anti-Mojibaker – Encoding-Reparatur mit Zielzeichensatz-Heuristik & visueller Vorschau

* **Motivation & Praxisnutzen:**
  Der normale Import-Sniffer (`sniffer.py`) erkennt fehlerhafte Encodings nur auf **Rohbytes** beim Öffnen. In der Praxis sind CSVs jedoch extrem häufig bereits **„eingebacken“ kaputt** (z. B. UTF-8 ohne BOM in Excel geöffnet und neu als UTF-8/CP1252 gespeichert: `fÃ¼r`, `MÃ¼ller`, `StraÃŸe`, Doppel-Mojibake `fÃƒÂ¼r`, oder Legacy-Exporte wie DOS `cp850` / `mac_roman` als `cp1252` gelesen) – oft sogar nur in einzelnen Spalten oder gemischt innerhalb derselben Spalte.
* **Funktionsprinzip:**
  1. **Zielzeichensatz-Erwartung (Top-3-Presets + Benutzerdefiniert):** Der Nutzer wählt den erwarteten Sonderzeichensatz über Presets für die **3 häufigsten Sonderzeichensätze**:
     * **Deutsch (`de`, Default):** `äöüßÄÖÜ€`
     * **Französisch (`fr`):** `éèêëàâçùûüîïôœæÉÈÊËÀÂÇÙÛÜÎÏÔŒÆ€`
     * **Spanisch (`es`):** `áéíóúüñ¿¡ÁÉÍÓÚÜÑ€`
     * sowie **Benutzerdefiniert** (freie Zeichenliste, z. B. für Polnisch, Italienisch, Skandinavisch, Türkisch).
  2. **Automatische Hypothesen-Rechnung auf Stichprobe:** Die Engine sammelt schnell eine Stichprobe von Zellen mit Nicht-ASCII-Zeichen aus der/den gewählten Spalte(n) (ohne Voll-Scan in den RAM). Finden sich kaum erwartete Ziel-Sonderzeichen, sondern überwiegend fremde Sonderzeichen (z. B. `Ã`, `¼`, `¶`, `Ÿ`, `„`, `‚`), probiert die Engine systematisch Rückumwandlungen (`text.encode(wrong_enc).decode(true_enc)` über relevante Codepages wie `cp1252`, `latin-1`, `iso-8859-15`, `cp850`, `mac_roman`, `utf-8`, inkl. 2-stufigem Doppel-Mojibake sowie optional `ftfy`-Fallback) und bewertet die Kandidaten nach Trefferquote auf erwartete Ziel-Sonderzeichen und Reduktion unerwarteter Zeichen.
  3. **Visuelle Vorher/Nachher-Vorschau:** Der Dialog zeigt die besten Kodierungs-Hypothesen (inkl. manueller Auswahl) samt Live-Vorschau betroffener Zellen (`fÃ¼r` -> `für`, `StraÃŸe` -> `Straße`, `espaÃ±ol` -> `español`, `cafÃ©` -> `café`), damit der Mensch vor dem Anwenden visuell prüfen kann.
  4. **Misch-Daten-Schutz & Out-of-Core-Ausführung:** Umschaltbarer Modus *„Nur verdächtige/reparierbare Zellen ändern“* (Standard, schützt bereits korrekte Umlaute in gemischten Dateien) vs. *„Alle Zellen der Spalte umwandeln“*. Die Ausführung läuft asynchron im `QThreadPool` über 65k-Batches mit Fortschrittsbalken, Abbruch-Token und schreibt das Ergebnis als **Spalten-Sidecar** (sofortiges Undo/Redo, RAM < 400 MB auch bei 10M Zeilen).
* **Akzeptanzkriterien:**
  1. Neues Engine-Modul `src/csv_editor/engine/mojibake.py` (100 % Qt-frei) mit `CHARSET_PRESETS` für die 3 häufigsten Sonderzeichensätze (`de`, `fr`, `es`) + benutzerdefinierte Zeichensätze, `analyze_column_mojibake(...)` (liefert gerankte `MojibakeCandidate`-Vorschläge inkl. Vorher/Nachher-Beispielen) und `repair_column_mojibake(...)` (Streaming über 65k-Batches -> neue Sidecar-Spalte + Undo-Snapshot).
  2. Erkennt und repariert zuverlässig:
     * UTF-8 als CP1252/Latin-1 gelesen (`fÃ¼r` -> `für`, `StraÃŸe` -> `Straße`, `â‚¬` -> `€`, `cafÃ©` -> `café`, `espaÃ±ol` -> `español`)
     * Doppel-Mojibake (`fÃƒÂ¼r` -> `für`)
     * Legacy-Codepage-Verwechslungen (z. B. `cp850` als `cp1252` gelesen, `mac_roman` als `cp1252` gelesen)
     * Gemischte Spalten (bereits korrektes `für` bleibt im Schutzmodus unverändert!).
  3. Neuer Dialog `src/csv_editor/ui/dialogs/mojibake_repair.py` erreichbar über Spalten-Kontextmenü (*„Encoding / Mojibake reparieren…“*) und Menü *Daten*, mit Preset-Auswahl (Deutsch / Französisch / Spanisch / Benutzerdefiniert), Kandidaten-Liste, Vorher/Nachher-Vorschautabelle und Option *„Neue Spalte anlegen“* vs. *„Spalte überschreiben“*.
  4. Unit-Tests in `tests/test_mojibake.py` für alle 3 Presets (`de`, `fr`, `es`), Doppel-Mojibake, Legacy-Codepages, Misch-Daten-Schutz sowie Undo/Redo-Invarianz.

#### Copy-Paste-Prompt für Phase 8 (Add-on)
```text
Kontext: Lies AGENTS.md und IMPLEMENTATION_PLAN.md (insbesondere Abschnitt 5, Phase 8).
Aufgabe – Implementiere das Add-on „Anti-Mojibaker“ (Encoding-/Mojibake-Reparatur mit Zielzeichensatz-Heuristik & Vorschau):

1. Erstelle `src/csv_editor/engine/mojibake.py` (streng ohne PySide6-Importe):
   - Definiere `CHARSET_PRESETS` für die 3 häufigsten Sonderzeichensätze:
     - `"de"` (Deutsch): `"äöüßÄÖÜ€"`
     - `"fr"` (Französisch): `"éèêëàâçùûüîïôœæÉÈÊËÀÂÇÙÛÜÎÏÔŒÆ€"`
     - `"es"` (Spanisch): `"áéíóúüñ¿¡ÁÉÍÓÚÜÑ€"`
   - Definiere Dataclasses `MojibakeCandidate(label, encode_as, decode_as, passes, score, sample_pairs)` und `MojibakeRepairConfig(col_ids, encode_as, decode_as, passes, only_suspicious, target_chars, in_place)`.
   - Implementiere `collect_non_ascii_sample(engine, col_id, max_samples=200, max_scan_batches=20)`: liest Batch-für-Batch nur die betroffene Spalte (Projektions-Pushdown!) und sammelt eindeutige Beispielwerte mit Nicht-ASCII-Zeichen.
   - Implementiere `detect_mojibake_candidates(samples, expected_chars=CHARSET_PRESETS["de"])`:
     - Prüft, ob erwartete Zielzeichen fehlen/selten sind und stattdessen unerwartete Sonderzeichen dominieren.
     - Testet systematisch Rückumwandlungen `(encode_as -> decode_as)` über `cp1252`, `latin-1`, `iso-8859-15`, `cp850`, `mac_roman`, `utf-8` (1-fach und 2-fach für Doppel-Mojibake).
     - Bewertet jede Hypothese über Zunahme der `expected_chars`, Abnahme unerwarteter Sonder-/Steuerzeichen und erfolgreiche fehlerfreie Rückkodierung; gibt die Top-Kandidaten mit `sample_pairs` (`[(original, repaired), ...]`) zurück.
   - Implementiere `repair_value(...)` mit Schutzmodus `only_suspicious=True` (lässt bereits saubere Werte mit erwarteten Zielzeichen unverändert und fällt bei `UnicodeEncodeError`/`UnicodeDecodeError` sicher auf den Originalwert zurück).
2. Erweitere `CsvEngine` (nur neue Methoden ergänzen, keine bestehenden Signaturen ändern!):
   - `analyze_mojibake(col_id, expected_chars=CHARSET_PRESETS["de"]) -> list[MojibakeCandidate]`
   - `apply_mojibake_repair(config, progress_cb=None, cancel_token=None) -> TableSnapshot` (Streaming in 65.536er Batches in neue Sidecar-`.arrow`-Datei, volle Undo/Redo-Integration).
3. Erstelle `src/csv_editor/ui/dialogs/mojibake_repair.py`:
   - Auswahl der Zielsprache/erwarteten Zeichen (Presets: „Deutsch“, „Französisch“, „Spanisch“ + „Benutzerdefiniert“).
   - Liste der erkannten Rückumwandlungs-Kandidaten (inkl. manueller Auswahl von `encode_as` / `decode_as` / Durchgänge).
   - Live-Vorschau-Tabelle (`Original` -> `Repariert`) mit Hervorhebung geänderter Werte.
   - Checkboxen: „Nur verdächtige Zellen umwandeln (Misch-Daten schützen)“ und „In neuer Spalte speichern“.
   - Integration ins Spalten-Kontextmenü und ins Menü „Daten“ (Ausführung asynchron über `TaskRunner` mit Fortschrittsdialog).
4. Schreibe Tests in `tests/test_mojibake.py` für alle 3 Presets (`de`, `fr`, `es`), UTF-8-als-CP1252, Doppel-Mojibake, CP850-als-CP1252, Misch-Daten-Schutz sowie Undo/Redo.
```

---

### Phase 9 (Add-on, ~5–6 h): Hintergrund-Rezept-Rekorder & 1-Klick-Vorlagen
> **Hinweis:** Der ursprünglich in Phase 9 enthaltene Python/Polars-String-Codegenerator (`export_recipe_to_polars_script`) wurde in **Phase 12** gezielt durch den fehlertoleranten Headless-CLI-Modus (`csv-editor run ...`) und `format_recipe_as_prompt()` ersetzt.

* **Motivation & Praxisnutzen:**
  Wiederkehrende CSV-Bereinigungen (z. B. wöchentliche 4-GB-Lieferanten-CSVs) erfordern oft exakt dieselbe Klickfolge: *Import mit CP1252 -> Spalte C filtern -> gefilterte Zeilen löschen -> Formel `=WENN(B2>100; B2*1.19; 0)` runterziehen -> Trimmen -> Mojibake reparieren -> Export*. Statt jedes Mal neu zu klicken oder manuell ein Skript zu schreiben, zeichnet der Editor die normale Arbeit im Hintergrund automatisch als lesbares **Rezept** auf.
* **Funktionsprinzip:**
  1. **Automatisches Hintergrund-Tracking (`RecipeRecorder`):**
     * Jede strukturierte Engine-Operation (Import-Config, Filter, Sortierung, Gefilterte Zeilen löschen, Duplikate entfernen, Spalte umbenennen/löschen/verschieben, Trimmen, Suchen & Ersetzen, Mojibake-Reparatur, Auto-Fill-Formel, Python-/Polars-Spaltenausdruck, Export-Config) wird als typisierter `RecipeStep` (JSON-serialisierbar, menschenlesbar) mitgeschnitten.
     * **Undo-Synchronisation:** Wird eine Aktion mit `Ctrl+Z` rückgängig gemacht, wird der zugehörige Schritt sauber aus dem aktiven Rezept entfernt (und bei `Ctrl+Y` wiederhergestellt).
  2. **Rezept-Panel / Dialog (Rezept-Ansicht):**
     * Zeigt die bisherigen Schritte als verständliche Liste (z. B. `1. Import (CP1252, ';')`, `2. Filter: Status == "STORNO"`, `3. Gefilterte Zeilen löschen`, `4. Formel-Spalte "Brutto": =WENN(B2>100; B2*1.19; 0)`, `5. Trimmen: Spalte "Kunde"`, `6. Export (UTF-8, ';')`).
     * Einzelne Schritte lassen sich vor dem Speichern deaktivieren oder löschen.
     * Unten zwei prominente Aktions-Buttons:
       * **„Als 1-Klick-Vorlage speichern“** (`.csvrecipe.json`):
         * Vorlagen können per **Drag-&-Drop** (neue 4-GB-CSV direkt auf eine Vorlage im Vorlagen-Drawer oder Startbildschirm ziehen) oder über *Datei -> Vorlage ausführen…* gestartet werden.
         * Führt alle Schritte vollautomatisch über `CsvEngine` im Hintergrund-Worker aus (Streaming, 65k-Batches, < 750 MB RAM, Fortschrittsbalken pro Schritt & Abbruch-Button) und schreibt direkt die fertige Zieldatei.
       * **„Als sauberes Python/Polars-Skript exportieren“** (`.py`):
         * Generiert ein **eigenständiges, gut lesbares und direkt lauffähiges Python-Skript** komplett **ohne GUI- und ohne `csv_editor`-Abhängigkeit** (nur Standardbibliothek + `polars`, z. B. für Linux-Server, Cronjobs, CI/CD).
         * Enthält CLI-Parameter (`argparse`: `--input`, `--output`), kommentierte Pipeline-Schritte, nutzt moderne Polars-Streaming-Syntax (`pl.scan_csv` / `collect(engine="streaming")` / `sink_csv`, `pl.String`) und übersetzt Calc-Formeln über den bestehenden `FormulaCompiler` direkt in sauberen Polars-Code (`pl.when(pl.col("Preis") > 100).then(...).otherwise(0)`).
* **Akzeptanzkriterien:**
  1. Neues Engine-Modul `src/csv_editor/engine/recipe.py` (100 % Qt-frei) mit:
     * Dataclasses `RecipeStep` und `Recipe` (JSON-Laden/Speichern mit Schema-Version `version: 1`).
     * `RecipeRunner`: Führt ein gespeichertes `Recipe` headless auf einer neuen Input-CSV aus und schreibt die Output-CSV (mit Schritt-Fortschritt und `CancelToken`).
     * `export_recipe_to_polars_script(recipe) -> str`: Erzeugt syntaktisch valides (`ast.parse`-geprüft!), PEP-8-sauberes Standalone-Python/Polars-Skript ohne `PySide6`- oder interne Paket-Imports.
  2. `CsvEngine` protokolliert alle unterstützten Transformationen im aktuellen `Recipe` (synchron zum `UndoManager`!).
  3. UI-Integration (`src/csv_editor/ui/dialogs/recipe_panel.py`):
     * Andockbares Panel oder Dialog *„Rezept & Automatisierung“* mit Schritt-Liste, Button **„Als 1-Klick-Vorlage speichern“**, Button **„Als sauberes Python/Polars-Skript exportieren“** (inkl. Code-Vorschau & Kopieren-Button) sowie **Vorlagen-Dropzone** (CSV auf Vorlage ziehen -> sofortige Ausführung mit Fortschrittsdialog).
  4. End-to-End-Tests in `tests/test_recipe_and_codegen.py`:
     * Zeichnet eine komplette Kette (*Import CP1252 -> Filter -> Gefilterte Zeilen löschen -> `=WENN(...)`-Formel -> Trimmen -> Export*) auf, speichert sie als `.csvrecipe.json`, wendet sie per `RecipeRunner` auf eine *zweite* CSV an und prüft das Ergebnis.
     * Exportiert dasselbe Rezept als Standalone-Python-Skript, führt das generierte `.py`-Skript per `subprocess.run([sys.executable, ...])` auf der zweiten CSV aus und verifiziert, dass die Ausgabe **identisch** zum `RecipeRunner`-Ergebnis ist!

#### Copy-Paste-Prompt für Phase 9 (Add-on)
```text
Kontext: Lies AGENTS.md und IMPLEMENTATION_PLAN.md (insbesondere Abschnitt 5, Phase 9).
Aufgabe – Implementiere das Add-on „Rezept-Rekorder, 1-Klick-Vorlagen & Standalone Python/Polars-Skript-Export“:

1. Erstelle `src/csv_editor/engine/recipe.py` (streng ohne PySide6-Importe):
   - Definiere `RecipeStep(kind, params, label, enabled=True)` und `Recipe(version=1, name, created_at, import_config, steps, export_config)` mit `to_json()` / `from_json()`.
   - Unterstützte Step-Typen: `filter`, `sort`, `delete_filtered_rows`, `deduplicate`, `rename_column`, `drop_column`, `reorder_columns`, `trim`, `find_replace`, `mojibake_repair`, `formula_column` (inkl. Calc-Formel & Polars-Ausdruck), `expression_column`.
   - Implementiere `RecipeRunner.run(recipe, input_path, output_path, progress_cb=None, cancel_token=None)`: führt das komplette Rezept über eine isolierte `CsvEngine`-Instanz aus (inkl. sauberem `engine.close()` im `finally`-Block, Streaming & RAM-Limit einhaltend).
   - Implementiere `export_recipe_to_polars_script(recipe) -> str`:
     - Erzeugt ein voll lauffähiges, sauber kommentiertes Standalone-Python-Skript mit `argparse` (`--input`, `--output`) und `polars` (moderne Syntax: `pl.String`, `sink_csv` / `collect(engine="streaming")`).
     - Nutzt den vorhandenen `FormulaCompiler` aus `formulas.py`, um Calc-Formeln wie `=WENN(B2>100; B2*1.19; 0)` direkt in lesbare Polars-Ausdrücke zu übersetzen.
     - Bei nicht-UTF-8-Encodings (z. B. `cp1252`) generiert das Skript eine saubere Streaming-Konvertierung bzw. `encoding`-Behandlung, damit es ohne `csv_editor`-Installation auf jedem Server/Cronjob läuft.
2. Integriere die automatische Rezept-Aufzeichnung in `CsvEngine`:
   - Halte den Rezept-Schritt synchron zu jedem `TableSnapshot` im `UndoManager`, sodass `undo()` / `redo()` automatisch auch das aktive Rezept synchron halten.
   - Ergänze `engine.get_active_recipe() -> Recipe`.
3. Erstelle `src/csv_editor/ui/dialogs/recipe_panel.py`:
   - Zeigt alle aufgezeichneten Schritte in Klartext (mit Checkbox zum Aktivieren/Deaktivieren einzelner Schritte).
   - Zwei klare Haupt-Buttons:
     1. „Als 1-Klick-Vorlage speichern“ (`.csvrecipe.json`) + Vorlagen-Manager/Dropzone im Hauptfenster (CSV per Drag-&-Drop auf Vorlage ziehen -> fragt optional nach Zieldatei oder speichert `<name>_processed.csv` und startet den Batch-Lauf im `TaskRunner`).
     2. „Als sauberes Python/Polars-Skript exportieren“ (mit Syntax-/Code-Vorschau, „Kopieren“ und „Als .py speichern“).
4. Schreibe End-to-End-Tests in `tests/test_recipe_and_codegen.py`:
   - Testet Aufzeichnung inkl. `undo()`/`redo()`-Synchronisation.
   - Testet `RecipeRunner` auf einer neuen CSV-Datei.
   - Führt das per `export_recipe_to_polars_script` generierte `.py`-Skript in einem echten Subprozess (`subprocess.run`) aus und prüft, dass das Ergebnis exakt mit dem `RecipeRunner`-Output übereinstimmt.
```


---

### Phase 10 (Add-on, ~1,5–2 h): Adaptiver RAM-Turbo-Modus (Vorstufe: Read-Cache & Speicherprofile)
> **Hinweis:** Die in Phase 10 eingeführten Profile (`"eco"`, `"auto"`, `"turbo"`) wurden in **Phase 14** von einem reinen Lese-Cache zu einem echten **Spillable RAM-First BlockStore (Write-Back mit 0 Bytes Temp-Disk-Write + automatischem LZ4-Disk-Spillover)** sowie chunked `collect_batches`-Import weiterentwickelt.

* **Motivation & Praxisnutzen:**
  In den Phasen 1–9 arbeitet die Engine bewusst im strengen **8-GB-Laptop-Sparmodus** (`< 400–750 MB RSS`), indem 65.536er Arrow-Batches konsequent von Disk gestreamt werden. Auf stärkeren Büro-PCs oder **AWS-VMs / WorkSpaces** (typisch 4 vCPUs / **16 GB RAM** bzw. 8 vCPUs / **32 GB RAM**) verschenkt reines Disk-Streaming jedoch enormes Tempo – insbesondere weil Standard-AWS-Festplatten (`EBS gp3`) auf **125 MB/s und 3.000 IOPS** gedrosselt sind. Gibt man dort kontrolliert mehr RAM frei, laufen wiederholtes Filtern, Suchen, Sortieren, Scrollen auf sortierten Sichten und Formel-Berechnungen **3x bis 10x schneller** komplett aus dem Arbeitsspeicher, ohne die Out-of-Core-Sicherheit bei übergroßen Dateien zu verlieren.
* **Funktionsprinzip:**
  1. **Drei Speicherprofile (`MemoryMode = Literal["eco", "auto", "turbo"]`):**
     * **`"eco"` (Sparmodus für 8-GB-Laptops):** Striktes Block-Cache-Budget von `256 MB` – garantiert weiterhin `< 750 MB` Prozess-RSS selbst bei 5-GB-Dateien (alle bestehenden Skalierungstests aus Phase 7 laufen in diesem Modus unverändert weiter!).
     * **`"auto"` (Standard auf Desktop & AWS):** Ermittelt beim Start und dynamisch über `psutil.virtual_memory().available` das sichere Cache-Budget (z. B. `50 %` des aktuell freien Systemspeichers, mindestens `256 MB`, gedeckelt auf max. `75 %` des freien RAMs). Auf einer 16-GB-AWS-Instanz stehen so automatisch **~5–6 GB RAM-Cache** bereit, auf einem knappen 8-GB-Laptop bleibt er automatisch klein.
     * **`"turbo"` / Manuelles Limit:** Frei einstellbares Budget in MB/GB über die Einstellungen.
  2. **Byte-budgetierter LRU-Spaltenblock-Cache im `TempStore`:**
     * `TempStore` kapselt ohnehin alle Batch-Lesezugriffe (`(ipc_path, batch_idx, col_name)`). Ein vorgeschaltetes `OrderedDict` hält einmal gelesene oder frisch berechnete PyArrow-/Polars-Spaltenblöcke direkt im RAM und führt exakt Buch über `sum(chunk.nbytes)`.
     * Passt eine 2–4 GB große CSV auf der 16-GB-AWS-Maschine ins Budget, wird die langsame EBS-Platte **nur ein einziges Mal** berührt – alle nachfolgenden Filter-, Such-, Sortier- und Formel-Läufe sowie das Scrollen nach komplexer Sortierung lesen in **0 ms Disk-I/O** mit voller RAM-Bandbreite (~30 GB/s).
     * Öffnet jemand trotzdem eine 12-GB-Datei, verdrängt der LRU-Cache die ältesten Blöcke nahtlos (`popitem(last=False)`), da jede Spalte weiterhin sicher als `.arrow`-Datei im Session-Temp-Ordner liegt (**kein Out-of-Memory-Absturz möglich**).
  3. **Polars Multi-Core Turbo-Import (Gang 1 aktivieren):**
     * Steht genügend freier RAM bereit (`available_ram >= 2.5 * file_size`, mindestens 2 GB frei) und erkennt `sniff_csv` kompatibles UTF-8 mit `\n`/`\r\n`, nutzt `importer.py` zuerst Polars’ parallelen Rust-Scanner über alle verfügbaren vCPUs (~5–10x schnellerer Erst-Import) und fällt bei `ComputeError` (z. B. unescaped Quotes mitten in der Datei) automatisch und verlustfrei auf den fehlertoleranten Streaming-Parser (Gang 2) zurück.
* **Akzeptanzkriterien:**
  1. `psutil` wird in `pyproject.toml` von `[project.optional-dependencies].dev` in die regulären `dependencies` verschoben.
  2. `TempStore` unterstützt ein zur Laufzeit änderbares `ram_budget_bytes`-Limit mit exaktem Byte-Accounting, LRU-Eviction und sofortiger Cache-Bereinigung bei `release_unreferenced(...)` sowie `close_all()`.
  3. Keine bestehenden öffentlichen Signaturen in `types.py` oder `csv_engine.py` werden gebrochen (nur optionale Parameter mit Default-Werten + neue Methode `engine.set_memory_mode(mode, custom_limit_mb=None)`).
  4. Menüpunkt unter *Ansicht / Einstellungen* (`Speichermodus: Automatisch | Sparsam (< 500 MB) | Turbo…`) + erweiterte Statusleisten-Anzeige (`RAM: 1.240 MB | Cache: 890 / 5.120 MB [Auto]`).
  5. Tests in `tests/test_adaptive_cache.py` prüfen:
     * Bei kleinem Budget (`64 MB`) greift die LRU-Verdrängung exakt und hält das Limit ein.
     * Bei großem Budget (`2 GB`) verursacht ein zweiter Filter-/Suchlauf auf denselben Spalten **0 physische Datei-Reads** im `TempStore` (100 % Cache-Hit-Rate).
     * `tests/test_memory_and_scale.py` bleibt im `"eco"`-Profil strikt unter `< 750 MB RSS`.

#### Copy-Paste-Prompt für Phase 10 (Add-on)
```text
Kontext: Lies AGENTS.md und IMPLEMENTATION_PLAN.md (insbesondere Abschnitt 5, Phase 10).
WICHTIG: Phasen 1–7 bleiben im "eco"-Profil weiterhin an das < 750 MB RSS Limit gebunden; in Phase 10 ergänzen wir ein konfigurierbares RAM-Budget für stärkere 16–32 GB Rechner / AWS-Instanzen, OHNE bestehende öffentliche Methodensignaturen in `types.py` oder `csv_engine.py` umzubenennen!

Aufgabe – Implementiere das Add-on „Adaptiver RAM-Turbo-Modus (LRU Arrow-Block-Cache & Multi-Core-Import)“:

1. Verschiebe `psutil>=6.0.0` in `pyproject.toml` in die regulären `dependencies`.
2. Erweitere `src/csv_editor/engine/types.py` rückwärtskompatibel um `MemoryMode = Literal["eco", "auto", "turbo"]` und `MemoryStatus(mode, rss_bytes, cache_used_bytes, cache_budget_bytes, hit_count, miss_count)`.
3. Erweitere `src/csv_editor/engine/temp_store.py` um einen Thread-sicheren, Byte-budgetierten `OrderedDict`-LRU-Cache für gelesene und neu geschriebene Spalten-Batches (`(path, batch_idx, col_name)`):
   - `"eco"`: festes Cache-Budget `256 * 1024 * 1024` Bytes (damit bleibt Gesamt-RSS sicher < 750 MB).
   - `"auto"`: berechnet das Budget über `psutil.virtual_memory().available` (50 % des aktuell freien RAMs, min. 256 MB).
   - `"turbo"`: nutzt ein benutzerdefiniertes Limit in MB (Default 70 % des freien RAMs).
   - Beim Verkleinern des Budgets zur Laufzeit sowie in `release_unreferenced` und `close_all` werden überzählige bzw. verwaiste Blöcke sofort aus dem Cache entfernt.
   - Vergrößere im `"auto"`/`"turbo"`-Modus ab >= 2 GB Budget auch die `VirtualCsvTableModel`-`PageCache`-Kapazität dynamisch von 8 auf 64 Seiten, damit schnelles Scrollen selbst auf komplett umsortierten 10M-Zeilen-Tabellen verzögerungsfrei bleibt.
4. Erweitere `src/csv_editor/engine/importer.py` um den optionalen Gang-1-Fastpath:
   - Wenn `memory_mode != "eco"`, genügend freier RAM vorhanden ist und `cfg.encoding` UTF-8-kompatibel sowie `line_terminator` in `("auto", "\n", "\r\n")` (ohne erkannte pure `\r`-Zeilen im Sniffer) ist, versuche den schnellen Multi-Core-Import über Polars (`pl.scan_csv` -> 65.536er unkomprimierte IPC-Batches). Fange `pl.exceptions.PolarsError` sauber ab und falle automatisch auf den fehlertoleranten Streaming-Importer (Gang 2) zurück.
5. Ergänze in `CsvEngine` `set_memory_mode(mode: MemoryMode, custom_budget_mb: int | None = None) -> MemoryStatus` und `get_memory_status() -> MemoryStatus` (Default im Konstruktor: `memory_mode: MemoryMode = "eco"` für deterministische Tests, in `MainWindow` beim App-Start auf `"auto"` umschaltbar und per `QSettings` speicherbar).
6. Ergänze im Menü „Ansicht“ / „Einstellungen“ die Auswahl des Speichermodus (`Automatisch (empfohlen)`, `Sparsam – 8 GB Laptop (< 500 MB)`, `Turbo – Workstation / AWS…`) und zeige Cache-Belegung + Modus kompakt in der Statusleiste an.
7. Schreibe `tests/test_adaptive_cache.py` (prüft LRU-Byte-Limit, 100 % Cache-Hits beim zweiten Scan ohne erneuten Disk-Read, sofortige Freigabe beim Wechsel von `"turbo"` auf `"eco"` sowie Fallback von Gang 1 auf Gang 2 bei kaputten Quotes) und stelle sicher, dass `tests/test_memory_and_scale.py` grün bleibt.
```

---

### Phase 11 (Add-on, ~1 h): Kaskadierender AutoFilter

* **Motivation & Praxisnutzen:**
  Sind bereits Filter auf *anderen* Spalten aktiv (z. B. `Land == "DE"`), soll das AutoFilter-Popup für `Stadt` wie in Excel / LibreOffice Calc kaskadierend nur noch die eindeutigen Werte der bereits durch die *übrigen* Spaltenfilter eingeschränkten Zeilen anzeigen. Für die aktuell geöffnete Spalte selbst bleiben deren bisherige Werte weiter sichtbar, damit man Häkchen problemlos wieder setzen kann.
* **Gestrichen:** Der ursprünglich hier vorgesehene Punkt *„Ausführbare `mode="python"`-Ausdrücke im Standalone-Polars-Skript-Export“* wurde bewusst gestrichen.
* **Akzeptanzkriterien:**
  1. `distinct_column_sample_op` / `CsvEngine.distinct_column_sample` unterstützt kaskadierendes Sampling (berücksichtigt aktive Filter aller *anderen* Spalten, schließt den eigenen Spaltenfilter aus; optionaler Parameter `cascade: bool = True` erhält volle Rückwärtskompatibilität).
  2. Test in `tests/test_filter_sort_mass_ops.py` für kaskadierendes 2-Spalten-AutoFilter-Verhalten (sowohl ohne als auch mit bereits aktivem Eigenfilter auf der Zielspalte sowie `cascade=False`).


---

### Phase 12 (Verschlankung / Refactoring, ~1–1,5 h): Polars-Codegenerator entfernen -> Headless-CLI (`csv-editor run`) & KI-Prompt-Export

* **Motivation & Praxisnutzen:**
  Der in Phase 9/11 gebaute String-Codegenerator (`export_recipe_to_polars_script`, > 600 Zeilen Template-Logik in `recipe.py`) hat in der Praxis zwei strukturelle Nachteile:
  1. **Fehlertoleranz-Lücke:** Ein generiertes Standard-Polars-Skript (`pl.scan_csv`) bricht genau an den kaputten Praxis-CSVs (CP1252-Sonderfälle, gemischte `\r`/`\n`-Zeilenenden, unescaped Quotes, Jagged Rows) ab, die unsere `CsvEngine` mühelos verarbeitet.
  2. **Unnötige Wartungslast im KI-Zeitalter:** Wer wirklich ein individuelles Server-Skript (Polars, DuckDB, SQL, S3-Upload) braucht, erhält aus einer sauberen Rezept-Beschreibung per KI in Sekunden besseren Code als aus einem starren Generator – und wer einfach nur die Vorlage automatisiert auf einem Server/Cronjob laufen lassen will, fährt mit einem **direkten Headless-CLI-Modus derselben Engine** zu 100 % konsistent und wartungsfrei.
* **Ziel der Verschlankung:**
  1. **Streichung des Polars-Skript-Generators:** Entfernt `export_recipe_to_polars_script` samt allen privaten Codegen-Hilfsfunktionen (~600 Zeilen Bloat) aus `src/csv_editor/engine/recipe.py`. `Recipe`, `RecipeStep` und `RecipeRunner` (die 1-Klick-Vorlagen-Ausführung) bleiben vollständig erhalten!
  2. **Headless-CLI für Server & Automatisierung (`csv-editor run`):**
     * Erweitert `src/csv_editor/main.py`, sodass neben dem normalen GUI-Start (`csv-editor` bzw. `csv-editor datei.csv`) der Subcommand
       `csv-editor run <vorlage.csvrecipe.json> --input <rein.csv> [--output <raus.csv>]`
       unterstützt wird.
     * **Wichtig:** Im `run`-Pfad wird **`PySide6` überhaupt nicht importiert**, sodass gespeicherte `.csvrecipe.json`-Vorlagen auch auf Headless-Linux-Servern / AWS-Instanzen ohne Grafikoberfläche mit exakt derselben fehlertoleranten Engine und Text-Fortschrittsanzeige durchlaufen!
  3. **Schlanker „Als KI-Prompt / Spezifikation kopieren“-Helfer (`format_recipe_as_prompt`):**
     * Statt 600 Zeilen Python-Codegenerator erzeugt eine ~30-zeilige Funktion `format_recipe_as_prompt(recipe: Recipe) -> str` eine präzise, menschen- und KI-lesbare Pipeline-Spezifikation (Import-Einstellungen, aktive Transformationsschritte in Klartext + JSON-Block, Export-Format).
  4. **Fokussierter Rezept-Dialog (`recipe_panel.py`):**
     * Behält Schritt-Checkliste, **„Als 1-Klick-Vorlage speichern (.csvrecipe.json)“**, **„Vorlage laden“** und die **Drag-&-Drop-Vorlagen-Dropzone** bei.
     * Ersetzt die rechte Polars-Codevorschau durch eine schlanke Vorschau von **CLI-Befehl (`csv-editor run ...`) + Rezept-Spezifikation** mit zwei Kopier-Buttons (*„CLI-Befehl kopieren“* & *„Als KI-Prompt / JSON kopieren“*).
* **Akzeptanzkriterien:**
  1. `src/csv_editor/engine/recipe.py` enthält keinen Polars-String-Codegenerator mehr (< 450 Zeilen statt > 1.000 Zeilen), exportiert dafür `format_recipe_as_prompt(recipe: Recipe) -> str`. Öffentliche Signaturen in `types.py` und `csv_engine.py` bleiben unangetastet.
  2. `csv-editor run vorlage.csvrecipe.json --input a.csv --output b.csv` läuft komplett ohne Qt/Display durch, gibt sauberen Fortschritt auf `stderr`/`stdout` aus und liefert Exit-Code `0` (bzw. `!= 0` bei Fehlern). `csv-editor` und `csv-editor datei.csv` starten weiterhin wie gewohnt die Desktop-GUI.
  3. `RecipePanelDialog` zeigt keine Polars-Skript-Export-Buttons mehr, sondern 1-Klick-Vorlagen, Dropzone, CLI-Einzeiler und KI-Prompt-Export.
  4. Alle Tests (inkl. aktualisierter `tests/test_recipe_and_codegen.py` für `RecipeRunner`, Undo/Redo-Sync, `format_recipe_as_prompt` und Headless-CLI `main(["run", ...])`) sowie `ruff check` laufen fehlerfrei durch.

#### Copy-Paste-Prompt für Phase 12 (Verschlankung)
```text
Kontext: Lies AGENTS.md und IMPLEMENTATION_PLAN.md (Abschnitt 5, Phase 12) sowie die bestehenden Dateien `src/csv_editor/engine/recipe.py`, `src/csv_editor/ui/dialogs/recipe_panel.py`, `src/csv_editor/main.py` und `tests/test_recipe_and_codegen.py`.
WICHTIG: Veränderte KEINE bestehenden öffentlichen Signaturen in `src/csv_editor/engine/types.py` oder `src/csv_editor/engine/csv_engine.py`!

Aufgabe – Implementiere Phase 12 (Verschlankung: Polars-Codegenerator entfernen -> Headless-CLI `csv-editor run` & KI-Prompt-Export):

1. Verschlanke `src/csv_editor/engine/recipe.py`:
   - Entferne `export_recipe_to_polars_script` und sämtliche nur für die Polars-Codegenerierung genutzten Hilfsfunktionen und ungenutzten Imports.
   - Behalte `RecipeStep`, `Recipe` und `RecipeRunner` unverändert funktionsfähig bei.
   - Implementiere `format_recipe_as_prompt(recipe: Recipe) -> str`: erzeugt eine kompakte, strukturierte Markdown-/Text-Spezifikation (Import-Parameter, nummerierte aktive Schritte in Klartext, Export-Parameter sowie den JSON-Block des Rezepts), ideal als Dokumentation oder direkter Prompt für beliebige KI-Modelle.
2. Erweitere `src/csv_editor/main.py` um den Headless-CLI-Modus:
   - Wenn `args[0] == "run"`: parse per `argparse` `<recipe_path>`, `--input` / `-i` (Pfad zur Quell-CSV) und optional `--output` / `-o` (Default: `<input_stem>_processed.csv`), OHNE `PySide6` oder `csv_editor.ui` auf Top-Level zu importieren (Lazy-Import von `run_app` nur im GUI-Zweig, damit `csv-editor run` auf Headless-Servern ohne Display läuft!).
   - Lade das `Recipe` aus der `.csvrecipe.json`-Datei, führe `RecipeRunner.run(...)` mit Konsolen-Fortschrittsausgabe aus und gib `0` bei Erfolg bzw. `1` mit klarer Fehlermeldung auf `stderr` zurück.
   - Alle anderen Aufrufe (`csv-editor` ohne Argumente oder `csv-editor pfad/zur/datei.csv`) starten weiterhin unverändert die GUI über `run_app(initial_file=...)`.
3. Passe `src/csv_editor/ui/dialogs/recipe_panel.py` an:
   - Entferne den Import und die Buttons für den Polars-Skript-Export.
   - Zeige im rechten Bereich eine schreibgeschützte Vorschau aus fertigem Headless-CLI-Befehl (`csv-editor run "<name>.csvrecipe.json" --input input.csv --output output.csv`) und `format_recipe_as_prompt(recipe)`.
   - Biete klare Buttons für „Als 1-Klick-Vorlage speichern (.csvrecipe.json)“, „CLI-Befehl kopieren“ und „Als KI-Prompt / Spezifikation kopieren“ sowie weiterhin die CSV-Drag-&-Drop-Dropzone.
4. Aktualisiere `tests/test_recipe_and_codegen.py`:
   - Entferne die alten Polars-Codegen-Tests und ersetze sie durch Tests für `format_recipe_as_prompt(recipe)` und den echten Headless-CLI-Aufruf `main(["run", str(recipe_file), "--input", str(in_csv), "--output", str(out_csv)])` (inkl. Prüfung, dass `out_csv` exakt dem erwarteten Ergebnis entspricht).
   - Führe `pytest` und `ruff check` über das gesamte Projekt aus, bis alles grün ist.
```

---

### Phase 13 (Stabilisierung & Datensicherheit, ~3 h): Atomarer Export, Echter Speicher-Workflow & UI-Bugfixes

* **Motivation & Praxisnutzen:**
  Für den produktiven Einsatz als Alltags-Alternative zu LibreOffice Calc müssen Überschreib-Vorgänge absturz- und abbruchsicher sein, das Dateiformat beim Speichern erhalten bleiben und subtile Interaktionsfehler in `SpreadsheetTableView` / `VirtualCsvTableModel` behoben werden.
* **Umfang & Akzeptanzkriterien:**
  1. **Atomarer CSV-Export (`exporter.py`):** Schreibt zunächst in eine versteckte `.part`-Datei im Zielordner (`flush` + `os.fsync`) und ersetzt die Zieldatei erst nach vollständigem Abschluss per `os.replace()`. Ein Abbruch (`OperationCancelledError`) oder Fehler löscht niemals eine bestehende Originaldatei.
  2. **Dialekt-Erhalt, Dirty-Tracking & `Strg+S` vs. `Strg+Umschalt+S` (`main_window.py`, `export_dialog.py`):**
     * Merkt sich beim Öffnen/Speichern Encoding, Trennzeichen, Quote-Char, Zeilenende und Header-Status.
     * Markiert ungespeicherte Änderungen mit `*` im Fenstertitel (synchron zu Undo/Redo) und warnt beim Schließen (`closeEvent`) oder Neu-Öffnen mit *Speichern / Verwerfen / Abbrechen*.
     * `Strg+S` speichert direkt atomar in die geöffnete Datei zurück (mit Sicherheitsrückfrage, falls aktive Filter Zeilen ausblenden); `Strg+Umschalt+S` öffnet den mit dem aktuellen Datei-Dialekt vorbelegten Export-Dialog.
  3. **Grid-, Formel- & Navigations-Korrekturen:**
     * **Frozen-Columns-Fix (`table_view.py`):** `_on_frozen_section_resized` ignoriert ausgeblendete Spalten `>= _frozen_column_count`, sodass Spalten `B..Z` beim Fixieren niemals auf `0 px` Breite kollabieren; `showEvent` synchronisiert die Overlay-Geometrie zuverlässig.
     * **Formel-Anzeige im `PageCache` (`table_model.py`):** `setData()` schreibt bei Formeln (`=...`) den berechneten Ergebniswert statt des Formeltexts in den `PageCache`.
     * **`Ctrl+R` (`fill_right_selection`):** Verschiebt relative Spaltenbezüge in Calc-Formeln (`=B2*1.19` -> `=C2*1.19`, `$B2` bleibt `$B2`) und verarbeitet große Bereiche ohne unbegrenzte Python-Tupel-Listen.
     * **Nicht-blockierendes `find_next` & `Ctrl+Pfeil`:** Weitersuche und Block-Sprünge auf großen Tabellen laufen asynchron über `TaskWorker` mit `CancelToken`.
     * **Spalten-Reihenfolge (`reorder_columns`):** In `CsvEngine` und `RecipeRunner` vollständig unterstützt; Qt-`&&`-Escaping in allen Dialog-Gruppentiteln bereinigt.

---

### Phase 14 (Kern-Upgrade, ~4 h): Spillable RAM-First `TempStore`, Chunked Polars-Import & LZ4-Disk-Spillover

* **Motivation & Praxisnutzen:**
  Auf **Amazon WorkSpaces / VDI / 16–32-GB-Workstations** mit gedrosselten EBS-/Netzwerk-Festplatten und aktivem Echtzeit-Virenscanner auf `%TEMP%` bremst unnötiges Durchschreiben unkomprimierter Multi-GB-`.arrow`-Dateien jede Aktion aus. Gleichzeitig muss dasselbe Tool im `"eco"`-Profil auf **8-GB-Laptops** weiterhin strikt unter `< 750 MB` Prozess-RSS bleiben.
* **Funktionsprinzip:**
  1. **Write-Back / Spillable `TempStore` (`temp_store.py`):**
     * Kapselt sämtliche Arrow-IPC-Schreib- und Lesezugriffe über `temp_store.create_writer(path, schema)` und `temp_store.open_reader(path)` (kein `pa.OSFile` außerhalb von `temp_store.py`!).
     * Solange die geschriebenen `65.536`-Zeilen-`RecordBatch`-Blöcke in `_cache_budget_bytes` passen (`"auto"` / `"turbo"`), verbleiben Basisdaten, `UInt32`-RowIndex-Dateien und Sidecar-Spalten **ausschließlich im RAM (`0 Bytes` Disk-Write, `0` angelegte `.arrow`-Dateien in `%TEMP%`)**.
     * Wird das Budget überschritten (z. B. im `"eco"`-Modus bei `128 MB`, bei sehr großen Dateien oder beim Herunterschalten des Speichermodus zur Laufzeit), lagert `TempStore` die ältesten Daten bzw. laufende Streams automatisch mit **`pa.ipc.IpcWriteOptions(compression="lz4")`** (~60–80 % kleiner bei vollem O(1)-Batch-Seeking) auf Disk aus.
  2. **Chunked Multi-Core Polars-Import (`importer.py`):**
     * Gang 1 nutzt `pl.scan_csv(...).collect_batches(chunk_size=65_536, lazy=True)` statt monolithischem `.collect()`. Dadurch entfällt der doppelte Voll-RAM-Peak, der Fortschritt und `CancelToken` greifen alle `65.536` Zeilen, und bei `PolarsError` (z. B. kaputtes Quote mitten in der Datei) wird der angefangene Stream verworfen und nahtlos auf Gang 2 umgeschaltet.
* **Akzeptanzkriterien:**
  1. Kein Engine-Modul außerhalb von `temp_store.py` ruft direkt `pa.OSFile` oder `pa.ipc.new_file` auf; alle Signaturen in `types.py` und `csv_engine.py` bleiben abwärtskompatibel (`MemoryStatus` ergänzt optionale Telemetrie-Felder mit Default `0`).
  2. Im `"turbo"`/`"auto"`-Modus mit ausreichendem Budget durchläuft eine komplette Sitzung (*Import -> Filter -> Sort -> Auto-Fill-Formel -> Mojibake-Reparatur -> Duplikate entfernen -> Undo/Redo*) mit **`disk_write_count == 0`** und **0 physischen `.arrow`-Dateien** auf Disk.
  3. Beim Überschreiten des Budgets oder Wechsel von `"turbo"` auf `"eco"` werden Daten verlustfrei LZ4-komprimiert auf Disk ausgelagert (`cache_used_bytes <= cache_budget_bytes`).
  4. `tests/test_memory_and_scale.py` bleibt im `"eco"`-Profil bei 1M–5M Zeilen strikt unter `< 750 MB RSS` und räumt beim Schließen alle Handles und Dateien restlos ab.


---

### Phase 15 (Add-on, ~3–4 h): Datumsformate umstellen & Spalten-Datumssteuerung wie in LibreOffice Calc

* **Motivation & Praxisnutzen:**
  Im CSV-Alltag treffen ständig unterschiedliche Datumsformate aufeinander: US-Exporte (`12/31/2026` bzw. mehrdeutiges `04/05/2026`), ISO-Zeitstempel (`2026-12-31T14:30:00`), deutsche Formate (`31.12.2026`, `31.12.26`), kompakte ERP-Daten (`20261231`) oder Excel-Serienzahlen (`46022`). In LibreOffice Calc löst man das an zwei Stellen:
  1. **Beim CSV-Import** über die Spaltentyp-Auswahl am Vorschau-Spaltenkopf (`Standard`, `Text`, `Datum (TMJ)`, `Datum (MTJ)`, `Datum (JMT)`), um mehrdeutige Tag/Monat-Dreher sofort richtig zu interpretieren.
  2. **In der geöffneten Tabelle** über *Zellen/Spalte formatieren (`Strg+1`)*, um eine Datumsspalte mit wenigen Klicks in jedes gewünschte Zielformat (z. B. `31.12.2026`, `2026-12-31`, `31.12.2026 14:30` oder ein eigenes Muster wie `TT.MM.JJJJ`) umzustellen – und chronologisch korrekt zu sortieren (`31.12.2025` vor `02.01.2026`!).
* **Funktionsprinzip:**
  1. **Engine-Modul `src/csv_editor/engine/dates.py` (100 % Qt-frei, vektorisiert über 65k-Batches):**
     * **Quellformat-Modi (Auto + explizite Reihenfolge wie in Calc):**
       * `"auto_dmy"` (Standard Europa: `TMJ` vor `MTJ`, erkennt ISO `YYYY-MM-DD`, `DD.MM.YYYY`, `DD/MM/YYYY`, `DD-MM-YYYY`, optionale Uhrzeit `HH:MM[:SS]`, ISO-8601 mit `T`/`Z`),
       * `"dmy"` (`Tag-Monat-Jahr / TMJ`),
       * `"mdy"` (`Monat-Tag-Jahr / MTJ` für US-CSVs wie `04/25/2026`),
       * `"ymd"` (`Jahr-Monat-Tag / JMT` inkl. `YYYYMMDD`),
       * `"excel_serial"` (Excel-Tageszahlen wie `45658`) & `"unix_ts"` (Sekunden/Millisekunden),
       * sowie benutzerdefiniertes Quellmuster.
     * **Zielformat-Bibliothek + LibreOffice-Formatcodes:**
       * Fertige Calc-Presets mit Beispielvorschau: `31.12.1999 (TT.MM.JJJJ)`, `31.12.99 (TT.MM.JJ)`, `1999-12-31 (JJJJ-MM-TT)`, `12/31/1999 (MM/TT/JJJJ)`, `31/12/1999 (TT/MM/JJJJ)`, `31.12.1999 13:37:00 (TT.MM.JJJJ HH:MM:SS)`, `1999-12-31 13:37:00`, `31. Dez 1999 (TT. MMM JJJJ)`, `Dezember 1999 (MMMM JJJJ)`, `Q4 1999 / KW`.
       * **Calc-Muster-Übersetzer:** Akzeptiert im Freitextfeld sowohl vertraute deutsche/englische Calc-Codes (`TT.MM.JJJJ`, `DD.MM.YYYY`, `JJJJ-MM-TT`, `HH:MM:SS`) als auch `strftime`-Codes (`%d.%m.%Y`) und übersetzt sie sauber für Polars `.dt.strftime(...)`.
     * **Fehlertoleranz (`keep_unparsed=True`):** Zellen mit Text wie `"offen"`, `"k.A."` oder ungültigen Daten werden **niemals** stillschweigend zu leeren Zellen gelöscht, sondern behalten ihren Originalwert!
     * **Out-of-Core-Ausführung:** Läuft Batch-für-Batch (`BATCH_SIZE = 65_536`) mit Polars-Vektorisierung über `TempStore` in eine neue Sidecar-Spalte (volles O(1)-Undo/Redo, RAM-First im `"auto"`/`"turbo"`-Modus, `< 750 MB` im `"eco"`-Modus).
  2. **Spaltentyp-Auswahl im Import-Assistenten (`import_wizard.py` & `importer.py`):**
     * Wie in LibreOffice Calc lässt sich im Import-Assistenten pro Vorschau-Spalte (per Klick auf den Spaltenkopf oder Dropdown über der ausgewählten Vorschau-Spalte) der Typ wählen: `Standard`, `Text`, `Datum (TMJ)`, `Datum (MTJ – US)`, `Datum (JMT)`.
     * Bei gewähltem Datumstyp normalisiert der Importer die Spalte direkt beim Einlesen verlustfrei ins gewählte Standard-Datumsformat (Default `JJJJ-MM-TT` oder `TT.MM.JJJJ` wählbar).
  3. **Dialog „Datumsformat umstellen…“ (`src/csv_editor/ui/dialogs/date_format_dialog.py`):**
     * Erreichbar per **`Strg+1`** (Calc-Standard!), Spaltenkopf-Kontextmenü (*„Datumsformat umstellen…“*) und Menü *Daten*.
     * Zeigt Quell-Interpretation (`Auto (TMJ)`, `TMJ`, `MTJ (US)`, `JMT`, …), Liste der LibreOffice-Zielformate, Eingabefeld für eigenen Formatcode (`TT.MM.JJJJ`), Zielwahl (*„Spalte überschreiben“* vs. *„Als neue Spalte einfügen“*) und eine **sofortige 20-Zeilen-Live-Vorschau (`Vorher -> Nachher`)**.
  4. **Chronologische Sortierung & Rezept-Integration (`operations.py` & `recipe.py`):**
     * Beim Sortieren erkennt `operations.py` deutsche und internationale Datumsspalten (`TT.MM.JJJJ`, `TT.MM.JJJJ HH:MM:SS`, `JJJJ-MM-TT`), sodass `"31.12.2025"` chronologisch korrekt **vor** `"02.01.2026"` sortiert wird!
     * Zeichnet Datums-Umstellungen automatisch als `RecipeStep` (`kind="convert_date_format"`) für 1-Klick-Vorlagen (`.csvrecipe.json`) und `csv-editor run` auf.
* **Akzeptanzkriterien:**
  1. Keine bestehenden öffentlichen Klassen-, Feld- oder Methodensignaturen in `types.py` und `csv_engine.py` werden umbenannt (`CsvImportConfig` erhält nur optionale Felder mit Default-Werten; `CsvEngine` ergänzt `preview_date_conversion` und `convert_date_format`).
  2. US-Datum `"04/05/2026"` wird mit Quelle `MTJ (US)` zu `"05.04.2026"` (`TT.MM.JJJJ`) und mit Quelle `TMJ` zu `"04.05.2026"`; unparsbare Werte (`"N/A"`) bleiben bei `keep_unparsed=True` erhalten.
  3. Sowohl LibreOffice-Formatcodes (`TT.MM.JJJJ`, `JJJJ-MM-TT HH:MM`) als auch `DD.MM.YYYY` und `%d.%m.%Y` funktionieren identisch.
  4. Eine auf `TT.MM.JJJJ` formatierte Spalte wird aufsteigend chronologisch sortiert (`02.01.2025`, `15.06.2025`, `01.01.2026` statt alphabetisch).
  5. Volle Unterstützung in Undo/Redo sowie in `RecipeRunner` / `csv-editor run`; alle Tests in `tests/test_dates.py` und bestehende Suiten laufen grün.

#### Copy-Paste-Prompt für Phase 15 (Add-on)
```text
Kontext: Lies AGENTS.md und IMPLEMENTATION_PLAN.md (Abschnitt 5, Phase 15) sowie `src/csv_editor/engine/types.py`, `src/csv_editor/engine/csv_engine.py`, `src/csv_editor/engine/importer.py`, `src/csv_editor/engine/operations.py`, `src/csv_editor/engine/recipe.py` und `src/csv_editor/ui/dialogs/import_wizard.py`.
WICHTIG: Benenne KEINE bestehenden Felder, Klassen oder Methodensignaturen um und halte dich strikt an die 65.536-Zeilen-Batch-Architektur über `TempStore` (kein `PySide6` unter `engine/`, kein `pyarrow` unter `ui/`).

Aufgabe – Implementiere Phase 15 („Datumsformate umstellen & Spalten-Datumssteuerung wie in LibreOffice Calc“):

1. Erweitere `src/csv_editor/engine/types.py` abwärtskompatibel (nur neue Typen bzw. optionale Felder mit Default am Ende bestehender Dataclasses):
   - `DateOrderMode = Literal["auto_dmy", "dmy", "mdy", "ymd", "excel_serial", "unix_ts", "custom"]`
   - `ImportColumnType = Literal["auto", "text", "date_dmy", "date_mdy", "date_ymd"]`
   - Ergänze auf `CsvImportConfig` optionale Felder mit Default: `column_types: dict[int, ImportColumnType] = field(default_factory=dict)` und `import_date_target_format: str = "YYYY-MM-DD"`.
   - Definiere `DateConversionConfig(col_ids, source_mode="auto_dmy", custom_source_format="", target_format="TT.MM.JJJJ", locale="de", keep_unparsed=True, in_place=True, new_col_name=None)`.

2. Erstelle `src/csv_editor/engine/dates.py` (100 % headless, ohne Qt):
   - Definiere `DATE_FORMAT_PRESETS` im LibreOffice-Calc-Stil (z. B. `TT.MM.JJJJ`, `TT.MM.JJ`, `JJJJ-MM-TT`, `MM/TT/JJJJ`, `TT/MM/JJJJ`, `TT.MM.JJJJ HH:MM`, `TT.MM.JJJJ HH:MM:SS`, `JJJJ-MM-TT HH:MM:SS`, `TT. MMM JJJJ`, `MMMM JJJJ`).
   - Implementiere `translate_calc_date_pattern(pattern: str) -> str`, das deutsche und englische Calc-Platzhalter (`JJJJ`/`YYYY` -> `%Y`, `JJ`/`YY` -> `%y`, `MMMM`, `MMM`, `MM` -> `%m`, `TT`/`DD` -> `%d`, `HH` -> `%H`, `mm`/Minuten nach `HH:` -> `%M`, `SS` -> `%S`, bei bereits vorhandenen `%`-Codes Durchreichung) inkl. deutschen/englischen Monatsnamen zuverlässig umsetzt.
   - Implementiere vektorisiertes Polars-Parsing pro `65_536`-Zeilen-Batch für alle `DateOrderMode`-Varianten (`auto_dmy`, `dmy`, `mdy`, `ymd`, `excel_serial`, `unix_ts`, `custom`). Nutze `pl.coalesce(...)` über gängige Trennzeichen-Varianten (`.`, `/`, `-`, ISO `T`), ohne unparsbare Strings zu verlieren (`keep_unparsed=True` fällt per `pl.coalesce([formatted, original])` auf den Originaltext zurück; leere Zellen bleiben leer).
   - Implementiere `preview_date_conversion(...) -> list[tuple[Any, Any]]` (erste 20 nicht-leere Beispielwerte `Vorher -> Nachher`) und `apply_date_conversion_op(...) -> tuple[TableSnapshot, int]` (schreibt geänderte/neue Spalten in 65.536er Batches über `temp_store.create_writer` als Sidecar-Spalten).

3. Binde die Datumsfunktionen sauber ein:
   - `importer.py` & `sniffer.py`: Wende gesetzte `cfg.column_types` (`text`, `date_dmy`, `date_mdy`, `date_ymd`) sowohl in der 100-Zeilen-Vorschau als auch beim Batch-Import an.
   - `operations.py`: Erweitere den Sortier-Schlüsselaufbau so, dass Textspalten, deren Werte überwiegend einem erkannten Datumsformat (`DD.MM.YYYY...`, `YYYY-MM-DD...`) entsprechen, chronologisch nach Zeitstempel statt alphabetisch sortiert werden!
   - `csv_engine.py` & `recipe.py`: Ergänze `preview_date_conversion` und `convert_date_format` in `CsvEngine`, zeichne den neuen `RecipeStep`-Typ `"convert_date_format"` synchron zum Undo-Stack auf und unterstütze ihn in `RecipeRunner` sowie `format_recipe_as_prompt`.

4. Implementiere die UI-Erweiterungen:
   - `import_wizard.py`: Ermögliche wie in LibreOffice Calc das Setzen des Spaltentyps pro Spalte in der Vorschautabelle (`Standard`, `Text`, `Datum (TMJ)`, `Datum (MTJ / US)`, `Datum (JMT)`) + Auswahl des Ziel-Datumsformats, mit sofortiger Aktualisierung der Vorschau.
   - `src/csv_editor/ui/dialogs/date_format_dialog.py`: Übersichtlich aufgebauter LibreOffice-artiger Dialog („Datumsformat umstellen“, Shortcut `Ctrl+1`, Spalten-Kontextmenü & Menü „Daten“) mit Quellformat-Wahl, Calc-Preset-Liste, Freitext-Formatcode (`TT.MM.JJJJ`), Checkbox „Nicht erkannte Texte unverändert lassen“, Auswahl „Spalte überschreiben / Neue Spalte“ und Live-20-Zeilen-Vorschau (`Original -> Formatiert`).

5. Schreibe umfassende Tests in `tests/test_dates.py`:
   - TMJ vs. MTJ (`"04/05/2026"` -> `"04.05.2026"` vs. `"05.04.2026"`), JMT, Zeitstempel mit Uhrzeit, Excel-Serienzahl, deutsche Monatsnamen, Calc-Formatcode-Translator (`TT.MM.JJJJ HH:MM:SS`).
   - Schutz unparsbarer Werte (`"k.A."` bleibt erhalten), Import-Spaltentyp `date_mdy` / `text`, chronologisches Sortieren auf `TT.MM.JJJJ`-Spalten, Undo/Redo sowie Rezept-Ausführung per `RecipeRunner` / `csv-editor run`.
   - Führe `pytest` und `ruff check` über das gesamte Projekt aus, bis alles grün ist.
```

---

### Phase 16 (Analyse & Schutz-Add-on, ~2,5–3 h): Mehr-Instanzen-Verhalten untersuchen & Dateisperren / Überschreib-Schutz wie in LibreOffice Calc

* **Motivation & Fragestellung:**
  Was passiert, wenn **zwei Instanzen des Programms** (auf demselben PC oder zwei Kollegen auf einem gemeinsamen Netzlaufwerk / AWS WorkSpaces Share) **dieselbe CSV-Datei gleichzeitig öffnen und speichern**?
  * **Aktueller Ist-Zustand der Architektur (Vorab-Befund):**
    1. *Temp-Daten (`TempStore`):* Jede Prozess-Instanz nutzt ein eigenes Verzeichnis `csv_editor_{pid}_{uuid}` -> **keine Kollision** bei Arrow-IPC- oder Undo-Dateien.
    2. *Gefahr 1 – Stiller Datenverlust („Lost Update“):* Da die Quell-CSV nach dem Streaming-Import geschlossen wird, können Instanz A und Instanz B dieselbe Datei gleichzeitig bearbeiten. Speichert A per `Strg+S` und kurz darauf B per `Strg+S`, **überschreibt B stillschweigend alle Änderungen von A**.
    3. *Gefahr 2 – Gleichzeitiges Lesen & Speichern unter Windows (`[WinError 32]`):* Während Linux `os.replace(part, target)` atomar über Inodes löst, wirft Windows `PermissionError: [WinError 32]`, falls Instanz B genau im Moment des Speicherns von Instanz A noch im mehrsekündigen Import-Stream auf derselben Datei liest (oder Excel/ein Virenscanner die Datei offen hält).
    4. *Gefahr 3 – Externe Änderungen ohne Lockfile:* Überschreibt ein externes ERP-Skript oder ein Texteditor die CSV im Hintergrund, merkt eine offene Editor-Instanz das beim nächsten `Strg+S` bisher nicht.
* **Ziel & Lösungsdesign (nach LibreOffice-Calc-Vorbild):**
  1. **Systematische Untersuchung & Mehr-Prozess-Reproduktionstest:**
     * Prüft mit zwei echten `CsvEngine`-Instanzen / Subprozessen alle 4 Überschneidungsfälle: (a) paralleles Öffnen & Lesen, (b) konkurrierendes Speichern (Lost-Update-Erkennung), (c) Speichern während laufendem Lese-Stream / gesperrter Zieldatei unter Windows-Semantik, (d) abgestürzte Instanz (tote PID) mit liegengebliebener Lockdatei.
  2. **Kooperatives Lockfile (`src/csv_editor/engine/file_lock.py`, 100 % Qt-frei):**
     * Legt beim regulären Öffnen atomar (`os.open(..., os.O_CREAT | os.O_EXCL | os.O_WRONLY)`) eine versteckte Nachbardatei `.~csv_editor.<dateiname>.lock#` mit JSON-Metadaten (`user`, `hostname`, `pid`, `opened_at`, `heartbeat_ts`) an (falls der Zielordner schreibgeschützt ist, automatischer Fallback in den Schreibgeschützt-Modus ohne Absturz).
     * **Absturz-Toleranz (kein „ewiges Lock“):** Liegt bereits ein Lockfile vor, prüft die neue Instanz bei identischem `hostname` per `psutil.pid_exists(pid)`, ob der Prozess überhaupt noch lebt. Ist die PID tot (oder auf Netzlaufwerken der Heartbeat abgelaufen), wird das verwaiste Lockfile automatisch übernommen!
     * Beim Schließen der Datei, Dateiwechsel oder Programmende (`closeEvent` / `atexit`) wird das eigene Lockfile zuverlässig entfernt.
  3. **LibreOffice-artiger Dialog beim Öffnen bereits gesperrter Dateien (`main_window.py`):**
     * Zeigt klar an: *„Die Datei ‚<Name>‘ wird bereits von <Benutzer> auf <Rechner> (seit HH:MM) bearbeitet.“*
     * Drei Optionen genau wie in LibreOffice Calc:
       * **„Schreibgeschützt öffnen“** (öffnet die Datei normal zum Ansehen/Filtern/Kopieren; Titel zeigt `[Schreibgeschützt]`, `Strg+S` öffnet automatisch *„Speichern unter…“* statt die gesperrte Datei zu überschreiben),
       * **„Arbeitskopie öffnen“** (lädt alle Daten editierbar ohne Zielpfad-Bindung, erstes `Strg+S` fragt nach neuem Dateinamen),
       * **„Abbrechen“**.
  4. **Fingerprint-Prüfung vor `Strg+S` + Windows-`os.replace`-Härtung (`exporter.py` & `main_window.py`):**
     * Speichert beim Laden/Speichern den Datei-Fingerprint (`st_mtime_ns`, `st_size`). Hat ein externes Programm (ohne Lockfile) die Datei auf Disk zwischenzeitlich verändert, warnt `Strg+S` vor dem Überschreiben (*„Datei wurde extern geändert – Überschreiben / Speichern unter… / Abbrechen“*).
     * In `exporter.py` erhält `os.replace(part_path, cfg.path)` einen kurzen Retry-Backoff (z. B. 5 Versuche über ~250 ms gegen kurzzeitige Windows-Defender-/Indexer-Handles) und räumt bei dauerhafter Dateisperre (z. B. Datei offen in Excel) die `.part`-Datei sauber auf, inklusive verständlicher deutscher Fehlermeldung.
* **Akzeptanzkriterien:**
  1. Keine bestehenden öffentlichen Signaturen in `types.py` oder `csv_engine.py` werden gebrochen.
  2. Öffnet Instanz 2 eine bereits in Instanz 1 geöffnete CSV, erkennt sie den aktiven Lock präzise mit Benutzer/Host/PID und bietet *Schreibgeschützt / Arbeitskopie / Abbrechen* an.
  3. Stammt ein Lockfile von einer nicht mehr existierenden PID auf demselben Rechner, wird es automatisch bereinigt und blockiert das Öffnen **nicht**.
  4. Wird die CSV außerhalb des Editors verändert, verhindert der Fingerprint-Check bei `Strg+S` ein unbeabsichtigtes blindes Überschreiben.
  5. Automatisierte Tests in `tests/test_concurrent_access.py` decken Lock-Erwerb, Konflikterkennung zwischen 2 Instanzen, Stale-PID-Übernahme, Read-Only-/Kopie-Verhalten, externen `mtime`-Konflikt sowie Windows-`PermissionError`-Cleanup bei `os.replace` ab.

#### Copy-Paste-Prompt für Phase 16 (Add-on)
```text
Kontext: Lies AGENTS.md und IMPLEMENTATION_PLAN.md (Abschnitt 5, Phase 16) sowie `src/csv_editor/engine/exporter.py`, `src/csv_editor/engine/temp_store.py`, `src/csv_editor/engine/csv_engine.py` und `src/csv_editor/ui/main_window.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Felder, Klassen oder Methodensignaturen in `types.py` oder `csv_engine.py` um und halte `src/csv_editor/engine/` komplett frei von `PySide6`.

Aufgabe – Untersuche das Verhalten bei 2 gleichzeitigen Programm-Instanzen auf derselben CSV-Datei und implementiere den LibreOffice-artigen Lockfile- & Überschreib-Schutz (Phase 16):

1. Prüfe zunächst im bestehenden Code alle Berührungspunkte bei konkurrierendem Zugriff zweier Instanzen (Import-Handles, `TempStore`-Isolation, `exporter.py` `.part`-Dateinamen & `os.replace`, `MainWindow` `Strg+S`-Pfad) und stelle sicher, dass `.part`-Dateien im Exporter pro Prozess eindeutig benannt sind (z. B. `.{filename}.{pid}.{uuid}.part`), damit selbst gleichzeitige Exporte niemals dieselbe `.part`-Datei teilen.

2. Erstelle `src/csv_editor/engine/file_lock.py` (100 % headless, ohne Qt):
   - Dataclasses `FileLockInfo(owner_user, hostname, pid, acquired_at, heartbeat_at, lock_path)` und `FileFingerprint(mtime_ns, size_bytes)`.
   - `DocumentLockManager`:
     - Erzeugt Lockdatei `.~csv_editor.<filename>.lock#` atomar via `os.open(..., os.O_CREAT | os.O_EXCL | os.O_WRONLY)`.
     - Falls bereits vorhanden: liest `FileLockInfo`; prüft bei gleichem Host über `psutil.pid_exists(pid)` (sowie Heartbeat-Alter für Netzlaufwerke), ob der haltende Prozess tot ist -> übernimmt verwaiste Locks automatisch! Ist der Prozess aktiv, gibt `acquire(...)` den Konflikt samt `FileLockInfo` zurück.
     - Falls das Verzeichnis der CSV keine Schreibrechte hat (`PermissionError` / Read-Only-Share), kein Absturz, sondern sauberer Hinweis für Read-Only-Modus.
     - `release()` löscht nur das eigene Lockfile (Prüfung auf eigene `pid`/Token) und wird zusätzlich per `atexit` abgesichert.
   - Hilfsfunktionen `capture_file_fingerprint(path) -> FileFingerprint | None` und `has_external_modification(path, expected_fp) -> bool`.

3. Härte `src/csv_editor/engine/exporter.py`:
   - Eindeutiger `.part`-Dateiname pro Exportvorgang.
   - Kurzer Retry-Backoff um `os.replace(part_path, target_path)` bei transientem `PermissionError` (Windows Virenscanner / kurzer Lese-Handle einer zweiten Instanz); bei endgültigem Fehlschlag zuverlässiges Löschen der `.part`-Datei und klare Fehlermeldung (z. B. falls die Datei in Excel exklusiv gesperrt ist).

4. Integriere den Mehr-Instanzen- & Überschreib-Schutz in `MainWindow` (`src/csv_editor/ui/main_window.py`):
   - Beim Öffnen einer CSV Lock prüfen: Bei aktivem Fremd-Lock LibreOffice-artigen Dialog anzeigen mit **„Schreibgeschützt öffnen“**, **„Arbeitskopie öffnen“** und **„Abbrechen“**.
   - Im Modus „Schreibgeschützt“ (`[Schreibgeschützt]` im Fenstertitel) leitet `Strg+S` sicher auf „Speichern unter…“ um; im Modus „Arbeitskopie“ hat das Dokument keinen gebundenen Zielpfad, sodass `Strg+S` ebenfalls nach einem neuen Dateinamen fragt.
   - Beim regulären Speichern (`Strg+S`) vor dem Export `has_external_modification(...)` prüfen: Wurde die Datei seit dem Öffnen/letzten Speichern extern verändert, Rückfrage-Dialog zeigen („Trotzdem überschreiben“, „Speichern unter…“, „Abbrechen“). Nach erfolgreichem Speichern Fingerprint & Lock-Heartbeat aktualisieren.
   - Beim Öffnen einer anderen Datei oder Schließen des Fensters bestehenden Lock zuverlässig freigeben.

5. Schreibe umfassende Tests in `tests/test_concurrent_access.py`:
   - Zwei parallele Instanzen / Engines öffnen dieselbe CSV: Instanz 1 hält Lock, Instanz 2 erkennt Konflikt mit User/PID; nach Release durch Instanz 1 kann Instanz 2 den Lock erwerben.
   - Verwaistes Lockfile mit nicht existierender PID wird automatisch bereinigt und übernommen.
   - Paralleler Lese-Import in Instanz 2 während Export in Instanz 1 kollidiert weder im `TempStore` noch bei `.part`-Dateien.
   - Externe Dateiänderung zwischen Laden und Speichern wird durch `has_external_modification` erkannt.
   - Simulierter `PermissionError` bei `os.replace` führt zu Retries und hinterlässt bei Fehlschlag keine verwaiste `.part`-Datei, während die Originaldatei intakt bleibt.
   - Führe `pytest` und `ruff check` aus, bis alles grün ist.
```

---

### Phase 17 (Stabilisierung & Datentyp-Ausbau, ~6–8 h): Bugfixes and Numerals (Numerische Spaltentypen vor & nach Import + Audit-Fehlerbehebung)

* **Motivation & Ausgangslage:**
  1. **Numerals (Zahlen als Spaltentyp beim Import, nachträglicher Spaltentyp-Wechsel & numerische Sortierung):**
     * Aktuell bietet der Import-Assistent pro Spalte nur `Standard`, `Text` und `Datum (TMJ/MTJ/JMT)` an — **keinen expliziten Zahlentyp** (`Zahl` / `Ganzzahl` / `Dezimalzahl`). Zudem übersteuert die standardmäßig gesetzte Option *„Alles als Text laden“* (`all_as_text=True`) pauschal alle `Standard`-Spalten zu `pl.String`, und deutsche Komma-Dezimalzahlen (`12,50`, `1.234,56`) werden selbst bei `all_as_text=False` nicht als `Float64` erkannt.
     * Ist eine CSV einmal geladen, existiert bisher **keine Möglichkeit**, den Datentyp einer Spalte nachträglich zwischen `Text` (`pl.String`) und `Zahl` (`pl.Float64` / `pl.Int64`) umzustellen.
     * **Gewünschte Semantik:** Lässt der Nutzer *„Alles als Text laden“* aktiv (oder stellt eine Spalte bewusst auf `Text`), bleibt sie `pl.String` und darf **alphabetisch** sortiert werden. Wählt der Nutzer jedoch **beim Import** oder **nachträglich in der geöffneten Tabelle** für eine Spalte einen Zahlentyp (`Zahl / Dezimal` bzw. `Ganzzahl`), wird sie als echter numerischer Arrow-/Polars-Typ (`Float64` / `Int64`) geführt und **numerisch korrekt** sortiert (`2` vor `10` vor `100`, inkl. negativer Werte und Dezimalstellen) — und lässt sich jederzeit wieder zurück auf `Text` stellen.
  2. **Systematische Behebung aller im Code-Audit gefundenen Bugs:**
     * Beseitigt sämtliche im Projekt-Audit identifizierten Fehler aus den Bereichen Dateisperren/Speicher-Sicherheit, Zeilen-Löschlogik, Sidecar-Typkoerzierung, Calc-Formel-Vektorisierung, Rezept-Aufzeichnung, Gang-1/Gang-2-Importparität und Qt-Tabellenansicht.

* **Lösungsdesign & Teilpakete:**

  1. **Numerals — Spaltentypen beim Import, nachträglicher Typwechsel & numerisches Sortieren (`types.py`, `numbers.py` / `operations.py`, `sniffer.py`, `importer.py`, `import_wizard.py`, `table_view.py`, `main_window.py`, `recipe.py`):**
     * **Vertrags-Erweiterung (`types.py`, 100 % abwärtskompatibel):**
       * Erweitere `ImportColumnType` um `"number"`, `"integer"`, `"float"` (bestehende Literale `"auto"`, `"text"`, `"date_dmy"`, `"date_mdy"`, `"date_ymd"` bleiben unverändert).
       * Definiere `ColumnTargetType = Literal["text", "number", "integer", "float"]`, `DecimalSeparatorMode = Literal["auto", "dot", "comma"]` und `ColumnTypeConversionConfig(col_ids, target_type, decimal_separator="auto", on_unparsable="null", in_place=True, new_col_name=None)`.
     * **Beim CSV-Import (`sniffer.py`, `importer.py`, `import_wizard.py`):**
       * Ergänze `IMPORT_COLUMN_TYPE_OPTIONS` im Import-Assistenten um `Zahl (Auto: Ganz-/Dezimalzahl)`, `Ganzzahl (Int64)` und `Dezimalzahl (Float64)` inkl. Vorschau-Badge (`[Zahl]`, `[Ganzzahl]`, `[Dezimal]`).
       * **Vorrangregel:** Ein explizit gesetzter Spaltentyp in `cfg.column_types[col_idx]` hat immer Vorrang vor dem globalen `cfg.all_as_text`-Häkchen (sodass z. B. PLZ/IDs per *„Alles als Text laden“* geschützt bleiben, während `Umsatz` gezielt als `Zahl` importiert wird — und umgekehrt). Unveränderte `Standard`-Spalten folgen `cfg.all_as_text` (bei `True` -> `pl.String` mit alphabetischer Sortierung; bei `False` -> automatische Typ-Inferenz).
       * Unterstütze beim numerischen Parsen sowohl Punkt-Dezimalzahlen (`1234.56`) als auch deutsche Komma-Dezimalzahlen (`12,50` sowie Tausenderpunkte `1.234,56`), konsistent in Gang 1 und Gang 2 sowie in der 100-Zeilen-Importvorschau.
     * **Nachträglicher Spaltentyp-Wechsel in der geöffneten Tabelle (`CsvEngine.convert_column_type` & `preview_column_type_conversion`):**
       * Streamt eine oder mehrere Spalten in festen `65.536`-Zeilen-Blöcken über `TempStore.create_writer()` in neue Sidecar-Spalten vom Typ `pl.String()` (`"text"`), `pl.Float64()` (`"float"` / `"number"`) oder `pl.Int64()` (`"integer"` — fällt bei `"number"` automatisch auf `Float64` zurück, sobald Nachkommastellen auftreten).
       * Nicht parsbare Textzellen beim Wechsel nach `Zahl` werden in der 20-Zeilen-Live-Vorschau samt Anzahl angezeigt und gemäß `on_unparsable` behandelt (`"null"` -> leere Zelle, mit vollem O(1)-Undo über den unveränderlichen Vorgänger-Snapshot).
       * Erreichbar über das Spaltenkopf-Kontextmenü (*„Spaltentyp ändern (Text / Zahl)…“*), das Menü *Daten* sowie als aufgezeichneter `RecipeStep` (`kind="convert_column_type"`) inkl. `RecipeRunner`-Unterstützung.
     * **Numerische Sortier- & Edit-Konsistenz (`operations.py`, `csv_engine.py`):**
       * Spalten mit `dtype in (pl.Int64, pl.Float64)` sortieren numerisch (`combined.sort(...)`), leere/`null`-Zellen gemäß `nulls_last`. Spalten mit `dtype == pl.String` (z. B. nach *„Alles als Text laden“* oder explizitem Wechsel auf `Text`) sortieren alphabetisch (bzw. chronologisch bei erkannten Datumsspalten).
       * **Schutz gegen Typ-Degradierung durch `EditOverlay`:** Werden in einer `Int64`/`Float64`-Spalte einzelne Zellen im Grid editiert, eingefügt oder geleert (`set_cells`, `fill_selection`, `paste_tsv_block`), werden numerische Eingaben (`"42"`, `"12,5"`, `"" -> None`) passend zum Spaltentyp koerziert; selbst falls ein Nutzer einen Freitext in eine numerische Spalte tippt, sortiert `apply_filters_and_sort_op` numerische Spalten weiterhin über `_numeric_expr(...)` numerisch statt das gesamte Sortier-Schema auf `pl.String` zurückzustufen.
       * Exakter `Int64`-Vergleich in `_build_filter_expr` (`equals` / `not_equals`): Vergleiche ganzzahlige Filterwerte auf `Int64`-Spalten direkt als `Int64` statt über `.cast(pl.Float64)`, um Präzisionsverlust bei großen IDs `> 2^53` zu vermeiden.

  2. **Kritische Datei-, Speicher- & Lockfile-Fixes (`main_window.py`, `file_lock.py`):**
     * **Kein Überschreiben fremder Dateien nach abgebrochenem Import (`load_csv_config`):** Ändere `_current_file`, `_doc_open_mode`, `_file_fingerprint` und `_active_export_template` **erst in `_on_loaded`** nach erfolgreichem Abschluss von `load_csv`. Merke vor dem Öffnen von Import-Assistent / Hintergrund-Import den vorherigen Lock-Zustand (`previous_file`, `previous_mode`) und stelle das Lockfile der weiterhin geöffneten Datei wieder her, falls der Nutzer im `ImportWizardDialog` oder im Import-`ProgressDialog` abbricht bzw. ein Importfehler auftritt.
     * **Lock-Prüfung vor „Speichern unter / Exportieren“ (`export_csv_config`):** Prüfe vor dem Start von `export_csv`, ob `cfg.path` bereits durch eine andere aktive Instanz gesperrt ist (`DocumentLockManager`), und verhindere bzw. warne vor dem Überschreiben gesperrter Zieldateien. Schlägt nach dem Export ein Lock-Erwerb wegen Fremd-Lock fehl, setze `_doc_open_mode = "read_only"` statt `"normal"`.
     * **Sicheres Drag-&-Drop von `.json`-Dateien (`dropEvent`):** Fange Fehler in `Recipe.load(p)` innerhalb des `QTimer.singleShot`-Callbacks sauber mit `try/except` und `QMessageBox.critical` ab.

  3. **Engine-Fixes: Löschlogik, Sidecar-Schema-Widening, Gelöschte-Zeilen-Maskierung & GC-Thread-Sicherheit (`operations.py`, `csv_engine.py`, `formulas.py`, `mojibake.py`, `dates.py`):**
     * **`delete_filtered_rows_op` auf nur sortierten Tabellen (`operations.py`):** Prüfe `if not snapshot.active_filters: return snapshot` statt nur `snapshot.view_row_ids_path is None`, damit *„Gefilterte Zeilen löschen“* auf einer ungefilterten, lediglich sortierten Tabelle niemals alle Zeilen löscht.
     * **Verlustfreies Schema-Widening bei Batch-Typkonflikten (`formulas.py`, `csv_engine.py`):** Ersetze den fehlerhaften `except Exception:`-Block in `apply_expression_column_op`, `_stream_compiled_formula_to_sidecar` und `_fill_right_columns` (der bei `target_arrow_type = pa.int64()` nach String-Umwandlung erneut mit `ValueError` auf `"#FEHLER"` abstürzt bzw. Floats per `int(1.5)` abschneidet). Tritt in einem späteren Batch ein `float` (bei `int64`) oder `str`/`"#FEHLER"` auf, erweitere die bisher geschriebenen Sidecar-Batches analog zu `_widen_existing_ipc_file` über `TempStore` auf `pa.float64()` bzw. `pa.string()`.
     * **`delete_cells_shift` Overlay-Typprüfung (`csv_engine.py`):** Prüfe in `delete_cells_shift` alle Werte in `col_edits.values()` (ohne `[:1024]`-Abschnitt), damit Text-Edits jenseits des 1.024. Overlay-Eintrags keinen `ValueError` beim Schreiben des `int64`/`float64`-Sidecars werfen.
     * **Ausschluss gelöschter physischer Zeilen bei Trefferzählung (`operations.py`, `mojibake.py`, `dates.py`):** Maskiere in `replace_all_op`, `repair_column_mojibake_op`, `apply_date_conversion_op` und `collect_non_ascii_sample_from_snapshot` gegen aktive `base_row_ids`, sodass Treffer in bereits gelöschten Zeilen weder gezählt noch als leere Undo-Schritte angelegt werden.
     * **Ref-Pinning für nebenläufige Hintergrund-Reader (`csv_engine.py`):** Schütze Snapshots, auf denen nicht-modale Worker (`compute_selection_stats`, `find_next`, `distinct_column_sample`, `export_csv`) außerhalb von `self._lock` lesen, über ein aktives Snapshot-Pin-Set in `_collect_referenced_paths()`, damit `_gc_temp_store()` deren `.arrow`-Dateien niemals während eines laufenden Lesevorgangs schließt oder löscht.

  4. **Formel-Engine, `FormulaCompiler`, Stale-Formulas & `apply_expression_column` (`formulas.py`, `csv_engine.py`):**
     * **`FormulaCompiler` Parität zu `evaluate_calc_formula` (`formulas.py`):** Nutze in `_num_expr` deutsche Komma-Dezimal-Erkennung (analog `_numeric_expr`) sowie `.fill_null(0.0)` für leere Zellen in arithmetischen Operationen (`+`, `-`, `*`, `/`, `**`). Konvertiere in `preprocess_calc_formula` deutsche Dezimalkommas (`1,19` -> `1.19`) außerhalb von Funktionsklammern auch dann, wenn kein `;` in der Formel vorkommt (`=A1*1,19`).
     * **Relative Bereichsreferenzen (`A1:B1`) beim Auto-Fill (`formulas.py`):** Übergebe in `_repl_range` die `$`-Absolutheitsflags für Start-/Endzeile und Start-/Endspalte an `__RANGE__` und wende `row_shift` (und `col_shift`) in `evaluate_calc_formula` auf relative Bereichsgrenzen an.
     * **`apply_expression_column_op` auf gefilterten/sortierten Sichten & eingefügten Zeilen (`formulas.py`):** Korrigiere den nicht-vektorisierten Calc-Fallback so, dass für jede Zeile über die korrekte Zuordnung `visual_row <-> physical_row_id` gerechnet wird (statt `physical_row_id` als `visual_row` zu übergeben), und berechne auch manuell eingefügte Zeilen (`pid >= INSERTED_ROW_BIT`) im `EditOverlay` für alle Modi (`polars`, `calc`, `python`) unter Beachtung von `only_visible`.
     * **Bereinigung veralteter Formeln & Formel-Support in `fill_selection` (`csv_engine.py`):** Entferne überschriebene `(col_id, pid)`-Einträge zuverlässig aus `self._formulas` bei `fill_selection` (inkl. `Delete`/`Backspace`), `paste_tsv_block`, `delete_cells_shift`, nicht-formelbasiertem `auto_fill` sowie allen spaltenweiten Transformationen (`replace_all`, `transform_text`, `apply_expression_column`, `apply_mojibake_repair`, `convert_date_format`, `convert_column_type`). Werte in `fill_selection` Ausdrücke beginnend mit `=` analog zu `auto_fill` / `set_cells` als echte Calc-Formeln aus.

  5. **Importer-Parität, Rezept-Recorder, Mojibake, Datum & Tabellen-UI (`importer.py`, `recipe.py`, `mojibake.py`, `mojibake_repair.py`, `dates.py`, `autofilter.py`, `table_view.py`):**
     * **Gang-1 vs. Gang-2 Parität (`importer.py`):** Nutze Gang 1 nur bei `cfg.line_terminator == "auto"`, damit explizit gewähltes `\r\n` oder `\n` eingebettete fremde Zeilenumbrüche exakt wie Gang 2 erhält; lese die rohen Header-Namen bei `has_header=True` direkt über `csv.reader` aus der ersten Kopfzeile statt aus `pl_schema`, damit leere und doppelte Spaltenköpfe identisch zu Gang 2 (`Spalte_k` bzw. Originalname statt `_duplicated_0`) benannt werden.
     * **Vollständige Rezept-Aufzeichnung (`csv_engine.py`, `recipe.py`):** Zeichne `insert_column` und `convert_column_type` (sowie reproduzierbares `auto_fill`) als `RecipeStep`s auf und unterstütze sie in `RecipeRunner._apply_step` sowie `format_recipe_as_prompt`.
     * **Mojibake-Fixes (`mojibake.py`, `mojibake_repair.py`):** Gib in `repair_value` bei `only_suspicious=False` und `passes > 1` nach erfolgreichem erstem Durchgang `best` statt des unreparierten Ausgangswerts zurück, falls ein weiterer Durchgang `UnicodeError` wirft. Werte in `MojibakeRepairDialog` `initial_col_idx` beim Öffnen über ein Spalten-Kontextmenü aus (nur diese Spalte vorauswählen bzw. fokussieren) und gib in `selected_col_ids()` niemals den Sentinel `"__all__"` zurück (Button *Reparieren* deaktivieren, wenn keine Spalte angehakt ist).
     * **Datums-Kleinigkeiten (`dates.py`):** Entferne bzw. verarbeite numerische ISO-8601-Zeitzonen-Offsets (`+01:00`, `-05:00`, `+0200`) in `_clean_date_string_expr` und instanziiere `ColumnRef.dtype = pl.String()` konsistent als Instanz.
     * **`AutoFilterDialog` (`autofilter.py`):** Verhindere bei `has_more=True` (> 1.000 eindeutige Werte), dass das Abwählen einzelner Werte über ein verkürztes `in_set` alle nicht geladenen Werte `> 1.000` verschluckt (nutze eine Ausschluss-Bedingung für abgewählte Einträge, solange keine Teilmenge explizit gefiltert wurde); validiere unvollständige `between`-Eingaben statt den Filter stillschweigend zu löschen.
     * **`SpreadsheetTableView` (`table_view.py`):** Speichere ausgeblendete Spalten über stabile `col_id`s (`set[str]`) statt über Positionsindizes, damit Einfügen/Löschen/Verschieben/Duplizieren von Spalten die richtige Spalte ausgeblendet lässt; korrigiere `scrollTo()` bei aktiven fixierten Spalten durch Wahl der ersten sichtbaren nicht-fixierten Spalte bzw. direktes vertikales Scrollen, wenn alle sichtbaren Spalten fixiert sind; zeichne und bediene das 6×6-Auto-Fill-Quadrat sowie den Zeilen-Vorschub nach `Enter` auch innerhalb von `_FrozenOverlayTableView`.

* **Akzeptanzkriterien:**
  1. Keine bestehenden öffentlichen Klassen-, Feld- oder Methodensignaturen in `types.py` und `csv_engine.py` werden umbenannt oder gebrochen; `engine/` bleibt komplett Qt-frei, `ui/` komplett `pyarrow`-frei, alle großen Operationen laufen in `65.536`-Zeilen-Batches über `TempStore`.
  2. Beim Import lässt sich pro Spalte `Zahl` (`number` / `integer` / `float`) wählen (auch bei aktivem *„Alles als Text laden“* für die übrigen Spalten); in der geöffneten Tabelle lässt sich jede Spalte nachträglich mit Undo- und Rezept-Unterstützung zwischen `Text` und `Zahl` (`Ganzzahl` / `Dezimalzahl`, inkl. Komma-Dezimalzahlen) umstellen.
  3. Als `Zahl` typisierte Spalten sortieren numerisch korrekt (`-5`, `2`, `10`, `100.5`), auch nach nachträglichen Zell-Edits; als `Text` belassene/umgestellte Spalten sortieren alphabetisch.
  4. Abgebrochene Importe überschreiben niemals fremde Dateien bei `Strg+S` und verlieren kein bestehendes Lockfile; Export auf fremd-gesperrte Dateien warnt zuverlässig.
  5. Alle im Audit dokumentierten Fehler sind durch gezielte Regressionstests (`tests/test_numerals_and_audit_fixes.py`) abgedeckt; die gesamte Test-Suite (`pytest`) sowie `ruff check` laufen grün, und das `< 750 MB` RSS-Limit im `"eco"`-Profil bleibt gewahrt.

#### Copy-Paste-Prompt für Phase 17 (Bugfixes and Numerals)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 17: „Bugfixes and Numerals“) sowie `src/csv_editor/engine/types.py` und `src/csv_editor/engine/csv_engine.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um! Halte `src/csv_editor/engine/` komplett frei von `PySide6`, `src/csv_editor/ui/` komplett frei von `pyarrow`, und nutze für alle Datenströme konsequent `65.536`-Zeilen-Batches über `TempStore` (kein `pa.OSFile` außerhalb von `temp_store.py`).

Aufgabe – Implementiere Phase 17 („Bugfixes and Numerals“):

1. Numerals (Spaltentypen beim Import & nachträglich + numerisches Sortieren):
   - Erweitere `ImportColumnType` in `types.py` abwärtskompatibel um `"number"`, `"integer"`, `"float"` und ergänze `ColumnTargetType`, `DecimalSeparatorMode` sowie `ColumnTypeConversionConfig`.
   - Unterstütze die neuen Zahlentypen in `sniffer.py`, `importer.py` (Gang 1 & Gang 2, inkl. Punkt- und deutschen Komma-Dezimalzahlen wie `12,50` / `1.234,56`; explizite Einträge in `cfg.column_types` haben Vorrang vor `cfg.all_as_text`!) und `import_wizard.py`.
   - Implementiere `preview_column_type_conversion` und `convert_column_type` in `CsvEngine` (streamt 65k-Batches über `TempStore` nach `pl.String()`, `pl.Float64()` oder `pl.Int64()`, inkl. O(1)-Undo und `RecipeStep` `"convert_column_type"` + `RecipeRunner`-Support) sowie einen kompakten Dialog / Kontextmenü-Eintrag „Spaltentyp ändern (Text / Zahl)…“ in der UI.
   - Stelle sicher, dass `Int64`/`Float64`-Spalten in `operations.py` auch nach Zell-Edits im `EditOverlay` numerisch sortieren (während `Text`-Spalten alphabetisch sortieren) und `Int64` bei `equals`/`not_equals` ohne `Float64`-Präzisionsverlust verglichen wird.

2. Datei-, Speicher- & Lockfile-Fixes (`main_window.py`):
   - Aktualisiere `_current_file`, `_doc_open_mode`, `_file_fingerprint` und `_active_export_template` in `load_csv_config` erst nach erfolgreichem Import (`_on_loaded`); stelle bei Abbruch im Wizard oder ProgressDialog das Lockfile der zuvor geöffneten Datei wieder her.
   - Prüfe vor `export_csv_config` aktive Fremd-Locks auf der Zieldatei und schütze `dropEvent` (`Recipe.load`) mit `try/except`.

3. Engine-, Formel- & UI-Audit-Bugfixes:
   - `operations.py`: Prüfe in `delete_filtered_rows_op` auf `if not snapshot.active_filters:`; maskiere gelöschte Zeilen (`base_row_ids`) bei der Trefferzählung in `replace_all_op`, `mojibake.py` und `dates.py`.
   - `formulas.py` & `csv_engine.py`: Ersetze den fehlerhaften `except`-Block bei Batch-Typkonflikten durch echtes Sidecar-Schema-Widening über `TempStore`; unterstütze in `FormulaCompiler` deutsche Komma-Dezimalzahlen, leere Zellen (`0.0`) und `=A1*1,19` ohne Semikolon; wende `row_shift` auf relative Bereichsreferenzen (`A1:B1`) an; korrigiere `apply_expression_column_op` für gefilterte/sortierte Sichten und eingefügte Zeilen; bereinige veraltete Einträge in `self._formulas` bei allen Überschreib-/Lösch-Operationen und werte `=...`-Formeln in `fill_selection` aus; entferne den `[:1024]`-Slice in `delete_cells_shift`; pinne aktive Snapshots während nebenläufiger Lese-Operationen gegen `_gc_temp_store()`.
   - `importer.py`, `recipe.py`, `mojibake.py`, `dates.py` & UI: Erzwinge Gang 2 bei `line_terminator != "auto"` und übernimm rohe Header ohne `_duplicated_0` in Gang 1; zeichne `insert_column` im Rezept auf; fixe `repair_value` (`passes > 1, only_suspicious=False`) und `MojibakeRepairDialog` (`initial_col_idx`, kein `"__all__"`-Fallback); unterstütze ISO-Zeitzonen-Offsets in `dates.py` und `pl.String()`-Instanzen; schütze `AutoFilterDialog` bei `has_more=True` und `between`; stelle in `SpreadsheetTableView` `_hidden_columns` auf `col_id` um und repariere `scrollTo()` sowie das Auto-Fill-Handle auf fixierten Spalten.

4. Schreibe umfassende Tests in `tests/test_numerals_and_audit_fixes.py` für den Spaltentyp-Wechsel (Import + nachträglich + Sortierung + Undo + Rezept) sowie für alle behobenen Audit-Bugs. Führe `pytest` und `ruff check` aus, bis alles grün ist.
```

---

### Phase 18 (UX-Upgrade, ~3–4 h): LibreOffice-ähnliche Spalten-Dropdowns im Import-Assistenten & Kopplung an „Alles als Text laden“

* **Motivation & Ausgangslage:**
  * Aktuell besitzt der `ImportWizardDialog` (`src/csv_editor/ui/dialogs/import_wizard.py`) nur eine einzelne globale `QComboBox` (*„Spaltentyp (Spalte A): …“*) oberhalb der Vorschautabelle. Um mehreren Spalten beim Import Typen zuzuweisen, muss der Nutzer jede Spalte einzeln anklicken und im oberen Dropdown umstellen.
  * Zudem sind die globale Checkbox *„Alles als Text laden (erhält führende Nullen)“* (`all_as_text_check`) und die einzelnen Spaltentypen visuell und logisch entkoppelt: Aktiviert man *„Alles als Text laden“*, zeigen die Spaltenköpfe nicht explizit `Text` an, und stellt der Nutzer eine einzelne Spalte auf `Datum` oder `Standard` um, bleibt das Häkchen bei *„Alles als Text laden“* irreführenderweise aktiv.

* **Lösungsdesign & Teilpakete:**
  1. **Spalten-Dropdown direkt über jeder Vorschau-Spalte (`src/csv_editor/ui/dialogs/import_wizard.py`):**
     * Entferne den umständlichen Einzel-Auswahl-Workflow („erst Spalte anklicken, dann oben ein einziges Dropdown umstellen“) zugunsten einer direkten **Pro-Spalte-Typauswahl über jeder Spalte** (wie in LibreOffice Calc, nur noch direkter bedienbar): Über jeder Spalte der 100-Zeilen-Vorschautabelle sitzt ein eigenes `QComboBox`-Dropdown mit allen `IMPORT_COLUMN_TYPE_OPTIONS` (`Text`, `Standard`, `Zahl (Auto)`, `Ganzzahl (Int64)`, `Dezimalzahl (Float64)`, `Datum (TMJ)`, `Datum (MTJ / US)`, `Datum (JMT)`).
     * Technische Umsetzung sauber und performant (kein `ResizeToContents` über große Datenmengen; Vorschau bleibt auf 100 Zeilen begrenzt): z. B. eine dedizierte, fixierte Typ-Zeile direkt oberhalb der Datenzeilen (oder synchronisierte Dropdown-Kopfzeile mit `setCellWidget` in einer fixierten Kopf-/Typzeile bzw. gekoppeltem Header-Container), die beim horizontalen Scrollen und Spaltenbreiten-Ändern exakt mit den Datenspalten ausgerichtet bleibt.
     * Jedes Spalten-Dropdown zeigt jederzeit den tatsächlich effektiven Typ der jeweiligen Spalte an.
  2. **Konsistente Kopplung mit der Checkbox *„Alles als Text laden“* (`all_as_text_check`):**
     * **Solange *„Alles als Text laden“* aktiv ist:** Jedes Spalten-Dropdown zeigt `Text` (`"text"`) an, und alle Spalten werden als `pl.String` importiert.
     * **Nutzer setzt das Häkchen *„Alles als Text laden“*:** Alle Spalten-Dropdowns springen sofort auf `Text` (vorherige Einzel-Overrides werden auf Text vereinheitlicht) und die Vorschau aktualisiert sich entsprechend.
     * **Nutzer stellt eine beliebige Spalte im Spalten-Dropdown um** (z. B. von `Text` auf `Datum (TMJ)`, `Standard`, `Zahl`, `Ganzzahl` oder `Dezimalzahl`), während *„Alles als Text laden“* aktiv ist:
       * Das Häkchen bei *„Alles als Text laden“* verschwindet automatisch (`all_as_text=False`), **ohne** die anderen Spalten unbeabsichtigt zurückzusetzen.
       * Alle *übrigen* Spalten behalten dabei ihren bisherigen sichtbaren Zustand (`Text` -> explizit `"text"` in `column_types`), während die geänderte Spalte den neu gewählten Typ erhält (z. B. `"date_dmy"`, `"auto"`, `"number"`). Damit stimmt das Import-Ergebnis exakt 1:1 mit allen sichtbaren Spalten-Dropdowns überein.
     * **Nutzer entfernt das Häkchen *„Alles als Text laden“* manuell:** Alle Spalten, die bislang pauschal auf `Text` standen, wechseln auf `Standard` (`"auto"`), sodass für alle Spalten wieder die automatische Typisierung greift (oder der Nutzer einzelne Spalten gezielt anpassen kann).
     * **Rückkopplung (alle Spalten manuell auf `Text`):** Stellt der Nutzer manuell auch die letzte Nicht-Text-Spalte auf `Text`, sodass sämtliche Spalten auf `Text` stehen, wird *„Alles als Text laden“* wieder synchron angehakt (Signal-rekursionsfrei über `_updating_controls`).
  3. **Schnittstellen- & Engine-Kompatibilität (`types.py`, `importer.py`, `sniffer.py`):**
     * Keine Änderungen an bestehenden öffentlichen Signaturen in `types.py` oder `csv_engine.py`.
     * `ImportWizardDialog.get_config()` und `ImportWizardDialog.set_column_type(col_idx, col_type)` bleiben abwärtskompatibel erhalten (inkl. automatischer Synchronisation des jeweiligen Spalten-Dropdowns und der `all_as_text`-Checkbox).
     * Prüfe in `importer.py` (Gang 1 & Gang 2), dass eine Mischung aus `all_as_text=False`, expliziten `"text"`-Spalten und einzelnen `"auto"`- / `"date_*"`- / `"number"`-Spalten identisch und verlustfrei importiert wird (insbesondere Erhalt führender Nullen in `"text"`-Spalten).

* **Akzeptanzkriterien:**
  1. Über jeder Spalte in der Import-Vorschau befindet sich ein eigenes Typ-Dropdown, das sich direkt ohne vorherige Spaltenselektion bedienen lässt und beim horizontalen Scrollen exakt ausgerichtet bleibt.
  2. Ist *„Alles als Text laden“* aktiv, zeigen alle Spalten-Dropdowns `Text` an und `get_config().all_as_text` ist `True`.
  3. Stellt der Nutzer bei aktiver Checkbox eine einzelne Spalte auf `Datum`, `Standard` oder `Zahl` um, wird *„Alles als Text laden“* automatisch deaktiviert (`False`), die geänderte Spalte erhält den gewählten Typ, und alle anderen Spalten bleiben weiterhin als `Text` markiert und importiert.
  4. Aktiviert der Nutzer *„Alles als Text laden“* erneut, werden alle Spalten-Dropdowns wieder auf `Text` gesetzt.
  5. UI- und Engine-Tests (u. a. in `tests/test_import_wizard_column_dropdowns.py` bzw. bestehenden Import-Wizard-Tests) sowie `pytest` und `ruff check` laufen vollständig grün; `ui/` bleibt `pyarrow`-frei, `engine/` bleibt `PySide6`-frei.

#### Copy-Paste-Prompt für Phase 18 (LibreOffice-ähnliche Spalten-Dropdowns im Import-Assistenten)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 18) sowie `src/csv_editor/ui/dialogs/import_wizard.py`, `src/csv_editor/engine/types.py`, `src/csv_editor/engine/sniffer.py` und `src/csv_editor/engine/importer.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um! Halte `src/csv_editor/engine/` komplett frei von `PySide6` und `src/csv_editor/ui/` komplett frei von `pyarrow`.

Aufgabe – Implementiere Phase 18 (LibreOffice-ähnliche Spalten-Dropdowns im Import-Assistenten):

1. Pro-Spalte-Dropdowns in `ImportWizardDialog` (`src/csv_editor/ui/dialogs/import_wizard.py`):
   - Ersetze die bisherige einzelne Spaltentyp-ComboBox durch je ein eigenes Typ-Dropdown direkt über jeder Spalte der Import-Vorschau (alle `IMPORT_COLUMN_TYPE_OPTIONS`), sauber ausgerichtet beim Scrollen und bei wechselnder Spaltenanzahl (z. B. nach Änderung des Trennzeichens).
   - Halte `set_column_type(col_idx, col_type)` und `get_config()` vollständig abwärtskompatibel.

2. Bidirektionale Synchronisation mit `all_as_text_check` („Alles als Text laden“):
   - Solange `all_as_text_check` aktiv ist, stehen alle Spalten-Dropdowns auf `Text`.
   - Aktiviert der Nutzer `all_as_text_check`, werden alle Spalten-Dropdowns auf `Text` gesetzt.
   - Ändert der Nutzer ein einzelnes Spalten-Dropdown von `Text` auf `Standard`, `Datum (...)` oder einen Zahlentyp, wird `all_as_text_check` automatisch deaktiviert; die übrigen Spalten bleiben explizit auf `Text` (`column_types[i] = "text"`), während die geänderte Spalte den neu gewählten Typ bekommt.
   - Deaktiviert der Nutzer `all_as_text_check` manuell, wechseln pauschal als Text markierte Spalten auf `Standard` (`"auto"`).
   - Stellen alle Spalten-Dropdowns wieder `Text` dar, synchronisiere `all_as_text_check` rekursionsfrei zurück auf angehakt.

3. Verifiziere die Import-Semantik in `importer.py` (Gang 1 & Gang 2) für gemischte `column_types` bei `all_as_text=False` (führende Nullen in `"text"`-Spalten bleiben strikt erhalten).

4. Schreibe `pytest-qt`-Tests für alle Interaktionen (Dropdown pro Spalte, Checkbox an/aus, Einzelspalte auf Datum/Standard umstellen -> Checkbox geht aus & andere Spalten bleiben Text, Import-End-to-End) und führe `pytest` sowie `ruff check` aus, bis alles grün ist.
```

---

### Phase 19 (UX-Upgrade, ~4–5 h): Calc-ähnlicher freier Arbeitsbereich (10 Phantomspalten rechts & 10 Phantomzeilen unten mit Lazy-Materialisierung)

* **Motivation & Ausgangslage:**
  * Aktuell endet das Grid in `VirtualCsvTableModel` / `SpreadsheetTableView` hart an der letzten Spalte und letzten Zeile der CSV. Möchte der Nutzer rechts neben einer Tabelle schnell eine Hilfsspalte/Formel eintippen oder unten eine neue Zeile anfügen, muss er bisher zuerst explizit *„Spalte einfügen“* bzw. *„Zeile einfügen“* auslösen.
  * In LibreOffice Calc stehen rechts und unten stets leere Zellen bereit, die man direkt anklicken, per Tab/Pfeiltasten erreichen und sofort beschreiben kann — ohne dass leere, unbenutzte Spalten oder Zeilen den Speicher belasten oder beim CSV-Export landen.

* **Lösungsdesign & Teilpakete:**
  1. **Virtuelle Phantom-Spalten & -Zeilen im `VirtualCsvTableModel` (`src/csv_editor/ui/table_model.py`):**
     * Ergänze Konstanten `PHANTOM_EXTRA_COLS = 10` und `PHANTOM_EXTRA_ROWS = 10` (im Read-Only-Modus / ohne geladenen Snapshot = `0`).
     * Führe explizite Properties & Hilfsmethoden ein: `data_row_count`, `data_col_count`, `is_phantom_row(row)`, `is_phantom_col(col)` und `is_phantom_cell(row, col)`.
     * `rowCount()` liefert `data_row_count + phantom_rows`, `columnCount()` liefert `data_col_count + phantom_cols` (sobald ein Dokument im beschreibbaren Modus geöffnet ist).
     * **0 Bytes RAM & `< 1 µs` Fast-Path:** `data()` gibt für jede Phantom-Zelle sofort `""` zurück (ohne `PageCache`-Zugriff und ohne Hintergrund-Fetch).
     * **Visuelle Abgrenzung im Header:** `headerData()` zeigt für Phantom-Spalten den reinen Excel-Spaltenbuchstaben (`D`, `E`, …, `M`) und für Phantom-Zeilen die Zeilennummer in dezent abgesetzter Farbe (`ForegroundRole`, z. B. gedämpftes Grau), sodass das Ende der echten CSV-Daten auf den ersten Blick erkennbar ist.
  2. **Atomare Lazy-Materialisierung in der Engine (`src/csv_editor/engine/csv_engine.py`):**
     * Ergänze eine neue Methode (ohne bestehende Signaturen zu ändern!), z. B. `materialize_and_set_cells(edits, target_min_rows=None, target_min_cols=None, ...)` (oder intern atomares Erweitern in `set_cells` / `paste_tsv_block` bei expliziter Freigabe), die **in einem einzigen Undo-Schritt (`TableSnapshot`)**:
       * Fehlende Spalten bis einschließlich der beschriebenen Phantomspalte (inkl. eventueller übersprungener Zwischenspalten, z. B. Tippen in `F` bei Daten bis `C` -> legt `D`, `E`, `F` an) in **O(1)** als leere logische `ColumnRef(ipc_path=None, dtype=pl.String())` mit Standardnamen (`Spalte_N`) anlegt — 0 zusätzliche Daten-Batches im RAM, selbst bei 10M Zeilen `< 1 ms`.
       * Fehlende Zeilen bis einschließlich der beschriebenen Phantomzeile (inkl. übersprungener Zwischenzeilen) als synthetische Zeilen (`INSERTED_ROW_BIT`) anhängt.
       * Den oder die eingetippten Werte bzw. Calc-Formeln (`=...`) direkt ins `EditOverlay` schreibt und entsprechende `RecipeStep`s aufzeichnet.
     * **Kein versehentliches Erzeugen:** Wird eine Phantom-Zelle nur angeklickt, mit `Esc` verlassen oder leer (`""` / `None`) bestätigt, wird **nichts** materialisiert.
     * Sobald eine Phantom-Spalte/-Zeile materialisiert wurde, rücken rechts bzw. unten automatisch wieder `10` neue leere Phantom-Spalten/-Zeilen nach.
     * **Performance-Schutz bei 10M Zeilen (untere Phantomzeile):** Stelle sicher, dass das Anhängen einer Zeile bei sehr großen Tabellen (z. B. `> 500_000` Zeilen) das UI nicht blockiert (z. B. per `QThreadPool`-Worker oder O(1)-Append-Handling).
  3. **Saubere Abgrenzung in View, Shortcuts & Menüs (`src/csv_editor/ui/table_view.py`, `src/csv_editor/ui/main_window.py`):**
     * Prüfe alle Stellen, die bisher `model.rowCount()` / `model.columnCount()` nutzen, und stelle gezielt auf `data_row_count` / `data_col_count` um, wo echte Daten gemeint sind:
       * `Ctrl+A` (markiert echte Tabelle), `Ctrl+End` (springt ans Ende der echten Daten), Statusleiste & Auswahlstatistik, Frozen-Columns-Grenze, Spalten-Verstecken.
       * Kontextmenüs auf Phantom-Spaltenköpfen und Phantom-Zeilenköpfen deaktivieren unpassende Aktionen (AutoFilter, Sortieren, Spaltentyp ändern, Duplikate, Spalte löschen/umbenennen) bzw. zeigen keine Fehler.
     * **Einfügen (`Ctrl+V`) & Auto-Fill über den Rand hinaus:** Fügt der Nutzer einen TSV-Block ab einer Phantom-Zelle oder über die rechte/untere Datenkante hinaus ein, materialisiert die Engine genau die benötigten Spalten/Zeilen in einem Undo-Schritt.
     * **Export-Garantie:** `export_snapshot_to_csv` exportiert weiterhin ausschließlich `snapshot.columns` und `snapshot.total_rows` — unbenutzte Phantom-Spalten/-Zeilen landen niemals in der CSV-Datei.

* **Akzeptanzkriterien:**
  1. Rechts von jeder geöffneten (beschreibbaren) Tabelle werden `10` leere Phantomspalten und unten `10` leere Phantomzeilen angezeigt — ohne messbaren RAM- oder Performance-Overhead (`< 1 µs` in `data()`, 0 extra IPC-Writes).
  2. Anklicken, Durchtabben oder Abbrechen (`Esc`) bzw. leeres Bestätigen in Phantom-Zellen verändert weder `TableSnapshot` noch Undo-Stack noch Export.
  3. Tippen eines Werts oder einer Formel (`=A1+B1`) in eine Phantomspalte (auch unter Überspringen leerer Zwischenspalten) legt die Spalte(n) in O(1) an, schreibt den Wert, lässt sich mit einem einzigen `Ctrl+Z` vollständig rückgängig machen und schiebt rechts wieder 10 neue Phantomspalten nach.
  4. Tippen in eine Phantomzeile unten (oder in die Ecke unten rechts) materialisiert Zeilen (und ggf. Spalten) + Wert in einem Undo-Schritt; im Read-Only-Modus werden keine Phantom-Bereiche zur Bearbeitung angeboten.
  5. `Ctrl+A`, `Ctrl+End`, Statusleiste, AutoFilter/Sortierung und CSV-Export arbeiten unverändert exakt auf den echten Daten; alle neuen und bestehenden `pytest`-Tests sowie `ruff check` laufen grün (`engine/` Qt-frei, `ui/` `pyarrow`-frei).

#### Copy-Paste-Prompt für Phase 19 (10 Phantomspalten rechts & 10 Phantomzeilen unten)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 19) sowie `src/csv_editor/ui/table_model.py`, `src/csv_editor/ui/table_view.py`, `src/csv_editor/ui/main_window.py` und `src/csv_editor/engine/csv_engine.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um! Halte `src/csv_editor/engine/` komplett frei von `PySide6`, `src/csv_editor/ui/` komplett frei von `pyarrow`, und achte auf `< 1 µs` Cache-Hit-Zeit in `VirtualCsvTableModel.data()`.

Aufgabe – Implementiere Phase 19 (10 Phantomspalten rechts & 10 Phantomzeilen unten mit Lazy-Materialisierung):

1. `VirtualCsvTableModel` (`src/csv_editor/ui/table_model.py`):
   - Füge `PHANTOM_EXTRA_COLS = 10` und `PHANTOM_EXTRA_ROWS = 10` hinzu (deaktivierbar bzw. `0` im Read-Only-Modus oder ohne geladenes Dokument).
   - Biete `data_row_count`, `data_col_count`, `is_phantom_row(r)`, `is_phantom_col(c)` und `is_phantom_cell(r, c)`.
   - Liefere für Phantom-Zellen in `data()` direkt `""` ohne Cache-/Worker-Aufruf; stelle Phantom-Header (reine Spaltenbuchstaben / Zeilennummern) in `headerData()` visuell dezent abgesetzt dar.
   - Materialisiere in `setData()` nur bei nicht-leerer Eingabe in einer Phantom-Zelle atomar die fehlenden Spalten/Zeilen + Wert (leere Eingaben erzeugen nichts).

2. Atomare Materialisierung in `CsvEngine` (`src/csv_editor/engine/csv_engine.py`):
   - Ergänze eine atomare Methode (z. B. `materialize_and_set_cells`), die benötigte Zwischenspalten (`ColumnRef(ipc_path=None, dtype=pl.String())` in O(1), Namen `Spalte_N`), benötigte Zeilen (`INSERTED_ROW_BIT`) und die Zellwerte/Formeln in EINEM einzigen Undo-Snapshot speichert.
   - Unterstütze auch `paste_tsv_block` über die rechte/untere Kante bzw. beginnend in Phantom-Zellen sauber in einem Undo-Schritt.

3. `SpreadsheetTableView` & `MainWindow` (`table_view.py`, `main_window.py`):
   - Stelle alle Daten-bezogenen Stellen (`Ctrl+A`, `Ctrl+End`, Statusleiste, Spalten-/Zeilen-Kontextmenüs, Frozen-Columns, Export) sauber auf `data_row_count` / `data_col_count` bzw. Phantom-Guards um, während Navigation (Pfeiltasten, Tab, Enter), Tippen und Paste in Phantom-Zellen nahtlos funktionieren.
   - Deaktiviere Phantom-Bereiche automatisch im Read-Only-Modus (`_doc_open_mode == "read_only"`).

4. Schreibe umfassende Tests (Engine + `pytest-qt` für 10 Phantomspalten/-zeilen, Lücken-Materialisierung, 1-Schritt-Undo, Esc/Leer-No-Op, Ctrl+A/Ctrl+End, Export ohne Phantom-Daten, Read-Only) und führe `pytest` sowie `ruff check` aus, bis alles grün ist.
```

---

### Phase 20 (UX-Polishing & Bugfix, ~3–4 h): Globale Zahlenformat-Ansicht, Calc-Zellausrichtung (Text links / Zahlen & Datum rechts) & DateFormatDialog-Scrollbar-Fix

* **Motivation & Ausgangslage:**
  1. **Globale Zahlenformat-Darstellung unter *Ansicht*:** Aktuell werden numerische Spalten (`Int64` / `Float64`) im Grid stets mit Python-`str()` (also mit Dezimalpunkt ohne Tausendertrennzeichen, z. B. `1234.5`) angezeigt. Im deutschsprachigen und internationalen Umfeld soll der Nutzer global umschalten können, wie Zahlen im Grid dargestellt werden — ohne die darunterliegenden Rohdaten zu verfälschen.
  2. **LibreOffice-Calc-Ausrichtung zur sofortigen Typ-Erkennung:** Bisher sind alle Zellen unabhängig vom Datentyp gleich ausgerichtet. In LibreOffice Calc sind **Texte immer linksbündig** und **Zahlen (`Int64`, `Float64`) sowie Daten (`Date`) immer rechtsbündig** — so erkennt der Nutzer auf einen Blick, ob eine Spalte/Zelle tatsächlich als Zahl/Datum oder als Text vorliegt.
  3. **Bug in der Scrollleiste im Datumsformat-Dialog (`DateFormatDialog`):** In der Preset-Liste (`preset_list`) von `src/csv_editor/ui/dialogs/date_format_dialog.py` verhält sich die vertikale Scrollleiste unter Windows/PySide6 fehlerhaft (am oberen Rand springt sie nach ganz unten und umgekehrt).

* **Lösungsdesign & Teilpakete:**
  1. **Globale Einstellung *Ansicht → Zahlenformat* (`src/csv_editor/ui/main_window.py`, `src/csv_editor/ui/table_model.py`, `src/csv_editor/engine/types.py`):**
     * Definiere `NumberDisplayFormat = Literal["international", "german", "dot_only", "comma_only"]` mit den 4 Optionen im neuen Untermenü **Ansicht → Zahlenformat** (exklusive `QActionGroup`, persistent gespeichert via `QSettings("CsvEditor", "CsvEditor")` unter `"number_display_format"`):
       * **International (`1,234.56`)** — Komma als Tausender-, Punkt als Dezimaltrennzeichen (`"international"`)
       * **Deutsch (`1.234,56`)** — Punkt als Tausender-, Komma als Dezimaltrennzeichen (`"german"`)
       * **Nur Dezimalpunkt (`1234.56`)** — ohne Tausendertrennzeichen, Punkt als Dezimaltrennzeichen (`"dot_only"`)
       * **Nur Dezimalkomma (`1234,56`)** — ohne Tausendertrennzeichen, Komma als Dezimaltrennzeichen (`"comma_only"`)
     * **Formatierung rein in `VirtualCsvTableModel.data()` (`DisplayRole`) in `< 1 µs`:**
       * Formatiere ausschließlich echte numerische Werte (`int`, `float`, nicht `bool`) gemäß dem aktiven `NumberDisplayFormat` (inkl. negativer Zahlen und wissenschaftlicher/Nachkomma-Werte ohne Genauigkeitsverlust).
       * `str`-Werte (z. B. Spalten vom Typ `Text` oder bewusst als Text geladene PLZ/IDs wie `"000123"`) bleiben **vollständig unverändert**.
       * `EditRole` (beim Bearbeiten per `F2` / Doppelklick) liefert einen sauber editierbaren Wert ohne störende Tausendertrennzeichen (und passt bei `"german"` / `"comma_only"` auf Wunsch das Dezimalkomma an — `coerce_value_for_column_dtype` parst beide Schreibweisen verlustfrei zurück).
       * Beim Umschalten im Menü *Ansicht → Zahlenformat* aktualisiert `VirtualCsvTableModel` den sichtbaren Viewport sofort via `dataChanged` ohne Cache-Invalidierung oder Engine-Neuberechnung.
  2. **Typ-abhängige Zellausrichtung wie in LibreOffice Calc (`table_model.py`, `types.py`, `importer.py`, `dates.py`, `numbers.py`):**
     * Ergänze in `ColumnRef` (`types.py`) abwärtskompatibel das optionale Default-Feld `is_date: bool = False` (bestehende Konstruktoren bleiben 100 % kompatibel).
     * Setze `is_date=True` bei:
       * Import mit explizitem Datums-Spaltentyp (`date_dmy`, `date_mdy`, `date_ymd`) in `importer.py` (Gang 1 & Gang 2),
       * Nachträglicher Datumsumwandlung in `apply_date_conversion_op` (`dates.py`).
     * Setze `is_date=False`, wenn eine Spalte per `convert_column_type` explizit auf `Text` oder `Zahl` umgestellt wird (`numbers.py`).
     * Implementiere `Qt.ItemDataRole.TextAlignmentRole` in `VirtualCsvTableModel.data()` (O(1), `< 1 µs` ohne Disk-I/O):
       * **`int` / `float` (nicht `bool`):** `Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter`.
       * **Datumsspalten (`col.is_date == True`, für nicht-leere erkannte Datumswerte):** `Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter`.
       * **Als `Text` formatierte Werte (`str` in Textspalten bzw. nicht-numerischer Freitext im `EditOverlay`):** `Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter`.
     * Prüfe zusätzlich, dass das Frozen-Columns-Overlay (`_FrozenOverlayTableView`) die Ausrichtung automatisch über dasselbe `VirtualCsvTableModel` übernimmt.
  3. **Bugfix Scrollleiste im `DateFormatDialog` (`src/csv_editor/ui/dialogs/date_format_dialog.py`):**
     * Analysiere und behebe das Sprungverhalten der Scrollleiste in `DateFormatDialog` (am oberen Anschlag Sprung nach ganz unten und umgekehrt unter Windows / PySide6):
       * Stelle `self.preset_list` (`QListWidget`) und `self.preview_table` (`QTableWidget`) auf `QAbstractItemView.ScrollMode.ScrollPerPixel` um, aktiviere `setUniformItemSizes(True)` und setze sinnvolle Scroll-Schrittweiten (`singleStep`), um Windows-11-Style-Slider-Sprünge bei kleinen Item-Bereichen auszuschließen.
       * Stelle sicher, dass `QListWidget` weder per Mausrad noch per Scrollbar-Drag/Klick oder Signal-Rückkopplung am oberen/unteren Ende umbricht oder zurückspringt.
       * Bereinige zugleich den doppelten `_refresh_preview()`-Aufruf in `_on_preset_selected` (Signale beim Synchronisieren von `target_format_edit` sauber über `_syncing_preset` absichern).

* **Akzeptanzkriterien:**
  1. Unter **Ansicht → Zahlenformat** stehen alle 4 Modi (*International*, *Deutsch*, *Nur Dezimalpunkt*, *Nur Dezimalkomma*) als exklusive Auswahl zur Verfügung, werden in `QSettings` gespeichert und aktualisieren alle numerischen Zellen sofort live ohne Datenänderung.
  2. `Text`-Zellen bleiben vom Zahlenformat unberührt und werden immer **linksbündig** angezeigt; `Int64`, `Float64` und als Datum typisierte/konvertierte Spalten werden immer **rechtsbündig** angezeigt (inkl. Frozen Columns).
  3. `VirtualCsvTableModel.data()` bleibt bei Cache-Hit `< 1 µs` ohne Disk-I/O oder Rust-FFI (`ui/` bleibt `pyarrow`-frei, `engine/` bleibt `PySide6`-frei).
  4. Im `DateFormatDialog` lässt sich die Zielformat-Liste (`preset_list`) und Vorschautabelle flüssig bis ganz nach oben und ganz nach unten scrollen, ohne dass die Scrollleiste an den Rändern umspringt.
  5. Alle neuen Tests (Zahlenformatierung inkl. negativer Werte & Textschutz, Ausrichtung für Text/Int/Float/Date, Persistenz, `DateFormatDialog`-Scrollbar-Test) sowie `pytest` und `ruff check` laufen grün.

#### Copy-Paste-Prompt für Phase 20 (Zahlenformat-Ansicht, Calc-Ausrichtung & DateFormatDialog-Scrollbar-Fix)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 20) sowie `src/csv_editor/engine/types.py`, `src/csv_editor/ui/table_model.py`, `src/csv_editor/ui/main_window.py`, `src/csv_editor/ui/dialogs/date_format_dialog.py`, `src/csv_editor/engine/importer.py`, `src/csv_editor/engine/dates.py` und `src/csv_editor/engine/numbers.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um! Halte `src/csv_editor/engine/` komplett frei von `PySide6` und `src/csv_editor/ui/` komplett frei von `pyarrow`.

Aufgabe – Implementiere Phase 20 (Globale Zahlenformat-Ansicht, Calc-Ausrichtung & DateFormatDialog-Scrollbar-Fix):

1. Globales Zahlenformat unter „Ansicht“ (`types.py`, `main_window.py`, `table_model.py`):
   - Füge `NumberDisplayFormat = Literal["international", "german", "dot_only", "comma_only"]` hinzu.
   - Erstelle im Menü `&Ansicht` ein Untermenü „Zahlenformat“ mit exklusiver `QActionGroup` für: International (`1,234.56`), Deutsch (`1.234,56`), Nur Dezimalpunkt (`1234.56`) und Nur Dezimalkomma (`1234,56`), persistent über `QSettings("CsvEditor", "CsvEditor")`.
   - Formatiere in `VirtualCsvTableModel.data()` (`DisplayRole`) echte `int`/`float`-Werte (nicht `bool`, nicht `str`) in `< 1 µs` gemäß dem gewählten Format; aktualisiere den Viewport bei Wechsel sofort per `dataChanged`.

2. LibreOffice-Calc-Ausrichtung (`types.py`, `importer.py`, `dates.py`, `numbers.py`, `table_model.py`):
   - Ergänze `ColumnRef` abwärtskompatibel um `is_date: bool = False` und pflege dieses Flag bei Datums-Import (`date_dmy`/`date_mdy`/`date_ymd`), `apply_date_conversion_op` (`True`) sowie `convert_column_type` (`False`).
   - Implementiere `Qt.ItemDataRole.TextAlignmentRole` in `VirtualCsvTableModel.data()`: Textwerte linksbündig (`AlignLeft | AlignVCenter`), `int`/`float` sowie Datumsspalten (`is_date=True`) rechtsbündig (`AlignRight | AlignVCenter`).

3. Bugfix Scrollleiste in `DateFormatDialog` (`src/csv_editor/ui/dialogs/date_format_dialog.py`):
   - Behebe das fehlerhafte Umspringen der vertikalen Scrollleiste am oberen/unteren Rand (u. a. `ScrollPerPixel`, `setUniformItemSizes(True)`, saubere Scrollbar-Schrittweiten, Prüfung von Wheel-/Drag-/Selection-Verhalten unter Windows/PySide6) und vermeide doppeltes `_refresh_preview()` in `_on_preset_selected`.

4. Schreibe Tests für alle 4 Zahlenformate (inkl. Text-Schutz), die Zellausrichtung (Text vs. Int/Float/Date), `QSettings`-Persistenz sowie den `DateFormatDialog`-Scrollbar-Fix; führe `pytest` und `ruff check` aus, bis alles grün ist.
```

---

### Phase 21 (UI-Polishing, ~1–1,5 h): Kompakte Toolbar mit Filter-Lösch-Buttons („Angezeigte / Versteckte Reihen löschen“) & zweizeiligem Layout ohne Überlauf

* **Motivation & Ausgangslage:**
  * Die beiden schnellen Filter-Massenaktionen *„Gefilterte Zeilen löschen“* (`action_delete_visible_filtered`) und *„Nicht sichtbare Zeilen löschen (nur gefilterte behalten)“* (`action_keep_only_filtered`) existieren bereits voll funktionsfähig in Engine (`CsvEngine.delete_filtered_rows`) und Menü *Daten*, sind aber noch nicht direkt als Buttons in der oberen Werkzeugleiste erreichbar.
  * Gleichzeitig belegen lange Button-Beschriftungen (*„Rückgängig“*, *„Wiederholen“*, *„Speichern unter / Exportieren...“*, *„Berechnete Spalte / Python...“*) viel horizontale Breite, sodass eine einzeilige `QToolBar` auf normalen Bildschirmbreiten Buttons hinter dem `>>`-Überlauf-Pfeil versteckt.

* **Lösungsdesign & Teilpakete (`src/csv_editor/ui/main_window.py`):**
  1. **Zwei neue Filter-Lösch-Buttons in der oberen Werkzeugleiste:**
     * **„Angezeigte Reihen löschen“** (verknüpft mit `delete_filtered_rows_action(keep_instead_of_delete=False)` — löscht alle Zeilen, die unter dem aktuellen Filter bzw. der aktiven Filter-Kombination angezeigt werden).
     * **„Versteckte Reihen löschen“** (verknüpft mit `delete_filtered_rows_action(keep_instead_of_delete=True)` — löscht alle aktuell ausgeblendeten/nicht gefilterten Zeilen und behält nur die angezeigten).
     * **Enable-/Disable-Logik:** Beide Buttons sind **ausgegraut (`setEnabled(False)`)**, solange kein Dokument geladen ist, kein Filter aktiv ist (`not has_filters`) oder das Dokument im Read-Only-Modus geöffnet ist. Sobald mindestens ein Filter aktiv ist (und beschreibbar), werden beide aktiv.
     * Sprechende Tooltips erklären klar die Wirkung (inkl. Hinweis auf O(1)-Undo via `Strg+Z`).
  2. **Kompaktere Beschriftungen & Pfeil-Symbole für mehr Platz:**
     * **„Rückgängig“ & „Wiederholen“:** In der Toolbar als kompakte **Pfeil-Symbole** (z. B. `↩` / `↪` bzw. saubere Vektor-/Theme-Pfeil-Icons) ohne ausgeschriebenen Text, aber mit aussagekräftigem **Tooltip** (`"Rückgängig (Strg+Z)"` / `"Wiederholen (Strg+Y)"`, idealerweise inkl. letzter Schrittbeschreibung). Im Menü *Bearbeiten* bleiben die ausgeschriebenen Namen *„Rückgängig“* / *„Wiederholen“* erhalten.
     * **`action_export`:** Kürzen von *„Speichern unter / Exportieren...“* auf **„Speichern unter“** (Tooltip: `"Speichern unter / Exportieren (Strg+Umschalt+S)"`).
     * **`action_python_calc`:** Kürzen von *„Berechnete Spalte / Python...“* auf **„Berechnete Spalten“** (Tooltip: `"Berechnete Spalten & Python-/Polars-Transformation (Strg+E)"`).
  3. **Zweizeilige, standardmäßig ausgeklappte Toolbar (falls eine Zeile nicht reicht):**
     * Prüfe die Gesamtbreite bei normaler Fenstergröße (z. B. `1280 px`): Passt alles nicht übersichtlich und ohne `>>`-Überlauf in eine Zeile, teile die Werkzeugleiste logisch per `self.addToolBarBreak()` in **zwei fest eingeblendete, standardmäßig vollständig ausgeklappte Zeilen** (z. B. Zeile 1: Datei-Aktionen + Undo/Redo-Pfeile + Sortieren/Filter/Angezeigte & Versteckte Reihen löschen/Suchen; Zeile 2: Daten-/Spalten-Werkzeuge wie Duplikate, Text in Spalten, Berechnete Spalten, Rezept).
     * Beide Leisten sind standardmäßig sichtbar und `setMovable(False)`, sodass kein Button hinter einem Überlauf-Pfeil verschwindet.

* **Akzeptanzkriterien:**
  1. Oben in der Werkzeugleiste befinden sich die Buttons **„Angezeigte Reihen löschen“** und **„Versteckte Reihen löschen“**; beide sind ohne aktiven Filter (und im Read-Only-Modus) ausgegraut und werden bei aktivem Filter (einzelner Filter oder Filter-Serie) sofort aktiv und führen die korrekte Löschung inkl. Undo aus.
  2. **Rückgängig** und **Wiederholen** erscheinen in der Toolbar platzsparend als Pfeil-Symbole mit klaren Tooltips (im Menü *Bearbeiten* weiterhin mit vollem Namen).
  3. Die Beschriftungen lauten **„Speichern unter“** (statt *„Speichern unter / Exportieren...“*) und **„Berechnete Spalten“** (statt *„Berechnete Spalte / Python...“*).
  4. Bei Standard-Fensterbreite sind sämtliche Toolbar-Buttons vollständig sichtbar (kein versteckter `>>`-Überlauf — bei Bedarf zweizeilig per `addToolBarBreak()` und standardmäßig ausgeklappt).
  5. `pytest-qt`-Tests prüfen Vorhandensein, Beschriftung, Tooltips, Enable/Disable-Zustand (ungefiltert vs. gefiltert vs. Read-Only) sowie die Ausführung beider Lösch-Buttons; `pytest` und `ruff check` laufen grün.

#### Copy-Paste-Prompt für Phase 21 (Kompakte Toolbar & Filter-Lösch-Buttons)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 21) sowie `src/csv_editor/ui/main_window.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um! Halte `src/csv_editor/engine/` komplett frei von `PySide6` und `src/csv_editor/ui/` komplett frei von `pyarrow`.

Aufgabe – Implementiere Phase 21 (Kompakte Toolbar & Filter-Lösch-Buttons):

1. Filter-Lösch-Buttons in der Werkzeugleiste (`src/csv_editor/ui/main_window.py`):
   - Füge die Buttons „Angezeigte Reihen löschen“ (`delete_filtered_rows_action(keep_instead_of_delete=False)`) und „Versteckte Reihen löschen“ (`delete_filtered_rows_action(keep_instead_of_delete=True)`) oben in die Toolbar ein.
   - Stelle sicher, dass beide ausgegraut sind, solange kein Filter aktiv ist (oder kein Dokument geladen / Read-Only-Modus aktiv), und bei aktivem Filter (auch kombinierten Filtern) zuverlässig funktionieren.

2. Kompakte Toolbar-Labels & Pfeil-Symbole:
   - Stelle „Rückgängig“ und „Wiederholen“ in der Toolbar als kleine Pfeil-Symbole mit aussagekräftigen Tooltips dar (im Menü *Bearbeiten* bleiben die vollen Texte).
   - Benenne den Toolbar-/Aktions-Text um: „Speichern unter / Exportieren...“ -> „Speichern unter“ und „Berechnete Spalte / Python...“ -> „Berechnete Spalten“ (mit beschreibenden Tooltips).

3. Zweizeiliges, standardmäßig ausgeklapptes Toolbar-Layout (bei Platzbedarf):
   - Gliedere die Toolbar bei Bedarf sauber mit `self.addToolBarBreak()` in zwei standardmäßig vollständig sichtbare Zeilen (ohne `>>`-Überlauf bei normaler Fensterbreite, `setMovable(False)`).

4. Schreibe `pytest-qt`-Tests für die neuen Toolbar-Buttons (Disabled ohne Filter, Enabled mit Filter, Löschverhalten für angezeigte vs. versteckte Reihen inkl. Undo, Labels/Tooltips) und führe `pytest` sowie `ruff check` aus, bis alles grün ist.
```

---

### Phase 22 (Workflow-Upgrade, ~2 h): „Datei → Neue CSV“ (`Strg+N`) für leere Arbeitsblätter von Grund auf

* **Motivation & Ausgangslage:**
  * Aktuell lässt sich im Editor nur eine bereits existierende CSV-Datei über *Datei → Öffnen…* laden. Möchte der Nutzer schnell eine neue Tabelle von Grund auf anlegen (oder Daten aus der Zwischenablage in eine leere CSV einfügen und speichern), fehlt unter *Datei* der Menüpunkt **„Neue CSV“** (`Strg+N`).
  * In Kombination mit Phase 19 (10 Phantomspalten rechts & 10 Phantomzeilen unten) ermöglicht *Datei → Neue CSV* ein echtes LibreOffice-Calc-Erlebnis: leeres Arbeitsblatt öffnen, direkt in `A1` lostippen oder per `Strg+V` einfügen und per `Strg+S` als neue CSV speichern.

* **Lösungsdesign & Teilpakete:**
  1. **Engine-Methode `CsvEngine.new_document(...)` (`src/csv_editor/engine/csv_engine.py`):**
     * Ergänze eine neue öffentliche Methode (ohne bestehende Signaturen zu verändern):
       `new_document(self, columns: list[str] | None = None, initial_rows: int = 0) -> TableSnapshot`.
     * Setzt den Dokumentzustand sauber zurück (Undo-/Redo-Stack, `EditOverlay`, Formeln, aktive Filter/Sortierungen, Rezept-Aufzeichnung und nicht mehr referenzierte `TempStore`-Dateien).
     * Erzeugt ein beschreibbares `TableSnapshot`:
       * Mit `columns=None` und `initial_rows=0`: komplett leeres Dokument (`columns=()`, `total_rows=0`, `visible_rows=0`), das in der UI direkt über die 10×10 Phantomzellen aus Phase 19 beschreibbar ist (sobald in eine Zelle getippt oder eingefügt wird, werden nur die tatsächlich genutzten Spalten und Zeilen materialisiert).
       * Mit optional vorgegebenen Spaltennamen (`columns=["Spalte_1", ...]`) legt es entsprechende `ColumnRef(ipc_path=None, dtype=pl.String())` an.
  2. **Menüpunkt *Datei → Neue CSV* (`Strg+N`) & sauberer Lifecycle (`src/csv_editor/ui/main_window.py`):**
     * Ergänze `self.action_new = QAction("Neue CSV", self)` mit `QKeySequence.StandardKey.New` (`Strg+N`) ganz oben im Menü `&Datei` (vor *Öffnen…*).
     * **Schutz vor Datenverlust:** Enthält das aktuell geöffnete Dokument ungespeicherte Änderungen (`self.is_dirty`), frage vorher wie beim Öffnen/Schließen nach (*Speichern / Verwerfen / Abbrechen*). Bei *Abbrechen* bleiben Dokument und Lockfile unverändert.
     * **Lockfile & Dokumentstatus:** Gibt ein ggf. aktives Lockfile der vorherigen Datei frei (`_doc_lock_manager.release()`), setzt `_current_file = None`, `_doc_open_mode = "normal"`, `_file_fingerprint = None`, `_active_export_template = None`, Fenstertitel auf `Unbenannt.csv — …` und `is_dirty = False` (erst nach dem ersten Edit wird das Dokument als geändert markiert).
     * **Nahtloses `Strg+S` für neue Dokumente:** Prüfe in `save_current_file()`, dass bei `_current_file is None` automatisch der *„Speichern unter“*-Dialog (`export_file_dialog`) geöffnet wird. Nach erfolgreichem Speichern sind `_current_file`, Dialekt-Vorlage und Lockfile gesetzt, sodass jedes weitere `Strg+S` direkt speichert.
     * **Zusammenspiel mit `VirtualCsvTableModel` (`table_model.py`):** Stelle sicher, dass ein leeres geladenes Snapshot (`snapshot is not None`, `data_row_count == 0`, `data_col_count == 0`) im beschreibbaren Modus die `10×10` Phantomzellen anzeigt, während der Initialzustand *ohne* Dokument (`snapshot is None`) wie bisher leer bleibt.

* **Akzeptanzkriterien:**
  1. Unter **Datei → Neue CSV** (`Strg+N`) lässt sich jederzeit ein neues, leeres CSV-Dokument anlegen; bei ungespeicherten Änderungen im vorherigen Dokument erscheint vorher eine Sicherheitsabfrage.
  2. Das vorherige Lockfile wird sauber freigegeben; der Fenstertitel zeigt `Unbenannt.csv` und der Read-Only-Modus wird auf `"normal"` zurückgesetzt.
  3. Direkt nach *Datei → Neue CSV* kann der Nutzer unmittelbar in `A1` (oder beliebige Zellen im Phantom-Grid) tippen, Formeln schreiben oder TSV-Daten per `Strg+V` einfügen.
  4. `Strg+S` auf einem unbenannten neuen Dokument öffnet automatisch *„Speichern unter“*, speichert atomar als valide CSV (nur die tatsächlich materialisierten Spalten/Zeilen) und aktiviert danach direktes Speichern.
  5. Engine- und `pytest-qt`-Tests (inkl. Dirty-Prompt-Abbruch, Lockfile-Freigabe, Tippen/Paste in leere neue CSV, `Strg+S` → Speichern unter) sowie `pytest` und `ruff check` laufen grün.

#### Copy-Paste-Prompt für Phase 22 („Datei → Neue CSV“)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 22 — sowie Phase 19 für das Phantom-Grid) sowie `src/csv_editor/engine/csv_engine.py`, `src/csv_editor/ui/main_window.py` und `src/csv_editor/ui/table_model.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um! Halte `src/csv_editor/engine/` komplett frei von `PySide6` und `src/csv_editor/ui/` komplett frei von `pyarrow`.

Aufgabe – Implementiere Phase 22 („Datei → Neue CSV“):

1. `CsvEngine.new_document` (`src/csv_editor/engine/csv_engine.py`):
   - Ergänze `new_document(self, columns: list[str] | None = None, initial_rows: int = 0) -> TableSnapshot`, das Undo/Redo, Overlay, Formeln, Filter/Sortierungen, Rezept-Steps und ungenutzte `TempStore`-Dateien sauber zurücksetzt und ein leeres beschreibbares `TableSnapshot` erzeugt.

2. Menü & Dokument-Lifecycle (`src/csv_editor/ui/main_window.py`, `table_model.py`):
   - Füge `action_new` („Neue CSV“, `Ctrl+N`) ganz oben ins Menü `&Datei` ein.
   - Prüfe vor dem Anlegen auf ungespeicherte Änderungen (Abfrage Speichern / Verwerfen / Abbrechen), gib ein bestehendes Lockfile frei, setze `_current_file = None`, `_doc_open_mode = "normal"`, `_active_export_template = None` und den Titel auf `Unbenannt.csv`.
   - Stelle sicher, dass `save_current_file()` (`Ctrl+S`) bei `_current_file is None` automatisch `export_file_dialog()` aufruft und danach direktes Speichern aktiv ist.
   - Stelle sicher, dass ein leeres geladenes Snapshot (`0×0` Daten) im beschreibbaren Modus die `10×10` Phantomzellen aus Phase 19 zum sofortigen Eintippen / Einfügen anbietet.

3. Schreibe Tests für `new_document`, Dirty-Abfrage, Lockfile-Freigabe, Eingabe & Paste in eine neue CSV sowie `Ctrl+S` -> Speichern unter; führe `pytest` und `ruff check` aus, bis alles grün ist.
```

---

### Phase 23 (UX-Upgrade, ~2,5–3 h): LibreOffice-Calc-Auto-Fill-Reihen für Einzelzahlen, Datumsreihen & `Strg`-Kopieren

* **Motivation & Ausgangslage:**
  * Aktuell kopiert `CsvEngine.auto_fill()` ([csv_engine.py](file:///c:/Users/luiss/Desktop/Antigrav%20Projekte/ArpoGrid/src/csv_editor/engine/csv_engine.py#L1203-L1437)) eine einzelne markierte Zahl beim Herunterziehen (`1` → `1, 1, 1, …`, Excel-Stil) und erkennt lineare Reihen erst ab 2 markierten Zellen (`1, 2` → `3, 4, 5`).
  * Für **Datumswerte** existiert bisher noch gar keine Serienlogik — sowohl ein einzelnes Datum (`01.01.2026`) als auch zwei Daten (`01.01.2026`, `08.01.2026`) werden beim Ziehen lediglich kopiert bzw. abwechselnd wiederholt.
  * Nutzer aus LibreOffice Calc erwarten beim Ziehen am Ausfüllkästchen standardmäßig **fortlaufendes Ausfüllen** (`1` → `2, 3, 4`; `01.01.2026` → `02.01.2026, 03.01.2026`) und gezieltes **Kopieren bei gedrückter `Strg`-Taste**.

* **Lösungsdesign & Teilpakete:**
  1. **Erweiterte Serien-Erkennung in `CsvEngine.auto_fill` (`src/csv_editor/engine/csv_engine.py` & `src/csv_editor/engine/dates.py`):**
     * **Vertrags-Sicherheit:** Bestehende Signatur bleibt 100 % abwärtskompatibel — nur ein optionaler Parameter `copy_only: bool = False` wird am Ende von `auto_fill(...)` ergänzt.
     * **Bei `copy_only=True` (`Strg` + Ziehen):** Überspringt die Zahlen-/Datums-Serienerkennung und kopiert/wiederholt die Ausgangswerte unverändert (Calc-Formeln verschieben sich weiterhin normal).
     * **Zahlenreihen (bei `copy_only=False`):**
       * **1 einzelne Zahl:** Zählt fortlaufend mit Schrittweite `+1` hoch (`1` → `2, 3, 4`; `1.5` → `2.5, 3.5`; beim Ziehen nach oben entsprechend `-1`).
       * **Schutz führender Nullen in Textspalten:** Strings mit führenden Nullen wie `"00123"` (z. B. PLZ/SKU in einer `pl.String`-Spalte) verlieren beim Auto-Fill niemals ihre führenden Nullen (entweder zifferngleich hochzählen `"00124"`, `"00125"` oder unverändert kopieren — konsistent festlegen und testen).
       * **2+ Zahlen:** Weiterhin erkannte lineare Schrittweite (`nums[1] - nums[0]`, inkl. Schrittweite `0` bei z. B. `5, 5` → `5, 5, 5`).
     * **Datumsreihen (bei `copy_only=False`):**
       * Erkennt gängige Datumsformate inkl. Originalformat-Erhalt (`DD.MM.YYYY`, `YYYY-MM-DD`, `DD/MM/YYYY`, `MM/DD/YYYY` sowie optionale Uhrzeit `HH:MM` / `HH:MM:SS`).
       * **1 einzelnes Datum:** Zählt fortlaufend `+1 Tag` im exakt selben Zielformat weiter (z. B. `31.12.2025` → `01.01.2026`, `02.01.2026`; `2025-12-31` → `2026-01-01`).
       * **2+ Daten:** Erkennt konstante Tages-Schrittweiten (z. B. `+7 Tage` Wochenschritt) sowie gleichmäßige Monats-/Jahresschritte (z. B. `01.01.2026`, `01.02.2026` → `01.03.2026`, `01.04.2026`, sauber geklemmt auf Monatsenden wie `31.01. -> 28.02. -> 31.03.`) und formatiert alle erzeugten Zellen im ursprünglichen Format.
     * **Out-of-Core-Streaming bei > `100_000` Zeilen:** Große Zahlen- oder Datumsreihen über `OVERLAY_PROMOTION_THRESHOLD` hinaus werden in `65.536`-Zeilen-Batches über `TempStore` in eine Sidecar-Spalte gestreamt (kein RAM-Überlauf im `"eco"`-Profil).
  2. **`Strg`-Modifier beim Fill-Handle in `SpreadsheetTableView` (`src/csv_editor/ui/table_view.py` & `main_window.py`):**
     * Prüfe beim Loslassen der Maus am Auto-Fill-Kästchen (sowohl im Haupt-Grid als auch in `_FrozenOverlayTableView`), ob `Qt.KeyboardModifier.ControlModifier` (`Strg`) gedrückt ist, und reiche `copy_only=is_ctrl_pressed` an das `auto_fill`-Signal / `CsvEngine.auto_fill` weiter.
     * Optionaler Statusleisten-Hinweis während des Ziehens (*„Auto-Fill: Reihe fortsetzen (Strg gedrückt halten zum Kopieren)“*).
  3. **Rezept-Unterstützung (`src/csv_editor/engine/recipe.py`):**
     * Speichere `copy_only` optional im `auto_fill`-`RecipeStep` (Default `False` für volle Abwärtskompatibilität bestehender `.csvrecipe.json`-Vorlagen) und reiche es in `RecipeRunner` durch.

* **Akzeptanzkriterien:**
  1. Ziehen einer einzelnen Zahl (`1`) nach unten erzeugt `2, 3, 4, …`; Ziehen mit gedrückter `Strg`-Taste (`copy_only=True`) kopiert `1, 1, 1, …`.
  2. Ziehen eines einzelnen Datums (`30.12.2025` bzw. `2025-12-30`) nach unten erzeugt fortlaufende Tage über den Jahreswechsel hinweg im exakt selben Format (`31.12.2025`, `01.01.2026`, `02.01.2026`); mit `Strg` wird das Datum kopiert.
  3. Ziehen von 2 Daten (`01.01.2026`, `08.01.2026` bzw. `01.01.2026`, `01.02.2026`) setzt die erkannte Wochen- bzw. Monatsschrittweite korrekt fort; 2+ Zahlen behalten ihre bisherige lineare Schrittweite.
  4. Große Auto-Fill-Reihen (`> OVERLAY_PROMOTION_THRESHOLD`) streamen sauber in `65.536`-Zeilen-Batches über `TempStore` mit vollem O(1)-Undo/Redo.
  5. Engine-, `pytest-qt`- und Rezept-Tests decken alle Fälle ab; `pytest` und `ruff check` laufen grün (`engine/` Qt-frei, `ui/` `pyarrow`-frei).

#### Copy-Paste-Prompt für Phase 23 (LibreOffice-Calc-Auto-Fill-Reihen & `Strg`-Kopieren)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 23) sowie `src/csv_editor/engine/csv_engine.py` (`auto_fill`), `src/csv_editor/engine/dates.py`, `src/csv_editor/engine/recipe.py`, `src/csv_editor/ui/table_view.py` und `src/csv_editor/ui/main_window.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um (ergänze nur den optionalen Parameter `copy_only: bool = False`)! Halte `src/csv_editor/engine/` komplett frei von `PySide6` und `src/csv_editor/ui/` komplett frei von `pyarrow`.

Aufgabe – Implementiere Phase 23 (LibreOffice-Calc-Auto-Fill-Reihen für Einzelzahlen, Datumsreihen & `Strg`-Kopieren):

1. Serien-Engine in `CsvEngine.auto_fill` (`src/csv_editor/engine/csv_engine.py` & `dates.py`):
   - Ergänze `copy_only: bool = False` an `CsvEngine.auto_fill(...)`.
   - Bei `copy_only=False`:
     - Einzelne Zahl -> `+1` fortlaufend (nach oben `-1`), unter sauberem Umgang mit `Int64`/`Float64` und Strings mit führenden Nullen.
     - 2+ Zahlen -> lineare Schrittweite wie bisher.
     - Einzelnes Datum -> `+1 Tag` im exakt erkannten Ausgangsformat (`DD.MM.YYYY`, `YYYY-MM-DD`, `DD/MM/YYYY`, `MM/DD/YYYY`, optional mit Zeitanteil).
     - 2+ Daten -> konstante Tages- oder Monatsschrittweite im Ausgangsformat.
   - Bei `copy_only=True`: Konstante/zyklische Kopie statt Serienfortsetzung (Formeln bleiben unverändert relativ verschoben).
   - Streame Serien oberhalb `OVERLAY_PROMOTION_THRESHOLD` in `65.536`-Zeilen-Batches über `TempStore` in eine Sidecar-Spalte.

2. UI- & Rezept-Integration (`table_view.py`, `main_window.py`, `recipe.py`):
   - Übergib beim Loslassen des Fill-Handles (`SpreadsheetTableView` + `_FrozenOverlayTableView`) `copy_only=bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)` an `auto_fill`.
   - Persistiere `copy_only` optional im `auto_fill`-`RecipeStep` und unterstütze es in `RecipeRunner`.

3. Schreibe umfassende Tests (Einzelzahl +1, 2 Zahlen Schrittweite, Einzeldatum +1 Tag über Jahreswechsel, 2 Daten Wochen-/Monatsschritt, `copy_only=True` / `Strg`, Undo/Redo, Rezept) und führe `pytest` sowie `ruff check` aus, bis alles grün ist.
```

---

### Phase 24 (UX-Upgrade, ~2,5–3 h): Suchen & Ersetzen – Option „Nur Auswahl“ (wie in LibreOffice Calc) & Symbol-Buttons für Öffnen / Speichern / Speichern unter

* **Motivation & Ausgangslage:**
  * Aktuell bietet `FindReplaceDialog` (`src/csv_editor/ui/dialogs/find_replace.py`) im Feld *„Bereich“* lediglich *„Alle Spalten“* oder eine einzelne komplette Spalte. Möchte der Nutzer gezielt nur innerhalb eines markierten Zellbereichs (z. B. Zeilen `100–250` in Spalten `B:C` oder per `Strg` gewählte Teilbereiche) suchen oder *„Alle ersetzen“* ausführen, fehlt die aus LibreOffice Calc bekannte Checkbox **„Nur Auswahl“**.
  * Zudem beanspruchen die ausgeschriebenen Datei-Buttons **„Öffnen…“**, **„Speichern“** und **„Speichern unter“** in `MainWindow` (`src/csv_editor/ui/main_window.py`) noch unnötig horizontale Breite, obwohl sich alle drei — analog zu den in Phase 21 umgestellten Undo-/Redo-Pfeilen — platzsparend und sofort erkennbar als kompakte **Vektor-Symbole** (Ordner, Diskette, Diskette+Badge) mit aussagekräftigen Tooltips darstellen lassen.

* **Lösungsdesign & Teilpakete:**
  1. **Option *„Nur Auswahl“* in `FindReplaceDialog` (`src/csv_editor/ui/dialogs/find_replace.py`):**
     * Ergänze im Optionsbereich die Checkbox `self.selection_only_check = QCheckBox("Nur Auswahl", self)`.
     * **LibreOffice-Calc-Automatik:** Beim Öffnen von `Strg+F` / `Strg+H` erkennt `MainWindow`, ob im Grid mehr als eine echte Datenzelle markiert ist; falls ja, wird *„Nur Auswahl“* automatisch voraktiviert (bei Einzelzell-Fokus bleibt sie standardmäßig aus, kann aber manuell umgeschaltet werden).
     * **Klare Bereichs-Anzeige:** Solange *„Nur Auswahl“* angehakt ist, wird die Spalten-Auswahl `self.scope_combo` deaktiviert (`setEnabled(False)`), sodass eindeutig sichtbar ist, dass die aktuelle Grid-Selektion den Such-/Ersetzbereich bestimmt.
     * Übergib `selection_only: bool` sauber an `MainWindow` (abwärtskompatibel über `is_selection_only()` bzw. erweitertes Signal).
  2. **Auswahl-begrenzte Suche & Ersetzung in der Engine (`src/csv_editor/engine/csv_engine.py`, `src/csv_editor/engine/operations.py`):**
     * **Vertrags-Sicherheit:** Bestehende Signaturen von `CsvEngine.find_next(...)` und `CsvEngine.replace_all(...)` bleiben 100 % abwärtskompatibel; ergänze lediglich einen optionalen Parameter (z. B. `selection_blocks: list[tuple[slice, list[str]]] | None = None`, Default `None`), der auch disjunkte `Strg`-Mehrfachauswahlen (`[(slice(0, 5), [col_a]), (slice(10, 15), [col_c])]`) exakt abbildet, ohne Kreuzprodukte mit unmarkierten Zellen zu verändern.
     * **`find_next_op` mit `selection_blocks`:**
       * Sucht in Lesereihenfolge (Zeile für Zeile, Spalte für Spalte) ausschließlich innerhalb der markierten `(visual_row, col_id)`-Zellen (inkl. Wrap-Around am Ende der Auswahl) — respektiert aktive Filter/Sortierungen, `EditOverlay`, eingefügte Zeilen (`INSERTED_ROW_BIT`), Regex und Groß-/Kleinschreibung.
       * Arbeitet batchweise (`BATCH_SIZE = 65_536`) mit Projektions-Pushdown über `TempStore` und kooperativem `CancelToken`.
     * **`replace_all_op` mit `selection_blocks`:**
       * Ersetzt Treffer ausschließlich in den markierten Zellen und gibt die exakte Trefferanzahl sowie ein neues `TableSnapshot` (inkl. O(1)-Undo/Redo) zurück.
       * **Dual-Target-Performance & RAM-Schutz:**
         * Kleinere Auswahlen (`<= OVERLAY_PROMOTION_THRESHOLD` markierte Zellen): schnelle In-Memory-Aktualisierung im `EditOverlay` (0 Bytes Disk-I/O) und gezielte Bereinigung nur der tatsächlich überschriebenen `(col_id, pid)`-Einträge in `self._formulas`.
         * Große Auswahlen (`> OVERLAY_PROMOTION_THRESHOLD`, z. B. ganze markierte Spalte oder Millionen Zeilen): Streaming in `65.536`-Zeilen-Batches über `TempStore` in eine neue Sidecar-IPC-Spalte mit Zeilen-Maske, sodass alle unmarkierten Zeilen unverändert bleiben und das `< 750 MB` RSS-Limit im `"eco"`-Profil strikt eingehalten wird.
       * **Rezept-Hinweis:** Da bereichsbezogene Zell-Auswahlen zeilenpositionsabhängig sind, nur globale Spalten-Ersetzungen wie bisher als `RecipeStep("find_replace")` aufzeichnen (oder explizit dokumentieren).
  3. **Grid-Integration & Auswahl-Erhalt (`src/csv_editor/ui/main_window.py`, `src/csv_editor/ui/table_view.py`):**
     * Hilfsmethode in `SpreadsheetTableView` (z. B. `get_selection_blocks() -> list[tuple[slice, list[str]]]`), die alle aktuell selektierten `QItemSelectionRange`-Blöcke sauber auf echte Datenzeilen/-spalten (`data_row_count` / `data_col_count`, ohne Phantomzellen aus Phase 19) zuschneidet.
     * **Auswahl bleibt beim *Weitersuchen* erhalten (wie in LibreOffice Calc):** Springt *Weitersuchen* im Modus *„Nur Auswahl“* zur nächsten Fundstelle, wird der Fokus-Cursor (`QItemSelectionModel.setCurrentIndex(target, QItemSelectionModel.SelectionFlag.NoUpdate)`) auf die Fundstelle gesetzt und hingescrollt, **ohne** die bestehende Bereichsmarkierung zu löschen — so funktionieren wiederholtes *Weitersuchen* und anschließendes *Alle ersetzen* auf exakt derselben Auswahl.
     * Ist *„Nur Auswahl“* aktiv, aber keine echte Datenzelle markiert, erscheint eine klare Statusmeldung im Dialog (*„Keine gültigen Zellen ausgewählt.“*). Im Read-Only-Modus bleibt *„Alle ersetzen“* gesperrt.
  4. **Kompakte Symbol-Buttons für *„Öffnen“*, *„Speichern“* & *„Speichern unter“* in der Toolbar (`src/csv_editor/ui/main_window.py`):**
     * Ersetze die ausgeschriebenen Toolbar-Text-Buttons `action_open` (*„Öffnen…“*), `action_save` (*„Speichern“*) und `action_export` (*„Speichern unter“*) — analog zum Undo-/Redo-Muster aus Phase 21 — durch klare, HiDPI-scharfe **Vektor-Icons** (`QPainter`-**Ordnersymbol** für *Öffnen*, Diskettensymbol für *Speichern*, Diskettensymbol mit Stift-/Plus-/Pfeil-Badge für *Speichern unter*, jeweils inkl. Normal- & Disabled-Zustand passend zur App-Palette).
     * Setze für die drei zugehörigen `QToolButton`s in `main_toolbar` `Qt.ToolButtonStyle.ToolButtonIconOnly`, sodass in der Toolbar platzsparend nur die Symbole erscheinen, während im Menü **&Datei** die vollen Beschriftungen **„Öffnen...“** (`action_open.text()`), **„Speichern“** (`action_save.text()`) und **„Speichern unter“** (`action_export.text()`) erhalten bleiben.
     * Hinterlege klare Tooltips: `"Öffnen (Strg+O)"` für `action_open`, `"Speichern (Strg+S)"` für `action_save` und `"Speichern unter / Exportieren (Strg+Umschalt+S)"` für `action_export`.

* **Akzeptanzkriterien:**
  1. `FindReplaceDialog` besitzt die Option **„Nur Auswahl“**, die bei einer Mehrfachzell-Markierung beim Öffnen automatisch vorausgewählt wird und `scope_combo` währenddessen deaktiviert.
  2. *Weitersuchen* mit aktivem *„Nur Auswahl“* findet ausschließlich Treffer innerhalb der markierten Zellen (inkl. Wrap-Around und disjunkter `Strg`-Auswahlblöcke) und behält die bestehende Markierung beim Springen von Treffer zu Treffer bei.
  3. *Alle ersetzen* mit aktivem *„Nur Auswahl“* ersetzt ausschließlich Treffer in den markierten Zellen (inkl. Regex, Case-Sensitivity, aktiven Filtern/Sortierungen, `EditOverlay` und O(1)-Undo/Redo); unmarkierte Zeilen/Spalten bleiben vollständig unverändert.
  4. Große Auswahlen (`> OVERLAY_PROMOTION_THRESHOLD`) laufen asynchron in `65.536`-Zeilen-Batches über `TempStore` ohne UI-Freeze und innerhalb des RAM-Limits; `engine/` bleibt `PySide6`-frei und `ui/` bleibt `pyarrow`-frei.
  5. **„Öffnen“** (`action_open`, Ordnersymbol), **„Speichern“** (`action_save`) und **„Speichern unter“** (`action_export`) erscheinen in der Toolbar als kompakte Symbol-Buttons (`ToolButtonIconOnly`, nicht-leeres Icon, klare Tooltips mit Shortcuts) ohne Überlauf, während im Menü *Datei* weiterhin ihre vollen Namen stehen.
  6. Engine- und `pytest-qt`-Tests (Einzelblock, disjunkte Mehrfachauswahl, Wrap-Around, Erhalt der Auswahl beim Weitersuchen, Gefilterte Sicht + Undo/Redo, Phantomzellen-Ausschluss, Auto-Aktivierung bei Mehrfachauswahl sowie Toolbar-Symbol-Buttons für Öffnen / Speichern / Speichern unter) und `ruff check` laufen grün.

#### Copy-Paste-Prompt für Phase 24 (Suchen & Ersetzen „Nur Auswahl“ & Datei-Symbole)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 24) sowie `src/csv_editor/ui/dialogs/find_replace.py`, `src/csv_editor/ui/main_window.py`, `src/csv_editor/ui/table_view.py`, `src/csv_editor/engine/csv_engine.py` (`find_next`, `replace_all`) und `src/csv_editor/engine/operations.py` (`find_next_op`, `replace_all_op`).
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um (ergänze nur optionale Parameter mit Default-Wert)! Halte `src/csv_editor/engine/` komplett frei von `PySide6` und `src/csv_editor/ui/` komplett frei von `pyarrow`.

Aufgabe – Implementiere Phase 24 (Suchen & Ersetzen – Option „Nur Auswahl“ & Öffnen-/Speichern-Symbole in der Toolbar):

1. `FindReplaceDialog` (`src/csv_editor/ui/dialogs/find_replace.py`):
   - Ergänze die Checkbox `selection_only_check` („Nur Auswahl“).
   - Deaktiviere `scope_combo`, solange „Nur Auswahl“ aktiv ist, und unterstütze das automatische Voraktivieren beim Öffnen, wenn mehr als eine echte Datenzelle markiert ist.

2. Engine (`src/csv_editor/engine/csv_engine.py`, `src/csv_editor/engine/operations.py`):
   - Erweitere `find_next` / `find_next_op` und `replace_all` / `replace_all_op` abwärtskompatibel um `selection_blocks: list[tuple[slice, list[str]]] | None = None`.
   - Begrenze Suche (inkl. Wrap-Around) und Ersetzung exakt auf die markierten `(visual_row, col_id)`-Zellen unter Berücksichtigung von Filtern, Sortierung, `EditOverlay` und `INSERTED_ROW_BIT`.
   - Nutze für kleine Auswahlen das `EditOverlay` (inkl. gezielter Formel-Bereinigung) und für große Auswahlen (`> OVERLAY_PROMOTION_THRESHOLD`) 65.536-Zeilen-Batch-Streaming über `TempStore` in Sidecar-IPC-Dateien mit Zeilenmaske und vollem O(1)-Undo/Redo.

3. `SpreadsheetTableView` & `MainWindow` (`table_view.py`, `main_window.py`):
   - Ergänze `get_selection_blocks()` (schneidet Phantomzellen aus Phase 19 sauber ab).
   - Setze beim Weitersuchen im Modus „Nur Auswahl“ nur den Current-Index (`QItemSelectionModel.SelectionFlag.NoUpdate`) + `scrollTo`, damit die bestehende Auswahl erhalten bleibt.
   - Deaktiviere/schütze „Alle ersetzen“ im Read-Only-Modus und melde verständlich, falls keine echten Zellen ausgewählt sind.
   - Ersetze in `main_toolbar` die Text-Buttons für `action_open` („Öffnen...“, Ordnersymbol), `action_save` („Speichern“, Diskettensymbol) und `action_export` („Speichern unter“, Diskette+Badge) durch kompakte HiDPI-Vektor-Symbole (`ToolButtonIconOnly`, Normal-/Disabled-Zustand, Tooltips `"Öffnen (Strg+O)"`, `"Speichern (Strg+S)"` bzw. `"Speichern unter / Exportieren (Strg+Umschalt+S)"`), während im Menü `&Datei` die vollen Beschriftungen erhalten bleiben.

4. Schreibe umfassende Engine- und `pytest-qt`-Tests für alle Akzeptanzkriterien (inkl. disjunkter Mehrfachauswahl, Wrap-Around, Auswahl-Erhalt, Filter/Sortierung, Undo/Redo, Phantomzellen-Guard sowie Symbol-Buttons für Öffnen / Speichern / Speichern unter) und führe `pytest` sowie `ruff check` aus, bis alles grün ist.
```

---

### Phase 24b (Qualitätssicherung, manuell): Test-Review durch den Nutzer

* **Ziel:** Vor Beginn von Phase 25 geht der Nutzer die Test-Suite (`tests/`) selbst noch einmal durch und bewertet Abdeckung, Lesbarkeit und Aussagekraft der Tests (insbesondere Phasen 19–24).
* **Umfang:**
  * Manuelles Review der neuen Tests (`test_phase22_new_csv.py`, `test_phase23_autofill_series.py`, `test_phase24_find_replace_selection.py`) und Ergänzung fehlender Randfälle.
  * Klärung der bekannten, nicht Phase-24-bezogenen Fehlschläge: `test_phase21_toolbar_and_filter_delete` (Toolbar-Überlauf `>>` im Offscreen-Modus), `test_visual_and_e2e` (Import-Dialog-Breite 1562 px), `test_phase2_engine_and_ui` (Export-Zeilenenden) sowie `test_sniffer_and_importer` (EOL-/Quote-Erkennung).
* **Abnahme:** Der Nutzer gibt die Test-Suite frei; `pytest` und `ruff check` laufen grün. Kein Code-Auftrag für den Agenten, solange keine konkreten Änderungswünsche vorliegen.

---

### Phase 25 (UX-Upgrade, ~2 h): Option „Leerzeichen trimmen“ (Trim Whitespaces) beim CSV-Import & bei „Text in Spalten“

* **Motivation & Ausgangslage:**
  * Viele praxisreale CSV-Exporte (z. B. aus ERP-Systemen oder Fixed-Width-ähnlichen Exports wie `1001 ;  Max Mustermann  ;  Berlin `) sowie Trennungen mit *„Text in Spalten“* (z. B. `"Äpfel, Birnen, Kirschen"` getrennt am Komma `,`) enthalten störende führende oder nachgestellte Leerzeichen.
  * Nutzer sollen per einfacher Checkbox **„Leerzeichen trimmen“** (standardmäßig **deaktiviert**, damit bestehende Importe/Splits bitgenau unverändert bleiben) sowohl direkt beim Einlesen im Import-Assistenten als auch beim Aufteilen in *„Text in Spalten“* führende und nachgestellte Whitespaces automatisch entfernen können.

* **Lösungsdesign & Teilpakete:**
  1. **CSV-Import: `trim_whitespace: bool = False` (`types.py`, `sniffer.py`, `importer.py`, `import_wizard.py`, `recipe.py`):**
     * **Vertrags-Sicherheit (`src/csv_editor/engine/types.py`):** Ergänze in `CsvImportConfig` das optionale Default-Feld `trim_whitespace: bool = False`.
     * **`ImportWizardDialog` (`src/csv_editor/ui/dialogs/import_wizard.py`):**
       * Ergänze die Checkbox `self.trim_whitespace_check = QCheckBox("Leerzeichen trimmen", self)` mit Default **`False`** (nicht angehakt) und sprechendem Tooltip (*„Entfernt führende und nachgestellte Leerzeichen in allen Zellen beim Import“*).
       * Jede Änderung löst sofort `_refresh_preview()` aus; `get_config()` übernimmt `trim_whitespace=self.trim_whitespace_check.isChecked()`.
     * **`sniffer.py` & `importer.py` (Gang 1 & Gang 2, 65k-Batches):**
       * In `sniff_csv()`: Bei `cfg.trim_whitespace=True` werden die Vorschau-Header und -Zellen getrimmt, sodass die Import-Vorschau 1:1 dem Import-Ergebnis entspricht.
       * In `import_csv_to_ipc()` (Gang 1 Polars-Batch-Pfad via `.str.strip_chars()` und Gang 2 Python-CSV-Batch-Pfad via `.strip()`): Entfernt bei `cfg.trim_whitespace=True` führende und nachgestellte Whitespaces vor der Typ-Inferenz bzw. Spaltentyp-Konvertierung (so wird z. B. `"  00123  "` bei `Text` zu `"00123"` und `"  42  "` bei `Standard`/`Zahl` sauber zu `42`). Bei `trim_whitespace=False` bleibt das Verhalten 100 % unverändert.
     * **`recipe.py`:** Persistiere `trim_whitespace` optional in `Recipe.import_config` (Default `False`).
  2. **„Text in Spalten“: `trim_whitespace: bool = False` (`text_to_cols.py`, `csv_engine.py`, `operations.py`, `main_window.py`, `recipe.py`):**
     * **`TextToColumnsDialog` (`src/csv_editor/ui/dialogs/text_to_cols.py`):**
       * Ergänze die Checkbox `self.trim_whitespace_check = QCheckBox("Leerzeichen trimmen", self)` mit Default **`False`** (nicht angehakt) im Formular.
       * Bei Umschalten aktualisiert sich die 20-Zeilen-Live-Vorschau sofort (z. B. `"A, B, C"` am `,` getrennt → `"A"`, `"B"`, `"C"` statt `"A"`, `" B"`, `" C"`).
       * Halte `get_params()` abwärtskompatibel bzw. biete zusätzlich `trim_whitespace() -> bool` (oder sauber synchronisiert mit `MainWindow.open_text_to_columns_dialog`).
     * **Engine (`csv_engine.py`, `operations.py`):**
       * Ergänze in `CsvEngine.split_text_to_columns(...)` und `split_text_to_columns_op(...)` den optionalen Parameter `trim_whitespace: bool = False` am Ende der Signatur (100 % abwärtskompatibel!).
       * Wendet bei `trim_whitespace=True` innerhalb des `65.536`-Zeilen-Batch-Streams `.str.strip_chars()` (bzw. `.strip()` für Overlay-/eingefügte Zeilen) auf alle neu erzeugten Spalten an — inkl. O(1)-Undo/Redo über `TempStore`.
     * **`recipe.py`:** Speichere `trim_whitespace` optional im `split_text_to_columns`-`RecipeStep` (Default `False`) und unterstütze es in `RecipeRunner` sowie `format_recipe_as_prompt`.

* **Akzeptanzkriterien:**
  1. Im `ImportWizardDialog` und in `TextToColumnsDialog` existiert jeweils die Checkbox **„Leerzeichen trimmen“**, die standardmäßig **deaktiviert** (`False`) ist und die jeweilige Live-Vorschau unmittelbar aktualisiert.
  2. Beim CSV-Import mit `trim_whitespace=True` werden führende/nachgestellte Whitespaces in Gang 1 **und** Gang 2 identisch entfernt (inkl. Erhalt führender Nullen bei `Text`-Spalten); mit `trim_whitespace=False` bleiben Leerzeichen exakt erhalten.
  3. Bei *„Text in Spalten“* mit `trim_whitespace=True` werden alle erzeugten Zielspalten in `65.536`-Zeilen-Batches über `TempStore` getrimmt (inkl. `EditOverlay`, eingefügten Zeilen, O(1)-Undo/Redo und Rezept-Ausführung); mit `trim_whitespace=False` bleibt das bisherige Verhalten unverändert.
  4. Bestehende Signaturen in `types.py` und `csv_engine.py` bleiben 100 % abwärtskompatibel (`engine/` `PySide6`-frei, `ui/` `pyarrow`-frei).
  5. Engine-, Rezept- und `pytest-qt`-Tests decken Import (Gang 1 & 2, Vorschau, Text/Zahl), Text-in-Spalten (Vorschau, Ausführung, Undo, Rezept) und Default-Aus-Zustand vollständig ab; `pytest` und `ruff check` laufen grün.

#### Copy-Paste-Prompt für Phase 25 (Trim Whitespaces beim Import & Text in Spalten)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 25) sowie `src/csv_editor/engine/types.py`, `src/csv_editor/engine/sniffer.py`, `src/csv_editor/engine/importer.py`, `src/csv_editor/engine/operations.py` (`split_text_to_columns_op`), `src/csv_editor/engine/csv_engine.py` (`split_text_to_columns`), `src/csv_editor/engine/recipe.py`, `src/csv_editor/ui/dialogs/import_wizard.py`, `src/csv_editor/ui/dialogs/text_to_cols.py` und `src/csv_editor/ui/main_window.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um (ergänze nur optionale Felder/Parameter mit Default `False`)! Halte `src/csv_editor/engine/` komplett frei von `PySide6` und `src/csv_editor/ui/` komplett frei von `pyarrow`.

Aufgabe – Implementiere Phase 25 (Option „Leerzeichen trimmen“ beim CSV-Import & bei „Text in Spalten“):

1. CSV-Import (`types.py`, `sniffer.py`, `importer.py`, `import_wizard.py`, `recipe.py`):
   - Ergänze `trim_whitespace: bool = False` in `CsvImportConfig`.
   - Ergänze in `ImportWizardDialog` die Checkbox „Leerzeichen trimmen“ (standardmäßig deaktiviert) mit sofortiger Aktualisierung der Vorschau und Übernahme in `get_config()`.
   - Implementiere das Trimmen identisch für Vorschau (`sniffer.py`), Gang 1 und Gang 2 (`importer.py`, 65k-Batches) inkl. Erhalt führender Nullen in Textspalten und optionaler Rezept-Persistenz.

2. Text in Spalten (`text_to_cols.py`, `operations.py`, `csv_engine.py`, `main_window.py`, `recipe.py`):
   - Ergänze in `TextToColumnsDialog` die Checkbox „Leerzeichen trimmen“ (standardmäßig deaktiviert) mit sofortiger Live-Vorschau-Aktualisierung.
   - Erweitere `CsvEngine.split_text_to_columns` und `split_text_to_columns_op` abwärtskompatibel um `trim_whitespace: bool = False` (65k-Batch-Streaming über `TempStore`, inkl. Overlay & Undo/Redo) und leite den Wert aus `MainWindow` sowie `RecipeRunner` durch.

3. Schreibe umfassende Engine-, Rezept- und `pytest-qt`-Tests (Default `False`, Gang 1 & Gang 2 Parität, Live-Vorschau, Text-in-Spalten mit/ohne Trimmen, Undo/Redo) und führe `pytest` sowie `ruff check` aus, bis alles grün ist.
```

---

### Phase 26 (UX-Upgrade, ~2–2,5 h): Persistente Nutzer-Standardkonfiguration (`UserConfig`, „Als Standard speichern“ & Einstellungsdialog)

* **Motivation & Ausgangslage:**
  * Bisher werden nur einzelne Ansichtsoptionen (`memory_mode`, `number_display_format`) über `QSettings` gemerkt, während wiederkehrende persönliche Voreinstellungen für Import-Optionen (z. B. *„Alles als Text laden“*, *„Leerzeichen trimmen“*, Ziel-Datumsformat), Export-Format (Delimiter, Encoding, Zeilenende) und Werkzeuge (*Text in Spalten*, *Datumsformat*, *Suchen & Ersetzen*) bei jedem Öffnen erneut gewählt werden müssen.
  * **Bewusste Abgrenzung beim CSV-Import (Sniffer-Schutz):** Dateispezifische Dialekt-Eigenschaften, die sich von Datei zu Datei realistisch ändern können — insbesondere **Trennzeichen (`delimiter`)**, **Encoding**, **Zeilenende (`line_terminator`)**, **Quote-Char**, `skip_rows` sowie spaltenindex-abhängige `column_types` — werden **bewusst NICHT** als fester Import-Standard gespeichert, damit der automatische Sniffer jede fremde CSV weiterhin zuverlässig erkennt. Gespeichert werden ausschließlich stabile Nutzer-Präferenzen!

* **Lösungsdesign & Teilpakete:**
  1. **Qt-freies Konfigurationsmodul (`src/csv_editor/engine/user_config.py`):**
     * Dataclass `UserConfig` mit klaren, stabilen Standardwerten, geladen/gespeichert als menschenlesbare JSON-Datei im Plattform-Config-Ordner (`%APPDATA%\ArpoGrid\config.json` unter Windows, `$XDG_CONFIG_HOME/ArpoGrid/config.json` bzw. `~/.config/ArpoGrid/config.json` unter Linux; in Tests über optionalen `path`-Parameter isolierbar).
     * Atomares Speichern (`.part` + `os.replace()`) und fehlertolerantes Laden (unbekannte Keys ignorieren, fehlende oder ungültige Werte sicher auf Defaults zurücksetzen — niemals Absturz bei defekter `config.json`).
     * **Enthaltene Einstellungen (bewusst kuratiert):**
       * **Import-Präferenzen (dateiunabhängig — KEIN `delimiter`, KEIN `encoding`, KEIN `quote_char`, KEIN `line_terminator`, KEIN `skip_rows`):**
         * `import_all_as_text: bool = False`
         * `import_trim_whitespace: bool = False`
         * `import_has_header: bool = True`
         * `import_date_target_format: str = "YYYY-MM-DD"`
       * **Export-Standards (für neue CSVs & Standard-Export-Dialog):**
         * `export_delimiter: str = ";"`
         * `export_encoding: str = "utf-8"`
         * `export_quote_char: str = '"'`
         * `export_line_terminator: ConcreteLineTerminator = "\r\n"` (bzw. plattformabhängig)
         * `export_include_header: bool = True`
       * **Ansicht & Engine:**
         * `memory_mode: MemoryMode = "auto"`
         * `memory_custom_budget_mb: int | None = None`
         * `number_display_format: NumberDisplayFormat = "dot_only"`
       * **Werkzeug-Präferenzen:**
         * `text_to_cols_trim_whitespace: bool = False`
         * `date_dialog_target_format: str = "TT.MM.JJJJ"`
         * `date_dialog_locale: Literal["de", "en"] = "de"`
     * Hilfsfunktionen: `default_config_path() -> Path`, `load_user_config(path: Path | None = None) -> UserConfig`, `save_user_config(cfg: UserConfig, path: Path | None = None) -> Path`, `reset_user_config(path: Path | None = None) -> UserConfig`.
  2. **Direktes *„Als Standard speichern“* in Dialogen (`import_wizard.py`, `export_dialog.py`, `text_to_cols.py`):**
     * **`ImportWizardDialog`:** Kleiner Button **„Als Standard speichern“** mit klarem Tooltip (*„Speichert Ihre Import-Präferenzen (Alles als Text, Leerzeichen trimmen, Kopfzeile, Datums-Zielformat). Trennzeichen, Encoding, Quote und Zeilenende bleiben dateiabhängig automatisch erkannt.“*). Beim Öffnen des Wizards werden zuerst die Sniffer-Werte für Trennzeichen/Encoding/Quote/EOL übernommen und anschließend die gespeicherten Nutzer-Präferenzen (`import_all_as_text`, `import_trim_whitespace`, `import_has_header`, `import_date_target_format`) angewendet.
     * **`ExportDialog`:** Button **„Als Standard speichern“** speichert die gewählten Export-Defaults (`delimiter`, `encoding`, `quote_char`, `line_terminator`, `include_header`) in `UserConfig`; bei neuem Dokument (ohne bestehende Datei-Vorlage) lädt der Dialog diese Defaults automatisch.
     * **`TextToColumnsDialog` / `DateFormatDialog`:** Übernehmen ihre gespeicherten Werkzeug-Defaults aus `UserConfig`.
  3. **Zentraler Einstellungsdialog (`src/csv_editor/ui/dialogs/settings_dialog.py` & `main_window.py`):**
     * Menüpunkt **Ansicht → Standard-Konfiguration…** (bzw. unter *Bearbeiten / Ansicht*).
     * Übersichtliche Gruppen (*Import-Präferenzen*, *Export-Standards*, *Ansicht & Speicher*, *Werkzeuge*), ein expliziter Hinweis bei Import-Präferenzen, dass dateispezifische Dialektwerte (Trennzeichen, Encoding, EOL, Quote) stets automatisch erkannt werden.
     * Buttons **„Auf Werkseinstellungen zurücksetzen“**, optional **„Konfiguration exportieren / importieren (.json)“** (für Team-Weitergabe/Backup) sowie sofortiges Live-Übernehmen von `memory_mode` und `number_display_format` im `MainWindow`.
     * Saubere Synchronisation/Migration bestehender `QSettings`-Einträge (`memory_mode`, `number_display_format`) beim ersten Start.

* **Akzeptanzkriterien:**
  1. `UserConfig` liegt unter `src/csv_editor/engine/user_config.py` (100 % `PySide6`-frei), speichert atomar als JSON und lädt fehlertolerant bei fehlenden, korrupten oder unbekannten Schlüsseln.
  2. **Sniffer-Garantie:** Gespeicherte Import-Defaults überschreiben **niemals** das automatisch erkannte Trennzeichen, Encoding, Quote-Zeichen oder Zeilenende einer neu geöffneten CSV — nur die stabilen Nutzer-Präferenzen (`all_as_text`, `trim_whitespace`, `has_header`, `import_date_target_format`) werden vorbelegt.
  3. *„Als Standard speichern“* im Import-Assistenten und Export-Dialog sowie der zentrale Dialog *Standard-Konfiguration…* (inkl. *Auf Werkseinstellungen zurücksetzen*) persistieren Änderungen sauber und wirken beim nächsten Dialog-/App-Start.
  4. Bestehende öffentliche Signaturen in `types.py` und `csv_engine.py` bleiben unverändert (`engine/` `PySide6`-frei, `ui/` `pyarrow`-frei).
  5. Unit- und `pytest-qt`-Tests (Roundtrip, atomares Schreiben, defektes JSON, Sniffer-Schutz bei gespeicherter Import-Config, Export-Defaults, Reset auf Werkseinstellungen) sowie `pytest` und `ruff check` laufen grün.

#### Copy-Paste-Prompt für Phase 26 (Persistente Nutzer-Standardkonfiguration)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 26) sowie `src/csv_editor/ui/main_window.py`, `src/csv_editor/ui/dialogs/import_wizard.py`, `src/csv_editor/ui/dialogs/export_dialog.py`, `src/csv_editor/ui/dialogs/text_to_cols.py` und `src/csv_editor/ui/dialogs/date_format_dialog.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um! Halte `src/csv_editor/engine/` komplett frei von `PySide6` und `src/csv_editor/ui/` komplett frei von `pyarrow`.

Aufgabe – Implementiere Phase 26 (Persistente Nutzer-Standardkonfiguration):

1. Qt-freie `UserConfig` (`src/csv_editor/engine/user_config.py`):
   - Implementiere `UserConfig` mit `default_config_path()`, `load_user_config()`, `save_user_config()` (atomar via `.part` + `os.replace()`) und `reset_user_config()`.
   - Speichere beim Import AUSSCHLIESSLICH stabile Nutzer-Präferenzen (`import_all_as_text`, `import_trim_whitespace`, `import_has_header`, `import_date_target_format`) — ausdrücklich KEIN Trennzeichen, Encoding, Quote-Char, Zeilenende, `skip_rows` oder `column_types`.
   - Speichere zusätzlich Export-Defaults (`delimiter`, `encoding`, `quote_char`, `line_terminator`, `include_header`), Ansichts-/Speicher-Einstellungen (`memory_mode`, `memory_custom_budget_mb`, `number_display_format`) und Werkzeug-Defaults (`text_to_cols_trim_whitespace`, `date_dialog_target_format`, `date_dialog_locale`).

2. Dialoge & `MainWindow` (`import_wizard.py`, `export_dialog.py`, `settings_dialog.py`, `main_window.py`):
   - Ergänze „Als Standard speichern“ im `ImportWizardDialog` (mit Hinweis, dass dateispezifische Dialektwerte automatisch erkannt bleiben) und im `ExportDialog`.
   - Erstelle `SettingsDialog` (`src/csv_editor/ui/dialogs/settings_dialog.py`) erreichbar über das Hauptmenü, inkl. „Auf Werkseinstellungen zurücksetzen“ und optionalem JSON-Import/Export, und wende gespeicherte Defaults beim Öffnen der jeweiligen Dialoge bzw. beim App-Start an.

3. Schreibe umfassende Tests (`tests/test_user_config.py`) für JSON-Roundtrip, Fehlertoleranz, Sniffer-Schutz (Trennzeichen/Encoding werden nicht überschrieben), Dialog-Vorbelegung, Reset und `MainWindow`-Integration; führe `pytest` und `ruff check` aus, bis alles grün ist.
```

---

### Phase 27 (UX-Upgrade, ~2–3 h): Regex-Filter in den Spaltenfiltern (wie in LibreOffice Calc)

* **Motivation & Ausgangslage:**
  * Der Autofilter (`src/csv_editor/ui/dialogs/autofilter.py`) bietet Wertelisten und einfache Textbedingungen. LibreOffice Calc erlaubt im Standardfilter zusätzlich die Option **„Reguläre Ausdrücke“** (z. B. `^ABC.*\d{3}$`), um komplexe Muster zu filtern.
* **Lösungsdesign & Teilpakete:**
  1. **Engine (`types.py`, `operations.py`, `csv_engine.py`):** Neuer Filter-Operator `regex` (abwärtskompatibel, ohne bestehende Felder/Signaturen umzubenennen), optional mit Flag für Groß-/Kleinschreibung. Auswertung batchweise (`BATCH_SIZE = 65_536`) mit Projektions-Pushdown über Polars `str.contains(pattern)`; Overlay-Edits und eingefügte Zeilen werden berücksichtigt. Ungültige Muster werden vor der Ausführung validiert und liefern eine verständliche Fehlermeldung (kein Absturz); `CancelToken` und Fortschritt wie bei bestehenden Filtern.
  2. **UI (`autofilter.py`, `main_window.py`):** Bedingung *„Entspricht Regex“* (und *„Entspricht Regex nicht“*) mit Eingabefeld, Checkbox *„Groß-/Kleinschreibung“*, Live-Validierung des Musters (rote Markierung + Hinweistext) und Kennzeichnung aktiver Regex-Filter im Spaltenkopf bzw. in der Filter-Statusanzeige. Ausführung asynchron im `QThreadPool`, kein Voll-Scan auf dem Main-Thread.
  3. **Rezepte:** Regex-Filter werden als `RecipeStep` aufgezeichnet und lassen sich über den `RecipeRunner` wiedergeben.
* **Akzeptanzkriterien:**
  1. Der Autofilter bietet *Regex*-Bedingungen (inkl. Negation und Case-Option); Treffer entsprechen `re`/Polars-Semantik.
  2. Ungültige Regex wird abgefangen und angezeigt; kombinierbar mit anderen Filtern, Sortierung, Undo/Redo und „Angezeigte/Versteckte Reihen löschen“.
  3. Läuft batchweise und asynchron innerhalb der RAM-Limits; `engine/` bleibt `PySide6`-frei, `ui/` bleibt `pyarrow`-frei.
  4. Engine- und `pytest-qt`-Tests (Muster, Negation, Case, ungültiges Muster, Kombination mit Filtern, Rezept-Replay) sowie `ruff check` laufen grün.

#### Copy-Paste-Prompt für Phase 27 (Regex-Filter)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 27) sowie `src/csv_editor/ui/dialogs/autofilter.py`, `src/csv_editor/engine/types.py` (`FilterCondition`), `src/csv_editor/engine/operations.py` (`_build_filter_expr`) und `src/csv_editor/engine/recipe.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um (nur Erweiterungen mit Default-Werten)! Halte `src/csv_editor/engine/` komplett frei von `PySide6` und `src/csv_editor/ui/` komplett frei von `pyarrow`.

Aufgabe – Implementiere Phase 27 (Regex-Filter wie LibreOffice Calc „Reguläre Ausdrücke“):
1. Engine: Neuer Operator `regex` (+ Negation, Case-Option) in `FilterCondition`/`_build_filter_expr` via Polars `str.contains`, batchweise, mit Validierung ungültiger Muster.
2. UI: Bedingung „Entspricht Regex“ im Autofilter inkl. Live-Validierung, Case-Checkbox und Anzeige aktiver Regex-Filter; asynchrone Ausführung.
3. Rezepte: Aufzeichnung/Replay als `RecipeStep`.
4. Schreibe Engine- und `pytest-qt`-Tests und führe `pytest` sowie `ruff check` aus, bis alles grün ist.
```

---

### Phase 28 (Internationalisierung / i18n, ~1–2 Tage): Mehrsprachigkeit (DE / EN & erweiterbare JSON-Sprachdateien, Sprachwechsel mit Neustart)

* **Motivation & Ausgangslage:**
  * Aktuell sind sämtliche UI-Texte (Menüs, Werkzeugleiste, Kontextmenüs, alle Dialoge, Statusleiste) sowie Engine-Meldungen (Fortschrittstexte, Fehlermeldungen, Undo-Beschreibungen, Rezept-Labels, Dropdown-Optionen) direkt als deutsche Strings im Code hinterlegt.
  * Damit ArpoGrid international einsetzbar wird (zuerst **Deutsch + Englisch**, später beliebig viele weitere Sprachen mit minimalem Aufwand), sollen alle sichtbaren Texte zentral über ein schlankes, Qt-freies Übersetzungssystem bezogen werden.
  * **Leichte Pflege für Sprach-Ergänzungen & spätere UI-Änderungen (Design-Priorität):** Die Umsetzung soll von Anfang an so klar strukturiert und entkoppelt sein, dass sich später sowohl **weitere Sprachen bzw. Sprach-Ergänzungen** (z. B. durch einfaches Ablegen oder Ergänzen einer `<lang>.json`-Datei inkl. automatischer Erkennung) als auch **spätere UI-Änderungen** (neue, geänderte oder entfernte Dialoge, Buttons, Menüs und Texte) unkompliziert und nachvollziehbar nachtragen lassen — durch eine eindeutige, nach UI-Bereichen gegliederte Schlüssel-Konvention, sicheren Fallback auf die Standardsprache bei noch fehlenden Einträgen sowie automatisierte Prüfungen auf fehlende/verwaiste Schlüssel und Platzhalter.
  * **Bewusste Architektur-Entscheidung (Neustart bei Sprachwechsel):** Eine Änderung der Sprache **erzwingt einen sauberen Neustart der Anwendung** (kein komplexes Live-`retranslate_ui()` über alle offenen Widgets/Menüs nötig). Das hält die UI-Schicht schlank und fehlerfrei.

* **Lösungsdesign & Teilpakete:**
  1. **Qt-freies i18n-Modul (`src/csv_editor/i18n.py` + `src/csv_editor/locales/*.json`):**
     * Strikte Einhaltung der `AGENTS.md`-Regel: **kein `PySide6`-Import** in `i18n.py` oder unter `src/csv_editor/engine/`, sodass sowohl die Desktop-GUI als auch die Headless-CLI (`csv-editor run`) dieselben Sprachdateien nutzen.
     * Zentrale API:
       * `t(key: str, **kwargs: Any) -> str` (mit sicherer Fallback-Kette: aktive Sprache → `"de"` → `key` selbst, niemals Absturz bei fehlendem Key).
       * `set_language(lang_code: str) -> None`, `get_language() -> str`, `available_languages() -> list[tuple[str, str]]` (erkennt vorhandene `locales/*.json`-Dateien samt Sprach-Metadaten automatisch, sodass neue Sprachen ohne Code-Änderungen im Menü erscheinen).
     * Sprachdateien als leicht wartbare, logisch nach UI-Bereich/Dialog gegliederte JSON-Dateien (`src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`), sodass sowohl neue Sprachen (z. B. `fr.json`, `es.json`) als auch neue UI-Elemente/Dialoge klar strukturiert und ohne Seiteneffekte ergänzt werden können.
     * `pyproject.toml` / PyInstaller-Konfiguration stellt sicher, dass `locales/*.json` im Wheel und im Bundle mitverpackt werden.
  2. **Extraktion aller UI- & Engine-Strings:**
     * **UI (`src/csv_editor/ui/`):** Menüs, Toolbar-Labels/Tooltips, Statusleiste, Spalten-/Zeilen-Kontextmenüs sowie alle Dialoge (`import_wizard.py`, `export_dialog.py`, `autofilter.py`, `sort_dialog.py`, `find_replace.py`, `mass_ops.py`, `text_to_cols.py`, `python_calc.py`, `mojibake_repair.py`, `date_format_dialog.py`, `column_type_dialog.py`, `recipe_panel.py`, `settings_dialog.py`).
     * **Engine (`src/csv_editor/engine/`):** Fortschrittsmeldungen, Fehlermeldungen, Undo-Beschreibungen, Rezept-Labels sowie dynamische Option-Labels (z. B. `IMPORT_COLUMN_TYPE_OPTIONS`, `COLUMN_TARGET_TYPE_OPTIONS`, `SOURCE_MODE_OPTIONS`).
     * **Qt-Standarddialoge:** Beim App-Start in `main.py` zusätzlich den passenden `QTranslator` (`qtbase_<lang>`) laden, damit System-Buttons (`OK`, `Abbrechen`, `Datei öffnen`) konsistent übersetzt erscheinen.
  3. **Sprachauswahl & erzwungener Neustart (`src/csv_editor/ui/main_window.py`, `src/csv_editor/main.py`):**
     * Menüpunkt **Ansicht / Einstellungen → Sprache** (exklusive `QActionGroup` mit z. B. `Deutsch`, `English` — dynamisch aus `available_languages()` befüllt), persistent gespeichert über `QSettings("CsvEditor", "CsvEditor")` unter `"ui_language"` (Default `"de"`).
     * **Erzwungener Neustart bei Sprachwechsel:**
       * Wählt der Nutzer eine andere Sprache, wird ein klarer Dialog angezeigt (*„Sprachänderung erfordert einen Neustart – jetzt neu starten?“* mit **„Jetzt neu starten“** und **„Abbrechen“**).
       * Bei *Abbrechen* bleibt die bisherige Sprache unverändert (kein inkonsistenter Mischzustand).
       * Bei *„Jetzt neu starten“* wird zunächst der normale `is_dirty`-Schutz für ungespeicherte Änderungen geprüft (*Speichern / Verwerfen / Abbrechen*), die neue Sprache in `QSettings` persistiert, das aktuelle Lockfile sowie `CsvEngine` sauber geschlossen und die Anwendung per `QProcess.startDetached(...)` (bzw. Exit-Code/Relaunch-Helper) frisch in der neuen Sprache gestartet.
  4. **Fachliche Lokalisierung & Test-Kompatibilität:**
     * Calc-Formeln (`formulas.py`) und Datumsformate (`dates.py`) unterstützen bereits DE + EN; bei weiteren Sprachen lassen sich Funktions-Aliase und Monatsnamen direkt ergänzen.
     * Standard-Sprache in automatisierten Tests bleibt `"de"`, damit bestehende Tests stabil bleiben; neue i18n-Tests prüfen Sprachumschaltung (`de` ↔ `en`), Key-Vollständigkeit zwischen allen `locales/*.json`-Dateien, Platzhalter-Konsistenz (`{...}`) und das Neustart-Verhalten.

* **Akzeptanzkriterien:**
  1. Keine bestehenden öffentlichen Klassen-, Feld- oder Methodensignaturen in `types.py` oder `csv_engine.py` werden umbenannt; `engine/` und `i18n.py` bleiben 100 % `PySide6`-frei, `ui/` bleibt `pyarrow`-frei.
  2. Alle Schlüssel in `locales/de.json` und `locales/en.json` sind 1:1 deckungsgleich (inkl. identischer Format-Platzhalter), automatisiert durch einen Unit-Test geprüft; neue `locales/<lang>.json`-Dateien werden von `available_languages()` automatisch erkannt und UI-Texte folgen einer klaren, leicht erweiterbaren Schlüsselstruktur.
  3. Beim Start mit gespeicherter Sprache `"en"` erscheinen Hauptfenster, Menüs, Toolbar, Dialoge, Statusleiste und Engine-Meldungen durchgängig auf Englisch (inkl. Qt-Standarddialogen).
  4. Das Ändern der Sprache im Menü erzwingt einen sauberen Neustart (mit Schutz ungespeicherter Änderungen und Lockfile-Freigabe; bei Abbruch bleibt die alte Sprache aktiv).
  5. Alle bestehenden und neuen `pytest`-Tests sowie `ruff check` laufen vollständig grün.

#### Copy-Paste-Prompt für Phase 28 (Internationalisierung / i18n)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 28: „Internationalisierung / i18n“) sowie `src/csv_editor/main.py`, `src/csv_editor/ui/main_window.py` und `pyproject.toml`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um! Halte `src/csv_editor/i18n.py` und `src/csv_editor/engine/` komplett frei von `PySide6` und `src/csv_editor/ui/` komplett frei von `pyarrow`.

Aufgabe – Implementiere Phase 28 (Mehrsprachigkeit DE / EN mit erzwungenem Neustart beim Sprachwechsel, leicht pflegbar für Sprach-Ergänzungen & spätere UI-Änderungen):

1. Qt-freie, leicht pflegbare i18n-Infrastruktur (`src/csv_editor/i18n.py`, `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`):
   - Implementiere `t(key: str, **kwargs) -> str`, `set_language(lang: str)`, `get_language() -> str` und `available_languages()` (dynamische Erkennung aller `locales/*.json`-Dateien) mit sicherem Fallback auf `"de"` bzw. `key`.
   - Strukturiere die Übersetzungsschlüssel klar nach UI-Bereichen/Dialogen und Engine-Modulen, damit sich später sowohl Sprach-Ergänzungen (weitere Sprachen / fehlende Texte) als auch spätere UI-Änderungen (neue, geänderte oder entfernte Elemente) unkompliziert nachtragen lassen — inkl. Test-Prüfung auf fehlende, verwaiste oder platzhalter-inkonsistente Schlüssel über alle `locales/*.json`-Dateien hinweg.
   - Stelle in `pyproject.toml` sicher, dass `locales/*.json` als Paketdaten enthalten sind.

2. Extrahiere alle sichtbaren deutschen Strings aus `src/csv_editor/ui/` und benutzerrelevanten Meldungen in `src/csv_editor/engine/` in `de.json` und übersetze sie vollständig nach `en.json`.
   - Lade beim GUI-Start in `src/csv_editor/main.py` zuerst die gespeicherte Sprache aus `QSettings("CsvEditor", "CsvEditor")` (`"ui_language"`, Default `"de"`), setze sie via `set_language(...)` und lade zusätzlich `qtbase_<lang>` per `QTranslator`.

3. Sprachwechsel mit erzwungenem Neustart (`src/csv_editor/ui/main_window.py`):
   - Ergänze das Untermenü „Sprache / Language“ unter Einstellungen/Ansicht (dynamisch gespeist aus `available_languages()`).
   - Bei Auswahl einer neuen Sprache: zeige Bestätigungsdialog („Neustart erforderlich“ -> „Jetzt neu starten“ / „Abbrechen“). Bei Abbruch alte Sprache belassen; bei Bestätigung ggf. ungespeicherte Änderungen abfragen, neue Sprache in `QSettings` speichern, Lockfile & Engine sauber schließen und Anwendung sauber neu starten.

4. Schreibe Tests (`tests/test_i18n.py`) für Key-/Platzhalter-Parität zwischen `de.json` und `en.json`, automatische Spracherkennung, `t()`-Fallback, englisches Rendering von `MainWindow` & Dialogen sowie den Neustart-/Abbruch-Workflow (gemockter Relaunch); führe `pytest` und `ruff check` aus, bis alles grün ist.
```

---

### Phase 29 (Performance-Tuning, ~0,5–1 Tag): 10M-Zeilen-Fast-Import (LF/CRLF-Routing, Eco-Polars-Streaming & C-Fallback)

* **Motivation & Ausgangslage:**
  * Benchmarks mit einer realen 10-Mio-Zeilen-CSV (~840 MB, UTF-8, LF) haben gezeigt:
    * `sniff_csv()` erkennt korrekt `line_terminator="\n"` bzw. `"\r\n"`, damit der Export das originale Zeilenende beibehält.
    * `_can_use_polars_fast_import()` in `src/csv_editor/engine/importer.py` lehnt jedoch aktuell alles mit `cfg.line_terminator != "auto"` ab, und Gang-2 routet `line_terminator != "auto"` direkt in die reine Python-Zeichen-für-Zeichen-State-Machine (`iter_csv_rows_explicit_eol`).
    * Ergebnis: **167 s** statt **~1,0 s** (Faktor ~170× verschenkt), und im **Eco-Modus** ist Polars Gang-1 zusätzlich pauschal deaktiviert.
  * Im Import-Assistenten existieren bereits die 4 Zeilenende-Optionen (`CRLF (\r\n)`, `LF (\n)`, `CR (\r)` und `auto` = jedes Zeilenende beendet eine Zeile, außer `\r\n` als Paar, analog zu LibreOffice). Die UI-Bezeichnung und das Engine-Routing sollen so geschärft werden, dass Standard-Dateien (`\r\n`, `\n`) immer den schnellsten Pfad nutzen und der langsame Sonderfall nur dann greift, wenn er wirklich benötigt wird.

* **Lösungsdesign & Teilpakete:**
  1. **Klare Zeilenende-Semantik im Import-Assistenten & Gang-1-Freigabe (`importer.py`, `import_wizard.py`, `locales/*.json`):**
     * **UI-Bezeichnungen klären:**
       * `CRLF (\r\n)` — Windows / Excel
       * `LF (\n)` — Linux / macOS
       * `CR (\r)` — Classic Mac
       * `Alle Zeilenenden` (`"auto"`) — jedes Zeilenende (`\r\n` als Paar, `\n`, `\r`) beendet eine Zeile (wie LibreOffice, für gemischte Dateien aus verschiedenen Quellen).
     * **`_can_use_polars_fast_import()` erweitern:**
       * Zulassen für `cfg.line_terminator in ("auto", "\n", "\r\n")` (Polars behandelt `\n` und `\r\n` nativ in Rust).
       * Schneller 64-KB-Prefix-Guard bleibt erhalten: lehnt NUL-Bytes, loses `\r` (Classic Mac CR) sowie ungültiges UTF-8 ab. Bei explizitem `"\r\n"` zusätzlich prüfen, ob außerhalb von Quotes ein einzelnes `\n` ohne `\r` vorkommt — nur in diesem extremen Sonderfall wird auf den strikten EOL-Parser zurückgefallen.
       * Ergebnis: Standard-UTF-8-Dateien mit LF oder CRLF laden im Auto-/Turbo-Modus in **~1 s** für 10M Zeilen.
  2. **Eco-Modus mit Polars-Streaming (`low_memory=True` + sofortiger LZ4-Spill):**
     * In `importer.py` den pauschalen Ausschluss `if memory_mode == "eco": return False` durch einen speicherschonenden Polars-Streaming-Pfad (`pl.scan_csv(..., low_memory=True)` + `collect_batches(chunk_size=65_536, lazy=True)`) ersetzen.
     * Da `TempStore` im Eco-Modus jeden 65k-Batch sofort LZ4-komprimiert auf Disk spillt, bleibt RSS strikt unter dem harten Limit (`< 750 MB`), während der Import um mehr als das 10–30-fache beschleunigt wird.
     * Automatisches Fallback auf Gang-2 bei `PolarsError` oder knappem freiem RAM bleibt unverändert erhalten.
  3. **Gang-2-Beschleunigung (C-`csv.reader` statt Python-Zeichen-Loop):**
     * Im Gang-2-Fallback (z. B. für CP1252 / Latin-1 / kaputtes UTF-8 mit `\ufffd`) für `cfg.line_terminator in ("auto", "\n", "\r\n")` — sofern kein loses `\r` bzw. kein striktes ungequotetes `\n`-in-CRLF vorliegt — den schnellen C-implementierten `csv.reader` statt der reinen Python-State-Machine `iter_csv_rows_explicit_eol` nutzen.
     * `iter_csv_rows_explicit_eol` bleibt exklusiv für echte Sonderfälle (Classic Mac `\r`, gemischte Dateien mit losem `\r`, oder striktes `\r\n` mit ungequotetem `\n` innerhalb von Zellen).

* **Akzeptanzkriterien:**
  1. Keine Änderungen an öffentlichen Signaturen in `types.py` oder `csv_engine.py`; alle bestehenden Sniffer-, Importer- und Jagged-Row-Tests bleiben 100 % grün.
  2. Standard-UTF-8-CSVs mit `line_terminator="\n"` oder `"\r\n"` (wie vom Sniffer geliefert) nutzen Gang-1 Polars Turbo (`"Datei geöffnet (Turbo): ..."`).
  3. Sonderfälle (Classic Mac `\r`, gemischte EOLs mit losem `\r`, striktes `\r\n` mit eingebettetem ungequotetem `\n`, CP1252/Latin-1, kaputte Quotes) werden exakt und verlustfrei über C-`csv.reader` bzw. `iter_csv_rows_explicit_eol` eingelesen.
  4. Eco-Modus mit Polars-Streaming hält beim 1M-Zeilen-Test das `< 750 MB`-RSS-Limit ein und ist signifikant schneller als bisher.
  5. Alle bestehenden und neuen `pytest`-Tests sowie `ruff check .` laufen vollständig grün.

#### Copy-Paste-Prompt für Phase 29 (10M-Zeilen-Fast-Import & Eco-Streaming)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 29: „10M-Zeilen-Fast-Import“) sowie `src/csv_editor/engine/importer.py`, `src/csv_editor/engine/sniffer.py` und `src/csv_editor/ui/dialogs/import_wizard.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um!

Aufgabe – Implementiere Phase 29 (Fast-Import EOL-Routing, Eco-Polars-Streaming & C-Fallback):

1. Import-Assistent UI-Klarstellung (`locales/de.json`, `locales/en.json`):
   - Schärfe die Bezeichnung der `"auto"`-Zeilenende-Option zu „Alle Zeilenenden (LibreOffice-Modus)“ / „Any line ending (LibreOffice mode)“ (jedes `\r\n` als Paar, `\n` oder `\r` beendet eine Zeile) und halte `CRLF (\r\n)`, `LF (\n)` und `CR (\r)` klar abgegrenzt.

2. Gang-1 Polars Fast-Import für `\n`, `\r\n` und `"auto"` + Eco-Streaming (`src/csv_editor/engine/importer.py`):
   - Erlaube `_can_use_polars_fast_import()` für `cfg.line_terminator in ("auto", "\n", "\r\n")` (bei explizitem `"\r\n"` inkl. schnellem 64-KB-Prefix-Check auf einsame ungequotete `\n`).
   - Aktiviere Polars Gang-1 auch für `memory_mode == "eco"` mit `low_memory=True` in `pl.scan_csv(...)` (sofortiges LZ4-Disk-Spilling durch `TempStore`), verifiziert gegen das `< 750 MB`-RSS-Limit in `tests/test_memory_and_scale.py`.

3. Gang-2 C-`csv.reader`-Fast-Path (`src/csv_editor/engine/importer.py`):
   - Nutze im Gang-2-Fallback (z. B. CP1252 / fehlerhaftes UTF-8) den C-`csv.reader` auch für `"\n"` und `"\r\n"`, sofern kein strikter Sonderfall (loses `\r` oder ungequotetes `\n` in CRLF) vorliegt; verwende `iter_csv_rows_explicit_eol` nur noch für echte Sonderfälle.

4. Schreibe Tests für alle EOL-Pfade (LF/CRLF -> Gang-1 Turbo, striktes CRLF mit ungequotetem `\n` -> Fallback, Classic Mac `\r` -> Fallback, CP1252 LF/CRLF -> C-`csv.reader`, Eco-Modus RSS-Check) und führe `pytest` sowie `ruff check .` aus, bis alles grün ist.
```

---

### Phase 30 (Debugging- & Qualitätsrunde, ~1–2 Tage): Formeln wie in LibreOffice Calc (Audit, Bugfixes & Parität Engine/UI)

* **Motivation & Ausgangslage:**
  * Die Formel-Engine (`src/csv_editor/engine/formulas.py`), die Formelleiste (`src/csv_editor/ui/formula_bar.py`) und das Grid-Editing/Auto-Fill (`src/csv_editor/ui/table_view.py`, `src/csv_editor/engine/csv_engine.py`) unterstützen bereits Calc-Formeln (`=A2*B2`, `WENN`/`IF`, `SUMME`/`SUM`, Auto-Fill-Vektorisierung via `FormulaCompiler`), enthalten aber erfahrungsgemäß subtile Abweichungen gegenüber dem echten Verhalten von **LibreOffice Calc**.
  * Bevor weitere Dateiformate hinzukommen, soll eine dedizierte Debugging- und Härtungsrunde alle Formel-Edge-Cases in Parser, Auswertung, Auto-Fill-Vektorisierung und UI-Bedienung systematisch aufdecken und beheben.

* **Lösungsdesign & Prüf-/Arbeitspakete:**
  1. **Parser-, Syntax- & Funktions-Audit (`src/csv_editor/engine/formulas.py`):**
     * **Argumenttrenner vs. deutsches Dezimalkomma:** Präzise Tokenisierung statt naivem Regex (String-Literale wie `"1,2"` unangetastet lassen; `RUNDEN(1,5; 2)` vs. `ROUND(A2, 2)` eindeutig trennen; verschachtelte Funktionsaufrufe und negative Zahlen `-A2`, `-(A2+B2)` korrekt parsen).
     * **Calc-Funktionssemantik prüfen & trennen:**
       * `ERSETZEN` / `REPLACE(text; pos; anzahl; neu)` (positionsbasiert, 1-indiziert) sauber von `WECHSELN` / `SUBSTITUTE(text; alt; neu; [auftreten])` (suchtextbasiert) trennen.
       * `TEIL`/`MID`, `LINKS`/`LEFT`, `RECHTS`/`RIGHT`, `LÄNGE`/`LEN`, `GLÄTTEN`/`TRIM`, `VERKETTEN`/`CONCAT`, `&`-Operator, `WENN`/`IF` (inkl. 2-Argument-Form `=WENN(Bedingung; Wert)`), `UND`/`AND`, `ODER`/`OR`, `NICHT`/`NOT`, `SUMME`/`SUM`, `MITTELWERT`/`AVERAGE`, `ANZAHL`/`COUNT`, `MIN`, `MAX`, `RUNDEN`/`ROUND` (kaufmännisches Runden wie Calc statt Python Banker’s Rounding!), `ABS`, `WENNFEHLER`/`IFERROR` prüfen und fehlende Standard-Verhaltensweisen nachziehen.
     * **Typ- & Leerzellen-Semantik (wie LibreOffice Calc):**
       * Numerische Strings (inkl. deutschem Dezimalkomma `1.234,56` bzw. Textspalten aus „Alles als Text laden“), leere Zellen (`None` / `""` -> `0` in Arithmetik, `""` bei `&`), Division durch `0` (`#DIV/0!`), ungültige Werte (`#VALUE!`), ungültige Bezüge (`#REF!`) und unbekannte Funktionsnamen (`#NAME?`) konsistent behandeln statt stillem Fehlverhalten oder Absturz.
  2. **100-%-Parität zwischen Einzelzell-Auswertung, Auto-Fill-Shifting & Polars-Vektorisierung (`formulas.py`, `csv_engine.py`):**
     * Abgleich von `evaluate_calc_formula()` (Einzelzelle/Bereich) und `FormulaCompiler` (vektorisiertes Polars-Auto-Fill über 1M–10M Zeilen): Beide Pfade müssen für dieselbe Formel **exakt identische Ergebnisse** liefern (inkl. Null-Handling, Rundung, String-Verkettung und Vergleichsoperatoren `=`, `<>`, `<`, `<=`, `>`, `>=`).
     * Überprüfung von **Zellbezügen & Shifting** (`A1`, `$A1`, `A$1`, `$A$1`, Spalten > `Z` wie `AA1`, Bereiche `B2:B100`, Spaltenbereiche `B:B`, Querbezüge auf andere Zeilen wie `=A1+B2` beim Auto-Fill nach unten/oben/rechts/links).
     * Korrektes Verhalten bei **aktiven Filtern, Sortierungen, Overlay-Edits, Phantomzeilen/-spalten** und **Undo/Redo** (gespeicherter Formeltext in `get_cell_formula()` bleibt nach Undo/Redo und beim erneuten Bearbeiten erhalten).
  3. **Calc-Bedienkomfort in Formelleiste & Grid (`formula_bar.py`, `table_view.py`, `main_window.py`):**
     * Bearbeiten einer Formel direkt in der Zelle **und** in der Formelleiste konsistent halten (Anzeige der gespeicherten Formel bei Zellauswahl, `Esc` verwirft Änderung sauber, `Enter`/`Tab` bestätigt).
     * Verständliche Fehleranzeige / Statushinweis bei fehlerhafter Formel-Syntax statt stummem Verwerfen.
     * i18n-Schlüssel (`locales/de.json`, `locales/en.json`) für neue oder geschärfte Formel-Fehlermeldungen synchron halten.

* **Akzeptanzkriterien:**
  1. Keine Änderungen an bestehenden öffentlichen Signaturen in `types.py` oder `csv_engine.py`; `engine/` bleibt `PySide6`-frei, `ui/` bleibt `pyarrow`-frei.
  2. Alle identifizierten Parser-, Funktions- und Rundungsfehler (inkl. `REPLACE` vs. `SUBSTITUTE`, deutschem Dezimalkomma vs. Argumenttrenner, Strings mit Kommas, Calc-Fehlermeldungen, kaufmännischem `ROUND`) sind behoben.
  3. Automatisierte Paritäts-Tests beweisen identische Ergebnisse zwischen Einzelzell-Auswertung (`evaluate_calc_formula`) und vektorisiertem Auto-Fill (`FormulaCompiler`) über alle unterstützten Calc-Funktionen und Operatoren hinweg (inkl. gefilterter/sortierter Ansichten und Undo/Redo).
  4. `pytest` (inkl. erweiterter Formel- & UI-Tests in `tests/test_formulas_and_python.py`) sowie `ruff check .` laufen vollständig grün.

#### Copy-Paste-Prompt für Phase 30 (Debugging-Runde: Formeln wie in LibreOffice)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 30: „Debugging- & Qualitätsrunde: Formeln wie in LibreOffice Calc“) sowie `src/csv_editor/engine/formulas.py`, `src/csv_editor/engine/csv_engine.py` (Formel-/Auto-Fill-Pfade), `src/csv_editor/ui/formula_bar.py`, `src/csv_editor/ui/table_view.py` und `tests/test_formulas_and_python.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um! Halte `src/csv_editor/engine/` komplett frei von `PySide6` und `src/csv_editor/ui/` komplett frei von `pyarrow`.

Aufgabe – Führe Phase 30 (Debugging-Runde mit Fokus „Formeln wie in LibreOffice Calc“) durch:

1. Systematisches Audit & Bugfixing in `src/csv_editor/engine/formulas.py`:
   - Prüfe und korrigiere Tokenisierung/Parsing (String-Literale mit Kommas/Semikolons/Zellnamen, deutsches Dezimalkomma vs. `,`/`;` Argumenttrenner, unäres Minus, verschachtelte Klammern, `<>`-Operator).
   - Trenne `ERSETZEN`/`REPLACE` (positionsbasiert, 1-indiziert) sauber von `WECHSELN`/`SUBSTITUTE` (suchtextbasiert); prüfe kaufmännisches `RUNDEN`/`ROUND`, `WENN`/`IF` (auch 2-arg), `WENNFEHLER`/`IFERROR`, `TEIL`/`MID`, `LINKS`/`LEFT`, `RECHTS`/`RIGHT`, `GLÄTTEN`/`TRIM`, `VERKETTEN`/`CONCAT`/`&`, Aggregate (`SUMME`, `MITTELWERT`, `ANZAHL`, `MIN`, `MAX`), Leerzellen- und Text-zu-Zahl-Semantik sowie saubere Calc-Fehlerwerte (`#DIV/0!`, `#VALUE!`, `#REF!`, `#NAME?`).
   - Stelle strikte Ergebnis-Parität zwischen Einzelzell-Auswertung (`evaluate_calc_formula`) und vektorisiertem Polars-Auto-Fill (`FormulaCompiler`) her — inkl. `$A$1`/`$A1`/`A$1`/`A1`-Shifting, Spalten `AA+`, Filtern, Sortierung und Undo/Redo.

2. UI-Formel-Workflow prüfen & härten (`formula_bar.py`, `table_view.py`, `main_window.py`):
   - Verifiziere Bearbeiten in Zelle & Formelleiste, `Esc`-Abbruch, Anzeige gespeicherter Formeln, Auto-Fill-Doppelklick/Ziehen sowie klare Fehler-Rückmeldungen (DE + EN in `locales/de.json` und `locales/en.json`).

3. Ergänze umfassende Regressions-, Paritäts- und `pytest-qt`-Tests in `tests/test_formulas_and_python.py` und führe `pytest` sowie `ruff check .` aus, bis alles grün ist.
```

---

### Phase 31 (Qualität, Messbarkeit & Sicherheit, ~0,5–1 Tag): Benchmark-Suite (1M / 5M / 10M Zeilen) & Rezept-/Python-Sicherheit

* **Motivation & Ausgangslage:**
  * Vor den tiefen Engine-Optimierungen (Phase 32) braucht das Projekt eine reproduzierbare Baseline-Messung über **Zeit, Durchsatz (MB/s), Peak-RSS und Temp-Disk-Nutzung** bei 1M, 5M und 10M Zeilen – sowohl mit kurzen Zahlen/Strings als auch mit längeren Textspalten.
  * Gleichzeitig nutzt der Python-Ausdrucksmodus in `src/csv_editor/engine/formulas.py` (`_eval_python_batch`) derzeit die vollen Python-`__builtins__` (inkl. `__import__`, `open`, `exec`). Bei lokal selbst eingetippten Ausdrücken ist das bewusst mächtig, aber bei importierten bzw. geteilten `.csvrecipe.json`-Dateien stellt es ein reales Sicherheitsrisiko (beliebige Code-Ausführung beim Öffnen/Anwenden fremder Rezepte) dar.

* **Lösungsdesign & Teilpakete:**
  1. **Strukturierte Benchmark-Suite (`tools/benchmark_suite.py`):**
     * Reproduzierbares CLI-Skript (z. B. `python tools/benchmark_suite.py --rows 1000000 --profile eco` / `--rows 10000000 --profile auto`, plus Schnellmodus `--quick` für CI/Entwicklung), das über `tools/generate_torture_csv.py` (oder einen deterministischen Generator mit kurzen & langen Textspalten) testet und misst:
       * **Echter Peak-RSS durch kontinuierliches Sampling:** Ein leichtgewichtiger Hintergrund-Sampler-Thread (z. B. 25-ms-Intervall via `psutil`) misst den tatsächlichen Spitzen-RSS **während** jeder laufenden Operation (nicht erst nach `gc.collect()` am Ende). Derselbe Peak-RSS-Sampler wird auch in `tests/test_memory_and_scale.py` eingesetzt, damit kurzzeitige Multi-GB-Spitzen nicht mehr unentdeckt bleiben.
       * **Import** (Dauer, MB/s, Peak-RSS, Temp-Disk-Bytes)
       * **Scrollen / Viewport-Fetch** (Page-Fetch-Latenz p50/p95, Cache-Hitrate)
       * **Filtern** (Zeit, Peak-RSS)
       * **Sortieren** (Single- & Multi-Column inkl. langer Textspalten: Zeit, Peak-RSS, Temp-Disk)
       * **Deduplizieren** (Zeit, Peak-RSS)
       * **Text-in-Spalten** (Zeit, Peak-RSS)
       * **Auto-Fill / Formel-Spalte** (Zeit, Peak-RSS)
       * **Export** (Dauer, MB/s, Peak-RSS)
     * Gibt eine kompakte Markdown-Tabelle aus und speichert optional einen maschinenlesbaren JSON-Report (inkl. Vergleichs-Modus `--compare baseline.json current.json`), damit der Vorher/Nachher-Gewinn von Phase 32 objektiv dokumentierbar ist.
  2. **Rezept- & Python-Ausdrucks-Sicherheit (`formulas.py`, `recipe.py`, `main.py`, `recipe_panel.py`, `main_window.py`, `locales/*.json`):**
     * **Eingeschränkte Standard-Builtins im Python-Modus (`formulas.py`):** Standardmäßig eine kuratierte, sichere Builtin-Whitelist (`abs`, `all`, `any`, `bool`, `dict`, `enumerate`, `float`, `int`, `len`, `list`, `max`, `min`, `pow`, `range`, `round`, `set`, `sorted`, `str`, `sum`, `tuple`, `zip`, plus `math`, `re`, `datetime`) — **ohne** `__import__`, `open`, `eval`, `exec`, `compile`, `getattr`/`setattr`/`delattr`, `globals`/`locals`. *(Wichtig: klar kommunizieren, dass Python-`eval` keine kryptografisch harte VM-Sandbox ist, sondern eine praxisnahe Sicherheits-Härtung plus explizite Vertrauensabfrage!)*
     * **Rezept-Prüfung (`Recipe.contains_code_steps()`):** Erkennt zuverlässig alle Rezept-Schritte mit ausführbaren Ausdrücken (`mode in ("python", "polars")` in `apply_expression_column` o. ä.) und listet die exakten Ausdruckstexte auf.
     * **GUI-Warnung vor Ausführung (`recipe_panel.py`, `main_window.py`):** Beim Laden/Ausführen einer `.csvrecipe.json` mit `python`-/`polars`-Ausdrücken erscheint ein klarer Bestätigungsdialog (DE + EN), der jeden enthaltenen Ausdruck im Klartext anzeigt und vor nicht vertrauenswürdigen Quellen warnt (Ausführung nur nach expliziter Zustimmung).
     * **Headless-CLI (`csv-editor run` in `main.py`):** Rezepte mit `python`-/`polars`-Ausdrücken erfordern ein explizites Opt-in-Flag `--allow-code` (bzw. brechen sonst mit klarem Hinweis und Exit-Code != 0 ab), damit automatisierte Pipelines niemals unbemerkt fremden Code ausführen.

* **Akzeptanzkriterien:**
  1. `tools/benchmark_suite.py` läuft headless durch, misst alle 8 Kernoperationen (Zeit, MB/s, **echter kontinuierlich gesampelter Peak-RSS**, Temp-Disk) und unterstützt JSON-Export sowie `--compare`; `tests/test_memory_and_scale.py` prüft ebenfalls echten Peak-RSS während der Operationen statt nur nach `gc.collect()`.
  2. `_eval_python_batch` blockiert gefährliche Builtins (`__import__`, `open`, `exec`, `eval`) standardmäßig, während legitime Daten-Ausdrücke (`val.strip()`, `round(A * 1.19, 2)`, `re.sub(...)`, `math.floor(...)`, `datetime...`) unverändert funktionieren.
  3. GUI und Headless-CLI (`csv-editor run`) erkennen Code-haltige `.csvrecipe.json`-Rezepte zuverlässig und erfordern explizite Zustimmung bzw. `--allow-code`; reine Calc-/Filter-/Sortier-/Text-Rezepte laufen ohne Reibung weiter.
  4. Bestehende öffentliche Signaturen in `types.py` und `csv_engine.py` bleiben unverändert (`engine/` `PySide6`-frei, `ui/` `pyarrow`-frei); `locales/de.json` und `locales/en.json` sind 1:1 synchron; `pytest` und `ruff check .` laufen grün.

#### Copy-Paste-Prompt für Phase 31 (Benchmark-Suite & Rezept-/Python-Sicherheit)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 31: „Benchmark-Suite & Rezept-/Python-Sicherheit“) sowie `src/csv_editor/engine/formulas.py`, `src/csv_editor/engine/recipe.py`, `src/csv_editor/main.py`, `src/csv_editor/ui/dialogs/recipe_panel.py` und `tools/generate_torture_csv.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um (ergänze nur optionale Parameter mit Default-Werten)! Halte `src/csv_editor/engine/` komplett frei von `PySide6` und `src/csv_editor/ui/` komplett frei von `pyarrow`.

Aufgabe – Implementiere Phase 31 (Benchmark-Suite + Rezept-/Python-Sicherheit):

1. Benchmark-Suite (`tools/benchmark_suite.py` & `tests/test_memory_and_scale.py`):
   - Implementiere ein reproduzierbares Benchmark-Skript mit `--rows`, `--profile` (`eco`/`auto`/`turbo`), `--quick`, `--json-out` und `--compare`, inkl. 25-ms-Hintergrund-Peak-RSS-Sampler, das Import, Scroll-Page-Fetch, Filter, Multi-Column-Sort (inkl. langer Textspalten), Dedup, Text-in-Spalten, Auto-Fill/Formel und Export samt Zeit, MB/s, echtem Peak-RSS und Temp-Disk misst und als Markdown/JSON ausgibt.
   - Rüste `tests/test_memory_and_scale.py` ebenfalls auf den kontinuierlichen Peak-RSS-Sampler um (Messung während der Operationen statt erst nach `gc.collect()`).

2. Python-/Rezept-Sicherheit (`formulas.py`, `recipe.py`, `main.py`, `recipe_panel.py`, `main_window.py`, `locales/*.json`):
   - Schränke `safe_globals["__builtins__"]` in `_eval_python_batch` auf eine sichere Whitelist ein (kein `__import__`, `open`, `eval`, `exec`, `compile`).
   - Ergänze `Recipe.code_steps()` / `contains_code_steps()` für Schritte mit `python`-/`polars`-Code.
   - Zeige in der GUI vor der Ausführung eines Rezepts mit Code-Schritten einen deutlichen Warn-Dialog (DE + EN) inkl. Vorschau aller enthaltenen Ausdrücke; verlange in `csv-editor run` ein explizites `--allow-code`-Flag für Code-haltige Rezepte (reine Nicht-Code-Rezepte laufen ohne Flag).

3. Schreibe umfassende Tests (blockierte Builtins, erlaubte Daten-Ausdrücke, GUI-Warn-Dialog, CLI `--allow-code`, Benchmark-Smoke-Test) und führe `pytest` sowie `ruff check .` aus, bis alles grün ist.
```

---

### Phase 32 (Kern-Performance & echtes Out-of-Core, ~1,5–2 Tage): Zero-Copy Arrow/Polars-Batch-Reader, Polars-2.2-Out-of-Core-Sortierung/-Dedup & dynamisches RAM-Budget

* **Motivation & Ausgangslage:**
  * **Engpass A – Unnötige Arrow → Python-Liste → Polars-Roundtrips:** Interne Engine-Operationen in `src/csv_editor/engine/operations.py` und `formulas.py` nutzen aktuell `read_columns_for_physical_ids()` aus `exporter.py`, das für die UI reine Python-Listen erzeugt, und wandeln diese Listen per `_make_polars_series()` direkt wieder in Polars-Series um. Bei 10M Zeilen verursacht das unnötig hohe CPU-Zeit und GC-Druck.
  * **Engpass B – In-Memory-Key-Sammlung bei Sortierung & Dedup:** `apply_filters_and_sort_op()` und `deduplicate_op()` in `src/csv_editor/engine/operations.py` sammeln aktuell sämtliche Sortier-/Dedup-Schlüssel in `key_frames: list[pl.DataFrame]` und führen `pl.concat(...)` + `.sort()`/`.unique()` komplett im Arbeitsspeicher aus. Bei 10M Zeilen mit mehreren längeren Textspalten kann das knappe 8-GB-Rechner ins Swap-Thrashing / OOM treiben.
  * **Pragmatische Nutzung von Polars 2.2 (bereits in `uv.lock` installiert!):** Polars 2.2 bringt natives **Streaming-by-Default** und **Out-of-Core (Spill-to-Disk)** für `LazyFrame.sort()` und `.unique()` direkt in multithreaded Rust mit. Statt einen komplexen eigenen Python-k-Way-Merge-Sort von Grund auf zu pflegen, delegieren wir den Out-of-Core-Pfad an Polars 2.2 (`pl.scan_ipc(..., memory_map=False)`), bewahren aber den **RAM-First-Fast-Path** für kleine/mittlere Sortierungen innerhalb des Budgets.
  * **Dynamisches RAM-Budget statt starrem 750-MB-Dogma + Linux-`tmpfs`-Schutz:** Das Speicherbudget richtet sich nach dem aktuell **verfügbaren** RAM (`psutil.virtual_memory().available` abzüglich mindestens `512 MB` OS-Reserve – niemals `%` vom *Gesamt*-RAM!). Auf Linux weicht `TempStore` / `POLARS_TEMP_DIR` automatisch von `/tmp` auf echte Disk (`/var/tmp` bzw. `~/.cache/ArpoGrid/tmp`) aus, falls `/tmp` als RAM-basiertes `tmpfs` gemountet ist.
  * **Bewusste Architektur-Entscheidung gegen ein voreiliges eigenes Rust-Crate (`PyO3`/`Maturin`):** Da Polars 2.2 (Rust) und PyArrow (C++) bereits die Hauptlast tragen, wird ein eigenes `rust_core`-Modul bewusst **nicht** prophylaktisch gebaut, sondern höchstens dann erwogen, wenn Benchmarks *nach* Phase 32 noch einen messbaren Python-Hotspot nachweisen.

* **Lösungsdesign & Teilpakete:**
  1. **Zero-Copy Arrow/Polars-Batch-Reader für die Engine (`exporter.py` / `operations.py` / `formulas.py`):**
     * Neue interne Engine-Funktion `read_columns_as_polars_frame(columns, physical_row_ids, temp_store, overlay=...) -> pl.DataFrame` (oder PyArrow-`RecordBatch` -> `pl.from_arrow(...)`).
     * Bei **zusammenhängenden (kontiguierlichen) Physical-ID-Bereichen ohne Overlay-Treffer** erfolgt Zero-Copy-Slicing direkt aus dem `pa.RecordBatch` aus `TempStore` → `pl.from_arrow(...)` (0 Python-Objekte pro Zelle!).
     * Bei gestreuten IDs nutzt der Reader `pa.compute.take(...)` bzw. vektorisiertes Arrow-Indexing; sparse `EditOverlay`-Edits und eingefügte Zeilen (`INSERTED_ROW_BIT`) werden nur für die tatsächlich betroffenen Positionen eingemischt.
     * **Wichtige Abgrenzung gemäß `AGENTS.md`:** `CsvEngine.fetch_page()` (UI-Grenze) liefert weiterhin strikt reine Python-Listen (niemals lebende PyArrow-Buffer bis in die UI!). Nur Engine-interne Bulk-Operationen (Filter, Sort, Dedup, Find/Replace, Text-Ops, vektorisierte Formeln) wechseln auf den Arrow/Polars-Pfad.
  2. **Dynamisches `available`-RAM-Budget, Linux-`tmpfs`-Schutz & `pyproject.toml` (`temp_store.py`, `pyproject.toml`):**
     * Untergrenze in `pyproject.toml` auf `polars>=2.2.0,<3` anheben (entspricht bereits `uv.lock`).
     * `compute_cache_budget_bytes()` mit expliziter OS-Sicherheitsreserve (z. B. `max(128 MB, min(avail * faktor, avail - 512 MB))`: `"eco"` konservativ ~35 % / Cap ~512 MB, `"auto"` ~55–65 % available, `"turbo"` ~75–80 % available).
     * **Linux-`tmpfs`-Erkennung:** Wenn das Standard-Temp-Verzeichnis unter Linux auf einem `tmpfs` (RAM-Disk) liegt, wählt `TempStore` automatisch ein echtes Disk-Verzeichnis (`$XDG_CACHE_HOME/ArpoGrid/tmp` / `/var/tmp`).
     * Konfiguriert `POLARS_TEMP_DIR` auf das `TempStore`-Session-Verzeichnis (sowie `POLARS_OOC_MEMORY_BUDGET_MB` dynamisch abgeleitet vom Profil/Budget, sofern von Polars 2.2 ausgewertet).
  3. **Hybride Out-of-Core Sortierung & Deduplizierung via Polars 2.2 (`operations.py`):**
     * **RAM-First Fast-Path (innerhalb Budget):** Solange die geschätzten Key-Bytes im aktiven Budget liegen, bleiben kleine/mittlere Sortierungen und Dedups komplett im RAM (`0 Bytes Disk-I/O` auf Amazon WorkSpaces!).
     * **Polars-2.2-Out-of-Core-Pfad (bei Budget-Überlauf oder forciertem Schwellenwert):**
       1. Streamt die gefilterten Key-Batches (`__row_id__` + Sortier-/Dedup-Spalten, inkl. normalisiertem Schema & Datums-/Overlay-Aufbereitung) direkt in eine temporäre Arrow-IPC-Datei über `TempStore` (kein Akkumulieren aller Batches im RAM!).
       2. Führt Sortierung bzw. Deduplizierung über **`pl.scan_ipc(keys_path, memory_map=False)`** (zwingend `memory_map=False` gegen Windows `[WinError 32]`!) + `.sort(..., maintain_order=True)` bzw. `.unique(subset=..., keep=..., maintain_order=True)` + `.select("__row_id__").collect_batches(chunk_size=65_536, lazy=True)` aus und streamt das Ergebnis direkt in `view_row_ids_XXXX.arrow` / `base_row_ids_XXXX.arrow`.
       3. Verifiziert per Benchmark/Test, ob Polars 2.2 das Budget auf speicherknappen Profilen zuverlässig einhält; nur falls eine Polars-2.2-Grenze im Test nicht ausreicht, greift ein schlanker Run-Merge-Fallback über `TempStore`.
       4. Temporäre Key-IPC-Dateien werden nach Abschluss (und bei `CancelToken`-Abbruch!) sofort deterministisch über `TempStore` aufgeräumt.
  4. **Locking-Audit (`csv_engine.py`) & nicht-blockierendes `EditRole` (`table_model.py`):**
     * Langlaufende Schreib-/Materialisierungs-Operationen in `CsvEngine` (u. a. `paste_tsv_block`, Auto-Fill, Zeilen-/Spalten-Materialisierung) berechnen neue Sidecars/Row-IDs außerhalb von `self._lock` auf einer eingefrorenen Snapshot-Referenz und halten `self._lock` ausschließlich für den kurzen atomaren State-/Undo-Commit (echtes Copy-on-Write).
     * `VirtualCsvTableModel.data()` löst auch für `EditRole` keinen blockierenden synchronen Disk-/Lock-Zugriff mehr auf dem Main-Thread aus (Werte und ggf. Formeltext werden aus dem `PageCache` bzw. einem schlanken UI-Snapshot/Cache bedient).
  5. **Vorher/Nachher-Benchmark-Nachweis:**
     * Vergleichslauf mit `tools/benchmark_suite.py` (Phase 31) für 1M–10M Zeilen (inkl. mehrerer langer Textspalten im `"eco"`- und `"auto"`-Modus) zur Verifikation von stabilem, sicherem Peak-RSS (inkl. OS-Reserve) und messbarem Speedup.

* **Akzeptanzkriterien:**
  1. `read_columns_as_polars_frame()` arbeitet im kontiguierlichen Standardfall ohne Python-Listen-Roundtrip; `fetch_page()` gibt weiterhin ausschließlich reine Python-Listen an die UI zurück.
  2. Multi-Column-Sortierung und Deduplizierung wechseln bei Überschreiten des dynamischen Budgets nahtlos auf den Polars-2.2-Out-of-Core-Pfad (`pl.scan_ipc(..., memory_map=False)`), bleiben im `"eco"`-Modus sicher und speicherschonend (verifiziert per kontinuierlichem `psutil`-Peak-RSS-Sampler und kleinem erzwingbarem Schwellenwert-Test) und hinterlassen unter Windows keinerlei `[WinError 32]`-Locks oder Temp-Reste.
  3. Der Out-of-Core-Pfad liefert **bitgenau identische Ergebnisse** (inkl. `descending`, `nulls_last`, Leerstrings, Datums-Sortierung, Overlay-Edits, `maintain_order=True`, `keep="first"`/`"last"`) wie der RAM-First-Fast-Path; `CancelToken` räumt temporäre Dateien sauber auf.
  4. `compute_cache_budget_bytes()` respektiert die OS-Sicherheitsreserve am *verfügbaren* RAM, und unter Linux erkennt `TempStore` ein `tmpfs` auf `/tmp` und weicht auf echte Disk aus.
  5. `self._lock` wird bei schweren Engine-Operationen nicht über die gesamte Laufzeit gehalten; `VirtualCsvTableModel.data()` führt weder für `DisplayRole` noch für `EditRole` blockierendes Disk-I/O auf dem Main-Thread aus; keine Änderungen an öffentlichen Signaturen in `types.py` oder `csv_engine.py`; `pytest` und `ruff check .` laufen grün.

#### Copy-Paste-Prompt für Phase 32 (Zero-Copy Arrow/Polars-Reader, Polars-2.2-Out-of-Core & dynamisches RAM-Budget)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 32: „Zero-Copy Arrow/Polars-Batch-Reader, Polars-2.2-Out-of-Core-Sortierung/-Dedup & dynamisches RAM-Budget“) sowie `pyproject.toml`, `src/csv_editor/engine/exporter.py`, `src/csv_editor/engine/operations.py`, `src/csv_editor/engine/formulas.py`, `src/csv_editor/engine/temp_store.py`, `src/csv_editor/engine/csv_engine.py`, `src/csv_editor/ui/table_model.py` und `tools/benchmark_suite.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um! Alle temporären Dateien MÜSSEN über `TempStore` verwaltet werden; nutze bei `pl.scan_ipc(...)` zwingend `memory_map=False` (Windows `[WinError 32]`-Schutz!). `fetch_page()` gibt weiterhin ausschließlich reine Python-Listen an die UI zurück.

Aufgabe – Implementiere Phase 32 (Zero-Copy Engine-Batch-Reader, Polars-2.2-Out-of-Core Sort/Dedup, dynamisches RAM-Budget & Lock-/EditRole-Entschärfung):

1. Zero-Copy Arrow/Polars-Reader (`exporter.py`, `operations.py`, `formulas.py`):
   - Implementiere `read_columns_as_polars_frame(...)` direkt auf PyArrow-`RecordBatch` / `pa.compute.take` + `pl.from_arrow(...)` inkl. exaktem Handling von sparse `EditOverlay` und `INSERTED_ROW_BIT`-Zeilen.
   - Stelle Engine-interne Bulk-Operationen (Filter, Sort, Dedup, Find/Replace, Text-Ops, vektorisierte Formeln) von Python-Listen-Roundtrips auf `read_columns_as_polars_frame(...)` um.

2. Dynamisches `available`-RAM-Budget & Linux-`tmpfs`-Schutz (`pyproject.toml`, `temp_store.py`):
   - Hebe `polars>=2.2.0,<3` in `pyproject.toml` an.
   - Schärfe `compute_cache_budget_bytes()` auf `available` RAM abzüglich OS-Sicherheitsreserve (`>= 512 MB` frei lassen) für `"eco"`, `"auto"` und `"turbo"`.
   - Erkenne unter Linux ein RAM-basiertes `tmpfs` auf `/tmp` und weiche für `TempStore` und `POLARS_TEMP_DIR` auf echte Disk (`/var/tmp` / `~/.cache/ArpoGrid/tmp`) aus.

3. Hybride Out-of-Core Sortierung & Dedup via Polars 2.2 (`operations.py`):
   - Behalte den RAM-First-Fast-Path innerhalb des Budgets bei (`0 Bytes Disk-I/O` auf WorkSpaces).
   - Bei Überschreiten des Budgets: streame Key-Batches in eine `TempStore`-IPC-Datei und sortiere/dedupliziere über Polars 2.2 `pl.scan_ipc(..., memory_map=False)` + `.sort(..., maintain_order=True)` / `.unique(..., maintain_order=True)` + `.collect_batches(chunk_size=65_536, lazy=True)` mit sofortigem Cleanup (auch bei `CancelToken`-Abbruch) und 100-%-Ergebnisparität zum RAM-Fast-Path.

4. Lock-Audit & nicht-blockierendes `EditRole` (`csv_engine.py`, `table_model.py`):
   - Minimiere lange `with self._lock:`-Haltezeiten in `CsvEngine` (schwere Berechnung auf Snapshot-Kopie außerhalb des Locks, nur atomarer Commit unter Lock).
   - Entferne synchrones `fetch_page()` / blockierende Engine-Zugriffe aus `VirtualCsvTableModel.data()` für `EditRole`.

5. Schreibe Paritäts-, Abbruch-, Windows-Cleanup-, Linux-`tmpfs`-, Lock-/EditRole- und Peak-RSS-Tests (inkl. kleinem erzwingbarem Spill-Schwellenwert), dokumentiere Vorher/Nachher-Werte mit `tools/benchmark_suite.py` und führe `pytest` sowie `ruff check .` aus, bis alles grün ist.
```

---

### Phase 33 (Wartbarkeit & Architektur-Hygiene, ~1–1,5 Tage): Schrittweise Modularisierung von `csv_engine.py` (bei 100 % stabiler Fassade)

* **Motivation & Ausgangslage:**
  * `src/csv_editor/engine/csv_engine.py` ist im Laufe der 29+ Phasen auf über **4.300 Zeilen** gewachsen (`operations.py` auf ~2.700 Zeilen).
  * Vor den kommenden Multi-Format-Importern (Phasen 35–37) und dem macOS-Release (Phase 38) soll `csv_engine.py` sauber in fokussierte, klar abgegrenzte interne Module zerlegt werden — **ohne** eine einzige öffentliche Klasse, Methode oder Signatur zu brechen.

* **Lösungsdesign & Teilpakete:**
  1. **Stabile öffentliche Fassade bewahren (`src/csv_editor/engine/csv_engine.py`):**
     * `CsvEngine` bleibt am exakt gleichen Import-Pfad (`from csv_editor.engine.csv_engine import CsvEngine`) mit **100 % unveränderten öffentlichen Methodensignaturen, Attributen und Rückgabetypen** (strikte Einhaltung von `AGENTS.md` §1).
     * Zielgröße für `csv_engine.py`: schlanke, gut lesbare Fassade (~600–1.000 Zeilen) für Lifecycle, Undo/Redo-Stack, Snapshot-Verwaltung und Delegation an interne Fachmodule.
  2. **Saubere interne Submodule & Abbau privater Cross-Module-Imports (`src/csv_editor/engine/`):**
     * `src/csv_editor/engine/_autofill.py`: Serien-Erkennung (Zahlen-, Datums-, Text-Muster), Calc-Formel-Auto-Fill, Kopier-/Füll-Logik.
     * `src/csv_editor/engine/_editing.py`: Zell-Edits (`set_cells`), TSV-Paste-Block, Zeilen einfügen/löschen, Phantom-Grid-Materialisierung.
     * `src/csv_editor/engine/_columns.py`: Spalten einfügen/umbenennen/löschen/verschieben, Typ- und Datums-Konvertierungs-Orchestrierung.
     * `src/csv_editor/engine/_arrow_utils.py`: Gemeinsame Arrow-/Polars-Typ- und Konvertierungshelfer (beseitigt private Cross-Module-Imports wie `_arrow_to_polars`, `_coerce_for_arrow`, `_try_parse_float` quer zwischen `csv_engine`, `overlay`, `formulas` und `operations`).
     * Optional bei Bedarf: saubere Aufteilung sehr großer Bereiche in `operations.py` (z. B. `_out_of_core_sort.py` aus Phase 32 separat belassen).
     * Re-Exports aller bisher direkt aus `csv_engine` importierten internen Hilfsnamen (falls Tests sie nutzen), sodass **0 bestehende Tests angepasst werden müssen**.
  3. **Gezielte Fehlerbehandlungs-, Invarianten- & Typ-Prüfung:**
     * **Gezieltes Schärfen von `except Exception:`** in kritischen Engine-Kernpfaden (Snapshot, Overlay, TempStore, RowIndex), während bewusste Top-Level-Failsafes (Sniffer, UI-Worker, Formel-Fehlertoleranz) erhalten bleiben.
     * **Invarianten- & Fehlerszenario-Tests (`tests/test_engine_invariants.py`):** Prüft gezielt die Kombination aus Undo/Redo + Filter + Sort + Löschung + EditOverlay + Nulls/gemischten Typen sowie Abbruch-/Fehlerfälle (abgebrochene Ops, fehlgeschlagene Materialisierung/Schreibfehler hinterlassen keinen korrupten Snapshot oder verwaiste Temp-Dateien).
     * **Progressives statisches Type-Checking (`pyright` oder `mypy`):** In `pyproject.toml` unter `[project.optional-dependencies] dev` ergänzen und sauber auf `src/csv_editor/engine/` aktivieren.
     * Alle bestehenden ~30 Testdateien laufen unverändert grün; `ruff check .` (inkl. Zyklusfreiheit der Imports) besteht sauber.

* **Akzeptanzkriterien:**
  1. Keine einzige öffentliche Methode, Signatur oder Datenklasse in `types.py` oder `csv_engine.py` wurde umbenannt oder verschoben.
  2. `csv_engine.py` ist deutlich verschlankt (~600–1.000 Zeilen) und delegiert klar getrennt an interne Hilfsmodule (`_editing.py`, `_autofill.py`, `_columns.py`, `_arrow_utils.py`); private Cross-Module-Imports sind abgebaut; keine zirkulären Imports.
  3. `src/csv_editor/engine/` besteht statisches Type-Checking (`mypy` bzw. `pyright`) und bleibt 100 % `PySide6`-frei (`ui/` bleibt 100 % `pyarrow`-frei).
  4. Neue Invarianten- und Fehlerszenario-Tests (`tests/test_engine_invariants.py`), die komplette bestehende Testsuite (`pytest`) sowie `ruff check .` laufen vollständig grün.

#### Copy-Paste-Prompt für Phase 33 (Engine-Modularisierung & statische Qualität)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 33: „Schrittweise Modularisierung von csv_engine.py“) sowie `src/csv_editor/engine/csv_engine.py` und `pyproject.toml`.
WICHTIG: Dies ist ein Struktur- & Qualitäts-Refactoring! Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um und ändere KEIN fachliches Verhalten. Halte `engine/` komplett frei von `PySide6` und `ui/` komplett frei von `pyarrow`.

Aufgabe – Implementiere Phase 33 (Modularisierung von `csv_engine.py`, Abbau privater Cross-Imports, Invarianten-Tests & Type-Checking):

1. Extrahiere klar abgegrenzte Verantwortlichkeiten aus `src/csv_editor/engine/csv_engine.py` in interne Module unter `src/csv_editor/engine/`:
   - `_autofill.py` (Serien-/Datums-/Formel-Auto-Fill & Fill-Selection-Logik)
   - `_editing.py` (Zell-Edits, TSV-Paste, Zeilen-Einfügen/-Löschen, Phantom-Grid-Materialisierung)
   - `_columns.py` (Spalten-Operationen, Typ-/Datums-Konvertierungs-Helfer)
   - `_arrow_utils.py` (gemeinsame Arrow-/Polars-Helfer statt privater Cross-Module-Imports zwischen `csv_engine`, `overlay`, `formulas`, `operations`)
2. Belasse `CsvEngine` als schlanke, klar strukturierte öffentliche Fassade in `src/csv_editor/engine/csv_engine.py` (inkl. Re-Exports, falls Tests Hilfsfunktionen aus `csv_engine` importieren), komplett ohne zirkuläre Imports.
3. Schärfe zu breite `except Exception:`-Blöcke gezielt in Engine-Kernpfaden (ohne bewusste UI-/Sniffer-Failsafes zu entfernen), ergänze `tests/test_engine_invariants.py` (kombinierte Undo/Filter/Sort/Delete/Overlay-Invarianten & Abbruch-/Schreibfehler-Recovery) und richte statisches Type-Checking (`pyright` oder `mypy`) für `src/csv_editor/engine/` ein.
4. Führe `pytest`, Type-Checker und `ruff check .` aus, bis alles 100 % grün ist.
```

---

### Phase 34 (CSV-Profi-Feature & Datensicherheit, ~2–3 Tage): Jagged-Rows-Schutz (Batch 1+), Grid-Reparatur & „Erweitertes Einlesen“ (Struktur-Reparatur mit Freitext-Spalten & Regex-Ankern)

* **Motivation & Ausgangslage:**
  * **Kritischer Datenverlust-Fix im Importer:** In `src/csv_editor/engine/importer.py` erweitert Gang 2 die Spaltenbreite aktuell nur anhand von **Batch 0** (erste `65.536` Zeilen). Tritt eine überlange Zeile erst ab Zeile `65.537` auf, schneidet `_rows_to_columns()` die überzähligen Felder still ab — stiller Datenverlust darf niemals passieren!
  * **Praxisproblem bei defekten CSVs (ungequotete Trennzeichen & ungequotete Zeilenumbrüche):** In LibreOffice Calc und Excel lassen sich Zeilen mit ungequoteten Trennzeichen (`M > N`) oder zerrissene Zeilen mit ungequoteten Zeilenumbrüchen (`M < N`) nur mühsam über Hilfsformeln retten. Zudem gehen nach dem normalen Einlesen im DataFrame die ursprünglichen Roh-Feldanzahlen verloren (eine zu kurze Zeile `101;Max;Hallo` sieht genauso aus wie eine intakte Zeile `101;Max;Hallo;;`).
  * **Zwei komplementäre Wege** machen praktisch jede kaputte CSV verlustfrei und ohne falsche Magie reparierbar:
    1. **Weg 1 (Grid-Aktionen):** Einfache, direkt verständliche Werkzeuge im Grid (*Zellen/Überlänge einkürzen* & *Ungequoteten Zeilenumbruch mit nächster ungefilterter Zeile verbinden*).
    2. **Weg 2 („Erweitertes Einlesen“ / Struktur-Reparatur beim Import):** Direkt auf dem rohen CSV-Stream mit exakter Roh-Feldanzahl, frei wählbaren **Freitext-Spalten** und **Regex-Anker-Regeln** pro Pflichtspalte (z. B. `^\d{2}\.\d{2}\.\d{4}$`, `^[PG]$`) inkl. Live-Vorschau mit Ampel-Logik.

* **Lösungsdesign & Teilpakete:**
  1. **Verlustfreier Batch-1+-Import & Jagged-Rows-Diagnose (`importer.py`, `types.py`, `user_config.py`, `main_window.py`):**
     * **Niemals wieder Abschneiden ab Zeile 65.537:** Erkennt Gang 2 in Batch `b >= 1` Zeilen mit `len(row) > num_cols`, werden dynamisch neue Überhang-Spalten (`Spalte_N+1..`) als Sidecar-Spalten (mit `None` für frühere Batches) ergänzt — kein Neuschreiben bestehender Spalten, **0 Datenverlust**.
     * Zählt beim Import `header_col_count`, `too_long_row_count` und `too_short_row_count` (optionale Metadaten am Ergebnis/Engine, ohne bestehende Signaturen zu brechen).
     * **Warn-Popup nach dem normalen Einlesen:** Wurden zu lange oder zu kurze Zeilen erkannt (und `UserConfig.warn_jagged_rows_on_import` ist `True`), erscheint ein klares Hinweis-Popup (*„Achtung: X Zeilen entsprechen nicht der Spaltenanzahl des Headers (Y zu lang, Z zu kurz)“*) mit:
       * Hinweis auf das **Erweiterte Einlesen (Struktur-Reparatur)** + Direkt-Button **„Mit Erweitertem Einlesen reparieren…“**,
       * Button **„OK“**,
       * Checkbox **„Nicht wieder anzeigen“** (persistent gespeichert in `UserConfig.warn_jagged_rows_on_import`, im `SettingsDialog` wieder aktivierbar).
  2. **Weg 1 – Direkte Grid-Aktionen (`src/csv_editor/engine/jagged_repair.py`, `table_view.py`, `main_window.py`):**
     * **Aktion A – „Zellen / Überlange Zeilen einkürzen (ungequotetes Trennzeichen)“:**
       * Zwei klar verständliche Modi im schlanken Dialog / Kontextmenü:
         1. *Markierte Zellen zusammenziehen:* Konkateniert die markierten benachbarten Zellen einer Zeile mit dem Verbindungszeichen (Default: Original-Delimiter der CSV) und rückt alle Zellen rechts davon nach links auf.
         2. *Auf Header-Spaltenzahl einkürzen:* Ab der markierten Spalte wird für jede betroffene Zeile (Umfang wählbar: *Markierte Zeilen*, *Sichtbare/gefilterte Zeilen* oder *Alle überlangen Zeilen*) genau ihre individuelle Überlänge `k` konkateniert und der Rest rechts um `k` Spalten nach links gerückt; optional werden danach komplett leere Überhang-Spalten am rechten Rand entfernt.
     * **Aktion B – „Zeilenumbruch reparieren (nächste ungefilterte Zeile anfügen)“:**
       * Arbeitet zwingend auf der **nächsten physischen/ungefilterten Zeile** (`base_row_ids`, niemals blind auf der nächsten *gefilterten* Zeile!).
       * Konkateniert die erste Zelle der Folgezeile mit `\n` an die markierte Zelle, übernimmt die übrigen Felder der Folgezeile rechts daneben (mit Schutz/Warnung, falls rechts bereits nicht-leere Zellen überschrieben würden!) und entfernt die Folgezeile aus `base_row_ids`.
     * Beide Aktionen laufen für große Bereiche batchweise (`BATCH_SIZE = 65_536`) über `TempStore` und sind 100 % Undo/Redo-fähig.
  3. **Weg 2 – „Erweitertes Einlesen (Struktur-Reparatur)“ im Import-Assistenten (`src/csv_editor/engine/jagged_repair.py`, `src/csv_editor/ui/dialogs/jagged_repair_dialog.py`, `import_wizard.py`):**
     * **Einstieg:** Button **„Erweitertes Einlesen (Struktur-Reparatur)…“** direkt im `ImportWizardDialog` (sowie aus dem Jagged-Rows-Warn-Popup).
     * **Regel-Konfiguration pro Spalte:**
       * Checkbox **„Freitext-Spalte“** (erlaubt ungequotete Trennzeichen und/oder ungequotete Zeilenumbrüche in dieser Spalte; auch mehrere Freitext-Spalten wie z. B. Spalte `C` und `E` gleichzeitig auswählbar).
       * **Anker-Regel / Regex** pro Pflichtspalte (z. B. `^\d{2}\.\d{2}\.\d{4}$`, `^[PG]$`, `^\d+$`) inkl. nutzerfreundlicher Presets (*Ganzzahl*, *Dezimalzahl*, *Nicht leer*, *Werte-Liste*, *Eigene Regex* sowie **zweistufiges „Datum / Zeit“**: Stufe 1 = Regel-Typ *Datum / Zeit*, Stufe 2 = konkretes Format aus den bereits bekannten Calc-Presets aus `dates.py` wie `TT.MM.JJJJ`, `JJJJ-MM-TT`, `MM/TT/JJJJ`, `TT.MM.JJJJ HH:MM:SS`, `HH:MM:SS`, ISO-8601 oder eigenes Datums-/Zeit-Muster, intern in eine exakte Regex übersetzt) mit Live-Validierung.
       * Verbindungszeichen für wieder zusammengesetzte Trennzeichen (Default: Original-Delimiter) und max. Zeilen-Lookahead für ungequotete `\n` (Default: `5`).
     * **Deterministischer Streaming-Solver auf Roh-CSV-Zeilen:**
       * Arbeitet direkt auf dem rohen CSV-Stream (`len(raw_row)` exakt bekannt → echte leere Zellen `;;` am Zeilenende werden niemals mit zu kurzen Zeilen verwechselt!).
       * *Zu kurz (`M < N`):* Kombiniert bis zu `max_lookahead` Folgezeilen per `\n` (in die markierten Freitext-Spalten), bis `>= N` Felder erreicht sind; prüft bei `> N` anschließend auch die Delimiter-Aufteilung gegen alle Anker-Regexes.
       * *Zu lang (`M > N`):* Prüft alle Aufteilungen des Überschusses auf die markierten Freitext-Spalten gegen alle Anker-Regexes.
       * **Ehrliche Ampel-Logik (kein stilles Kaputt-Raten!):**
         * **Grün (eindeutig gelöst):** Genau 1 Variante erfüllt alle Anker-Regeln → wird automatisch repariert.
         * **Gelb (mehrdeutig):** `> 1` Varianten erfüllen alle Anker (z. B. zwei benachbarte Freitext-Spalten ohne Anker dazwischen) → wird als Konflikt gezählt/markiert und nicht blind geraten (im Vorschau-Dialog einsehbar bzw. konfigurierbares Verhalten).
         * **Rot (ungelöst):** `0` Varianten passen → bleibt unverändert (verlustfrei über Überhang-Spalten) und wird gezählt/gemeldet.
     * **Live-Vorschau (Vorher → Nachher) & Streaming-Import:** Zeigt die ersten ~100 gefundenen Problemzeilen samt Ampel-Status vorab an; „Mit Reparatur einlesen“ streamt anschließend die gesamte Datei (auch 1M–10M Zeilen) in 65k-Batches über `TempStore` mit `CancelToken` und Fortschrittsbalken.
  4. **Test-Strategie (Fixtures + synthetischer Generator):**
     * Kleine realistische Referenz-Fixtures unter `tests/fixtures/jagged_*.csv` (sowohl für `pytest` als auch für manuelles GUI-Testen) **plus** ein deterministischer synthetischer Generator in `tests/test_jagged_repair.py` für große Dateien (`> 70.000` Zeilen für den Batch-1+-Test inkl. Ground-Truth-Abgleich).

* **Akzeptanzkriterien:**
  1. **Null Datenverlust ab Batch 1+:** Eine synthetische CSV mit `> 70.000` Zeilen, deren erste überlange Zeile erst in Zeile `68.000` auftritt, behält alle Extra-Felder vollständig (dynamische Überhang-Spalten).
  2. Normales Öffnen einer CSV mit zu kurzen oder zu langen Zeilen zeigt das lokalisierte Warn-Popup (DE + EN) inkl. Hinweis auf das Erweiterte Einlesen und persistenter Checkbox „Nicht wieder anzeigen“ (`UserConfig`).
  3. Weg 1 (*Markierte Zellen einkürzen*, *Auf Header-Breite einkürzen*, *Zeilenumbruch mit nächster ungefilterter Zeile verbinden*) funktioniert korrekt — auch bei aktivem Filter, mit Überschreib-Schutz und vollständigem Undo/Redo.
  4. Weg 2 (*Erweitertes Einlesen*) repariert deterministisch ungequotete Trennzeichen, ungequotete `\n` und Kombinationen daraus über 1 oder 2+ Freitext-Spalten mithilfe von Regex-Ankern (inkl. Unterscheidung echter leerer Felder `;;` vs. zu kurzer Zeilen) und markiert mehrdeutige/ungelöste Zeilen ehrlich (Gelb/Rot).
  5. Bestehende öffentliche Signaturen in `types.py` und `csv_engine.py` bleiben unverändert (`engine/` `PySide6`-frei, `ui/` `pyarrow`-frei, `locales/de.json` und `locales/en.json` 1:1 synchron); `pytest` und `ruff check .` laufen grün.

#### Copy-Paste-Prompt für Phase 34 (Jagged-Rows-Schutz, Grid-Reparatur & Erweitertes Einlesen)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 34: „Jagged-Rows-Schutz, Grid-Reparatur & Erweitertes Einlesen“) sowie `src/csv_editor/engine/importer.py`, `src/csv_editor/engine/types.py`, `src/csv_editor/engine/user_config.py`, `src/csv_editor/ui/dialogs/import_wizard.py`, `src/csv_editor/ui/table_view.py`, `src/csv_editor/ui/main_window.py` und die Fixture-CSVs in `tests/fixtures/jagged_*.csv`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um (ergänze nur optionale Felder/Parameter mit Default-Werten)! Lagere die neue Fachlogik in `src/csv_editor/engine/jagged_repair.py` aus (NICHT alles direkt in `csv_engine.py` anhängen!). Halte `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei und `locales/de.json` + `locales/en.json` 1:1 synchron.

Aufgabe – Implementiere Phase 34 (Batch-1+-Jagged-Fix, Warn-Popup, Grid-Reparatur & Erweitertes Einlesen):

1. Batch-1+-Import-Fix & Warn-Popup (`importer.py`, `user_config.py`, `main_window.py`, `settings_dialog.py`):
   - Behebe das stille Abschneiden überlanger Zeilen ab Batch 1 (`> 65.536` Zeilen) in `importer.py` durch dynamische Überhang-Sidecars und erfasse `header_col_count`, `too_long_row_count` und `too_short_row_count`.
   - Ergänze `warn_jagged_rows_on_import: bool = True` in `UserConfig` (inkl. Einstellungsdialog) und zeige beim Öffnen einer CSV mit abweichenden Zeilenlängen das Warn-Popup mit „Nicht wieder anzeigen“, Hinweis und Direkt-Sprung zum Erweiterten Einlesen.

2. Weg 1 – Grid-Aktionen (`src/csv_editor/engine/jagged_repair.py`, `table_view.py`, `main_window.py`):
   - Implementiere „Zellen / Überlange Zeilen einkürzen“ (markierte Zellen zusammenziehen ODER bis auf Header-Breite einkürzen + rechts aufrücken, optional leere Überhang-Spalten entfernen).
   - Implementiere „Zeilenumbruch reparieren“ (nächste ungefilterte `base_row` anhängen, erste Zelle mit `\n` an die markierte Zelle konkatenieren, Folgefelder mit Überschreib-Schutz rechts einfügen, Folgezeile löschen) — vollständig Undo/Redo-fähig.

3. Weg 2 – Erweitertes Einlesen / Struktur-Reparatur (`jagged_repair.py`, `src/csv_editor/ui/dialogs/jagged_repair_dialog.py`, `import_wizard.py`):
   - Ergänze im `ImportWizardDialog` den Button „Erweitertes Einlesen (Struktur-Reparatur)…“.
   - Implementiere den Streaming-Solver auf dem rohen CSV-Stream mit Freitext-Spalten-Auswahl, Anker-Regeln/Regexes (inkl. Presets wie Zahl, Werte-Liste, Nicht leer, eigene Regex sowie zweistufiger „Datum / Zeit“-Format-Auswahl analog zu `dates.py`), Ampel-Vorschau (Grün/Gelb/Rot) und 65k-Batch-Import in den `TempStore`.

4. Schreibe umfassende Tests (`tests/test_jagged_repair.py`) gegen `tests/fixtures/jagged_*.csv` UND einen synthetischen Generator (inkl. `> 70.000`-Zeilen-Batch-1+-Test, echte leere Zellen `;;` vs. zu kurze Zeile, 2 Freitext-Spalten + Regex-Anker, Mehrdeutigkeits-Erkennung, gefilterte Zeilenumbruch-Reparatur, Warn-Popup & „Nicht wieder anzeigen“); führe `pytest` und `ruff check .` aus, bis alles grün ist.
```

---

### Phase 34b (Bugfix, ~1–1,5 h): Verwaiste `active_filters` / `active_sorts` beim Löschen von Spalten (z. B. nach „Reihen einkürzen / Collapse Rows“)

* **Fehlerbild & bestätigte Ursache:**
  * Wird eine Spalte gelöscht, auf der zuvor ein **Filter** oder eine **Sortierung** aktiv war — z. B. im typischen Jagged-Rows-Workflow *Filter auf Überhang-Spalte `c7` → Reihen einkürzen (+ leere Überhang-Spalten entfernen) → erneut filtern/sortieren* —, wirft `apply_filters_and_sort_op()` (`src/csv_editor/engine/operations.py:320`) `KeyError: "Unknown filter column id: 'c7'"`.
  * **Ursache im Code:** `delete_columns_op()` in `src/csv_editor/engine/_columns.py` entfernt gelöschte Spalten zwar aus `snapshot.columns`, `EditOverlay` und Formeln, **bereinigt aber weder `snapshot.active_filters` noch `snapshot.active_sorts`** — und ebenso bei automatischem Entfernen leerer Überhang-Spalten in `src/csv_editor/engine/jagged_repair.py`!

* **Lösungsdesign & Teilpakete:**
  1. **Filter-/Sort-Bereinigung bei jeder Spaltenlöschung (`_columns.py`, `csv_engine.py`, `jagged_repair.py`):**
     * Wenn eine Spalte (über `delete_columns_op()` oder beim Entfernen leerer Überhang-Spalten nach Collapse-Rows) entfernt wird:
       * Alle Einträge in `active_filters` und `active_sorts`, deren `col_id` gelöscht wurde, aus dem Snapshot entfernen.
       * Falls dadurch **alle** Filter & Sortierungen entfallen: `view_row_ids_path = None` und `visible_rows = snapshot.total_rows` setzen (alle Zeilen wieder sichtbar, 0 ms I/O).
       * Falls noch **weitere** Filter/Sortierungen auf anderen, weiterhin existierenden Spalten aktiv sind: Ansicht sauber mit den verbleibenden Filtern/Sortierungen neu berechnen (oder defensiv nur über gültige `col_ids` filtern), damit `visible_rows` und `view_row_ids_path` jederzeit konsistent bleiben.
     * In `tests/test_engine_invariants.py` zusätzlich die Invariante ergänzen: *Jede `col_id` in `snapshot.active_filters` und `snapshot.active_sorts` MUSS in `{c.col_id for c in snapshot.columns}` existieren.*
  2. **UI-Aktualisierung (`main_window.py`):**
     * Sicherstellen, dass nach `delete_columns` / Collapse-Rows die Filter-Statusanzeige / Spaltenkopf-Indikatoren und die „Filter löschen“-Aktion mit dem bereinigten Snapshot synchron sind.

* **Akzeptanzkriterien:**
  1. Löschen einer gefilterten oder sortierten Spalte (sowohl manuell via `delete_columns()` als auch beim Entfernen leerer Überhang-Spalten durch Collapse-Rows) erzeugt niemals mehr `KeyError: "Unknown filter column id: ..."`.
  2. Nachfolgende Filter-, Sortier-, Export- und Undo/Redo-Operationen funktionieren fehlerfrei; nach Undo wird auch der frühere Filter-/Sort-Zustand samt gelöschter Spalte konsistent wiederhergestellt.
  3. Die Snapshot-Invariante (`active_filters` / `active_sorts` verweisen nur auf existierende Spalten) ist in `tests/test_engine_invariants.py` verankert; neue Regressions-Tests sowie `pytest` und `ruff check .` laufen grün.

#### Copy-Paste-Prompt für Phase 34b (Bugfix: Verwaiste Filter/Sortierungen bei Spaltenlöschung)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 34b) sowie `src/csv_editor/engine/_columns.py` (`delete_columns_op`), `src/csv_editor/engine/jagged_repair.py`, `src/csv_editor/engine/csv_engine.py` (`delete_columns`), `src/csv_editor/engine/operations.py` und `tests/test_engine_invariants.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um!

Aufgabe – Behebe Phase 34b (Bug `Unknown filter column id` beim Löschen gefilterter/sortierter Spalten & nach Collapse-Rows):

1. Engine (`_columns.py`, `csv_engine.py`, `jagged_repair.py`):
   - Entferne bei jeder Spaltenlöschung (manuell und beim automatischen Entfernen leerer Überhang-Spalten in `jagged_repair.py`) alle betroffenen Einträge aus `active_filters` und `active_sorts`.
   - Aktualisiere `view_row_ids_path` / `visible_rows` konsistent (wenn keine Filter/Sortierungen übrig bleiben -> `view_row_ids_path=None`, `visible_rows=total_rows`; wenn noch andere Filter/Sortierungen aktiv sind -> Ansicht mit den verbleibenden Regeln sauber neu berechnen).

2. Invariante & Tests (`tests/test_engine_invariants.py`, `tests/test_jagged_repair.py`, `tests/test_column_ops_and_context_menu.py`):
   - Ergänze in `_assert_engine_invariants` die Prüfung, dass alle `col_id`s in `active_filters` und `active_sorts` in `snapshot.columns` existieren.
   - Schreibe Regressions-Tests für: (a) Spalte mit aktivem Filter löschen + erneut filtern/sortieren, (b) Spalte mit aktiver Sortierung löschen, (c) Filter auf Überhang-Spalte `c7` -> Collapse-Rows mit Entfernen leerer Überhang-Spalten -> weiter filtern/sortieren, (d) Undo/Redo danach. Führe `pytest` und `ruff check .` aus, bis alles grün ist.
```

---

### Phase 34c (Viewport-Performance & Konsistenz-Feinschliff, ~1–1,5 h): Redundante Timer-Starts vermeiden, atomarer Page+Formel-Fetch & Profiling-Check Datums-Ausrichtung

* **Motivation & Ausgangslage:**
  * Drei gezielte Mikro-Optimierungen im Viewport-/Scrolling-Pfad (`table_model.py`, `workers.py`, `csv_engine.py`, `_arrow_utils.py`), die bei großflächigem Scrollen und gefilterten/sortierten Tabellen mit Calc-Formeln überflüssige Main-Thread- und Engine-Arbeit einsparen — ohne neue Abhängigkeiten und bei 100 % unveränderten bestehenden Verträgen.

* **Lösungsdesign & Teilpakete:**
  1. **A – Wiederholte Debounce-Timer-Starts & `set`-Allokationen bei Cache-Miss vermeiden (`src/csv_editor/ui/workers.py`, `src/csv_editor/ui/table_model.py`):**
     * Aktuell ruft `VirtualCsvTableModel.data()` bei jedem einzelnen Zell-Cache-Miss im sichtbaren Bereich `self._fetcher.request_page(page_idx, ..., set(self._page_cache.keys()))` auf (z. B. 40 Zeilen × 15 Spalten = ~600× pro Paint), was sowohl 600× ein neues `set` erzeugt als auch `self._timer.start(self._debounce_ms)` 600× neu startet.
     * In `DebouncedPageFetcher.request_page()`: Wenn `self._pending_page == page_idx and self._timer.isActive()`, sofort zurückkehren (Timer läuft weiter ohne Reset). Bei einer **anderen** `page_idx` bleibt das bisherige LIFO-Verhalten vollständig erhalten (`_pending_page` aktualisieren + Timer neu starten).
     * In `table_model.py`: Unnötige per-Zelle-Kopie `set(self._page_cache.keys())` vermeiden (z. B. erst bei Bedarf oder als leichte `Collection[int]`-Referenz übergeben).
  2. **B – Atomarer Page- + Formel-Fetch ohne doppeltes Row-ID-Lesen (`src/csv_editor/engine/_arrow_utils.py`, `src/csv_editor/engine/csv_engine.py`, `src/csv_editor/ui/workers.py`):**
     * Aktuell ruft `_PageFetchRunnable.run()` nacheinander `fetch_page()` und `fetch_page_formulas()` auf. Das erwirbt zwei getrennte Snapshot-Pins und liest bei vorhandenen Calc-Formeln + aktivem Filter/Sort/Delete (`row_ids_path is not None`) denselben `read_row_ids_slice(...)` zweimal aus der Arrow-Datei.
     * Rein additiv (ohne bestehende `fetch_page` / `fetch_page_formulas` zu verändern oder umzubenennen!): Neue gemeinsame Methode `CsvEngine.fetch_page_with_formulas(start_visual_row, count, col_ids=None) -> tuple[dict[str, list[Any]], dict[tuple[int, str], str]]` bzw. `fetch_page_with_formulas_from_snapshot(...)` in `_arrow_utils.py`.
     * Pinnt Snapshot + Overlay + Formeln **einmal atomar**, löst `phys_ids` genau einmal auf und nutzt sie für Daten und Formeln gemeinsam (garantierte Snapshot-Konsistenz + weniger Lock-Contention + halbierte Row-ID-I/O bei gefilterten Tabellen mit Formeln).
     * `_PageFetchRunnable.run()` auf die neue gemeinsame Methode umstellen.
  3. **C – Datums-Regex in `TextAlignmentRole` nur nach Profiling anfassen (`src/csv_editor/ui/table_model.py`, Zeilen 590–616):**
     * `_is_recognized_date_text(val)` wird beim Rendern nur für Spalten mit `col.is_date == True` und nicht-leere Strings im sichtbaren Viewport aufgerufen (~50–150 Zellen/Frame).
     * **Zuerst kurz profilieren** (z. B. 10.000 `TextAlignmentRole`-Abrufe auf einer Datums-Spalte). Nur falls messbar relevant: statt eines invalidierungsanfälligen Per-Page-Alignment-Caches bevorzugt ein einfaches `@functools.lru_cache(maxsize=4096)` direkt auf `_is_recognized_date_text` (edit-sicher, minimaler Speicher, 1 Zeile Code).

* **Akzeptanzkriterien:**
  1. Wiederholte `request_page()`-Aufrufe für dieselbe ausstehende `page_idx` starten den Debounce-Timer nicht erneut; ein Wechsel auf eine andere `page_idx` behält das LIFO-Verhalten exakt bei.
  2. `_PageFetchRunnable` lädt Daten und Formeln über einen einzigen atomaren Snapshot-Pin (`fetch_page_with_formulas`), sodass bei aktivem Filter/Sort + Formeln `read_row_ids_slice` pro Seite nur noch 1× aufgerufen wird.
  3. Bestehende öffentliche Signaturen `fetch_page` und `fetch_page_formulas` bleiben unverändert (`engine/` `PySide6`-frei, `ui/` `pyarrow`-frei).
  4. Punkt C wurde kurz profiliert und entweder begründet unverändert gelassen oder sauber via `lru_cache` optimiert (kein komplexer Cache ohne Messbefund).
  5. Neue Unit-Tests (Timer-Coalescing + LIFO-Erhalt, einmaliger `read_row_ids_slice`-Aufruf & Snapshot-Konsistenz bei `fetch_page_with_formulas`) sowie `pytest` und `ruff check .` laufen grün.

#### Copy-Paste-Prompt für Phase 34c (Viewport-Performance & Konsistenz-Feinschliff)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 34c) sowie `src/csv_editor/ui/table_model.py`, `src/csv_editor/ui/workers.py`, `src/csv_editor/engine/csv_engine.py` und `src/csv_editor/engine/_arrow_utils.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um (`fetch_page` und `fetch_page_formulas` unverändert beibehalten; nur neue additive Methode ergänzen)! Halte `engine/` `PySide6`-frei und `ui/` `pyarrow`-frei.

Aufgabe – Implementiere Phase 34c (Viewport-Timer-Coalescing, atomarer Page+Formel-Fetch & Profiling-Check):

1. Timer-Coalescing (`src/csv_editor/ui/workers.py`, `src/csv_editor/ui/table_model.py`):
   - Vermeide in `DebouncedPageFetcher.request_page()` redundante `self._timer.start(...)`-Aufrufe, wenn `self._pending_page == page_idx and self._timer.isActive()`. Bewahre das LIFO-Verhalten für jede andere `page_idx`.
   - Vermeide in `VirtualCsvTableModel.data()` unnötiges `set(self._page_cache.keys())`-Kopieren bei jedem einzelnen Zell-Cache-Miss.

2. Atomarer Page+Formel-Fetch (`_arrow_utils.py`, `csv_engine.py`, `workers.py`):
   - Ergänze `fetch_page_with_formulas_from_snapshot(...)` in `_arrow_utils.py` und `CsvEngine.fetch_page_with_formulas(...)`, die Snapshot, Overlay und Formeln einmal atomar pinnen und `read_row_ids_slice(...)` pro Seite höchstens einmal ausführen.
   - Nutze diese Methode in `_PageFetchRunnable.run()`.

3. Profiling-Check Datums-Ausrichtung (`table_model.py`):
   - Miss kurz den Overhead von `_is_recognized_date_text` in `TextAlignmentRole`; falls überhaupt relevant, ergänze lediglich `@functools.lru_cache(maxsize=4096)` auf `_is_recognized_date_text` (kein extra Per-Page-Alignment-Cache).

4. Schreibe gezielte Tests (Timer-Start-Zählung + LIFO-Wechsel, einzelner `read_row_ids_slice`-Aufruf bei gefilterter Tabelle mit Formeln, Konsistenz von `fetch_page_with_formulas`) und führe `pytest` sowie `ruff check .` aus, bis alles grün ist.
```

---

### Phase 34d (Datenintegrität Import/Export, ~3–4 h): Strenger Export (`errors="strict"`), Zeilen-Vollständigkeits-Check, Import-Dekodierfehler-Diagnose & Quote-Anomalien

* **Motivation & Ausgangslage:**
  * **Stiller Datenverlust beim Export (`exporter.py`):** `export_snapshot_to_csv()` öffnet die temporäre `.part`-Datei aktuell mit `errors="replace"`. Enthält die Tabelle Zeichen, die im Ziel-Encoding nicht darstellbar sind (z. B. `€`, `–`, Emojis beim Speichern als `latin-1`/`ascii`/`cp1252` via `Strg+S`), ersetzt Python sie still durch `?` und meldet den Export als erfolgreich.
  * **Fehlender Vollständigkeits-Check beim Export (`exporter.py`):** Falls `read_row_ids_slice()` durch eine vorgelagerte Inkonsistenz weniger Zeilen als erwartet liefert (`actual_chunk < chunk_len` oder `0`), bricht die Export-Schleife leise per `break` ab, führt `_atomic_replace_with_retry()` aus und meldet sogar `total_rows` als geschrieben.
  * **Unbemerkte Dekodierfehler beim Import (`importer.py`):** ArpoGrid folgt beim Import bewusst dem **LibreOffice-Prinzip** (`errors="replace"` — kein harter Abbruch bei defekten Bytes in 5-GB-Legacy-CSVs). Aktuell werden erzeugte Dekodier-Ersetzungen (`\ufffd`) jedoch weder gezählt noch dem Nutzer gemeldet, sodass beim späteren `Strg+S` beschädigte Zeichen unbemerkt gespeichert werden können.
  * **Quote-Anomalien (`importer.py`):** `csv.reader(..., strict=False)` bleibt wegen praxisüblicher unescaped Quotes (`24" Monitor`) bewusst aktiv; extrem große/vielzeilige Zellen oder ein am EOF offener Quote-Zustand sollten aber als Diagnose-Hinweis erfassbar sein.

* **Lösungsdesign & Teilpakete:**
  1. **Strenger Export & Vollständigkeits-Check (`src/csv_editor/engine/exporter.py`, `src/csv_editor/engine/types.py`, `locales/*.json`):**
     * In `CsvExportConfig` optional additiv `strict_encoding: bool = True` ergänzen (bestehende Signatur bleibt 100 % abwärtskompatibel).
     * `export_snapshot_to_csv()` nutzt standardmäßig `errors="strict"` (nur bei explizitem `strict_encoding=False` `errors="replace"`). Ein `UnicodeEncodeError` bricht den Export sauber ab (`.part` wird gelöscht, Originaldatei bleibt dank atomarem Export 100 % unbeschädigt) und liefert eine verständliche, lokalisierte Fehlermeldung (mit Zeichen-/Encoding-Hinweis und Empfehlung, als UTF-8 zu speichern).
     * In der Export-Schleife `if actual_chunk != chunk_len: raise RuntimeError(...)` prüfen und unmittelbar vor `_atomic_replace_with_retry()` zusätzlich `if written_rows != total_rows: raise RuntimeError(...)` erzwingen — niemals darf eine unvollständige Datei als erfolgreicher Export ausgetauscht werden.
  2. **Import-Dekodierfehler exakt zählen & warnen (`src/csv_editor/engine/importer.py`, `src/csv_editor/engine/types.py`, `src/csv_editor/ui/main_window.py`, `locales/*.json`):**
     * **LibreOffice-Prinzip bewahren:** Der Import bricht bei ungültigen Bytes weiterhin **nicht** ab (`errors="replace"` bleibt Standard).
     * Über einen schlanken eigenen `codecs`-Error-Handler (ohne fremde legitime `\ufffd`-Zeichen im Quelldokument fälschlich mitzuzählen) die Anzahl tatsächlicher Dekodier-Ersetzungen (`decoding_error_count`) und optional ersetzter NUL-Bytes (`nul_byte_count`) exakt erfassen und in `ImportDiagnostics` (mit Default `0`) ablegen.
     * Nach dem Import bei `decoding_error_count > 0` eine klare, lokalisierte Warnung anzeigen (analog zum Jagged-Rows-Warn-Popup aus Phase 34, mit Hinweis auf anderes Encoding / Anti-Mojibaker und Risiko bei `Strg+S`).
  3. **Quote-Anomalie-Diagnose ohne Fehlalarme (`src/csv_editor/engine/importer.py`, `src/csv_editor/engine/types.py`):**
     * `strict=False` bewusst beibehalten.
     * In `ImportDiagnostics` optionale Diagnose-Felder (mit Default `0`/`False`) ergänzen: z. B. `unclosed_quote_at_eof: bool = False` (im expliziten EOL-Parser exakt erkennbar) und `suspicious_multiline_cell_count: int = 0` (hoher Schwellenwert z. B. `> 100` Zeilenumbrüche in einer einzelnen Zelle, damit normale mehrzeilige Produkt-/Adressfelder keine Fehlalarme auslösen) und nur bei echtem Verdacht im Hinweis erwähnen.

* **Akzeptanzkriterien:**
  1. Export eines nicht im Ziel-Encoding darstellbaren Zeichens (z. B. `€` nach `ascii` oder `latin-1`) schlägt standardmäßig mit verständlicher, lokalisierter Fehlermeldung fehl; eine bereits existierende Zieldatei bleibt dabei bitgenau unverändert und keine `.part`-Datei bleibt zurück.
  2. Bei erzwungenem Row-ID-Mismatch (`actual_chunk < chunk_len` bzw. `written_rows != total_rows`) bricht der Export mit Exception ab, ohne die Zieldatei zu überschreiben.
  3. Import einer CSV mit ungültigen Bytefolgen (auch erst ab Zeile `> 100.000` nach dem Sniff-Sample) läuft nach dem LibreOffice-Prinzip fehlertolerant durch, meldet in `ImportDiagnostics.decoding_error_count` die exakte Anzahl Ersetzungen (ohne bereits legitime `\ufffd` doppelt zu zählen) und zeigt in der UI eine klare Warnung.
  4. Bestehende öffentliche Signaturen in `types.py` und `csv_engine.py` bleiben unverändert (`engine/` `PySide6`-frei, `ui/` `pyarrow`-frei, `locales/de.json` und `locales/en.json` 1:1 synchron); bestehende + neue Tests (`pytest`, `ruff check .`) laufen grün.

#### Copy-Paste-Prompt für Phase 34d (Datenintegrität Import/Export)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 34d) sowie `src/csv_editor/engine/exporter.py`, `src/csv_editor/engine/importer.py`, `src/csv_editor/engine/types.py`, `src/csv_editor/ui/main_window.py` und `src/csv_editor/locales/de.json` + `en.json`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um (ergänze nur optionale Felder mit Default-Werten)! Beim Import bleibt das LibreOffice-Prinzip (kein Abbruch bei ungültigen Bytes) verbindlich. Halte `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei und `locales/de.json` + `en.json` 1:1 synchron.

Aufgabe – Implementiere Phase 34d (Export-Encoding-Strenge, Export-Vollständigkeits-Check & Import-Dekodier-/Quote-Diagnose):

1. Export-Härtung (`exporter.py`, `types.py`, `locales/*.json`):
   - Ergänze `strict_encoding: bool = True` in `CsvExportConfig` und nutze standardmäßig `errors="strict"` in `export_snapshot_to_csv()`. Übersetze `UnicodeEncodeError` in eine klare lokalisierte Fehlermeldung (Hinweis auf UTF-8) und stelle sicher, dass die bestehende Zieldatei unberührt bleibt und `.part` aufgeräumt wird.
   - Prüfe in der Export-Schleife `actual_chunk != chunk_len` sowie vor `_atomic_replace_with_retry()` `written_rows != total_rows` und brich bei Abweichung mit `RuntimeError` ab.

2. Import-Dekodierfehler & Quote-Anomalien (`importer.py`, `types.py`, `main_window.py`, `locales/*.json`):
   - Zähle echte Dekodier-Ersetzungen (via eigenem `codecs`-Error-Handler, ohne legitime `\ufffd` mitzuzählen) sowie NUL-Byte-Ersetzungen und speichere sie in `ImportDiagnostics` (`decoding_error_count`, `nul_byte_count`).
   - Ergänze konservative Quote-Anomalie-Diagnose (`unclosed_quote_at_eof`, `suspicious_multiline_cell_count` ab hohem Schwellenwert > 100 Newlines pro Zelle) ohne `strict=True` zu aktivieren.
   - Zeige in `MainWindow` nach dem Import eine klare lokalisierte Warnung bei `decoding_error_count > 0` (inkl. Hinweis auf Encoding-Wahl / Anti-Mojibaker).

3. Schreibe gezielte Tests (Export `€` -> `ascii`/`latin-1` schlägt fehl & erhält Originaldatei, Export-Mismatch bricht ab, Import-Dekodierfehler ab Zeile > 100k werden exakt gezählt & gewarnt, legitimes `\ufffd` wird nicht gezählt, Quote-Anomalien) und prüfe bestehende Export-Tests auf Anpassungsbedarf; führe `pytest` und `ruff check .` aus, bis alles grün ist.
```

---

### Phase 34e (Calc-Formel-Komfort für CSV-Aufbereitung, ~1–1,5 Tage): Datumsfunktionen, Büro-Text-/Prüffunktionen & skalierbares `ZÄHLENWENN` / `SUMMEWENN`

* **Motivation & Ausgangslage:**
  * ArpoGrid ist bewusst ein **High-Performance-CSV-Editor mit flüchtigen Hilfsformeln** (Werte werden exportiert, kein schwerfälliger Excel-Klon).
  * Um den Umstieg aus LibreOffice Calc / Excel im CSV-Büroalltag deutlich geschmeidiger zu machen, fehlen vor allem häufig genutzte **zeilenweise Datumsfunktionen**, ein paar **Text-/Logik-Klassiker** (v. a. `FINDEN`/`SUCHEN`, `TEXTVERKETTEN`, `WENNS`, `IST...`) sowie **bedingte Aggregate** (`ZÄHLENWENN`, `SUMMEWENN`, `MITTELWERTWENN`) für typische Datenprüfungs- und Gruppierungsaufgaben (z. B. Duplikat-Markierung `=ZÄHLENWENN(A:A; A2)>1`).
  * **Bewusste CSV-Editor-Abgrenzung (NICHT ändern / NICHT erzwingen):**
    * `ANZAHL` (`COUNT`) behält seine konsistente Zahlen-Erkennung (`_parse_calc_float`), damit `all_as_text=True`-CSVs konsistent mit `SUMME`/`MITTELWERT` funktionieren.
    * `ANZAHL2` (`COUNTA`) ignoriert weiterhin `None` und `""`, weil eine CSV keine Unterscheidung zwischen „leerer Zelle“ und „Formel mit Ergebnis `""`“ kennt.
    * Dateiübergreifender `SVERWEIS` (`VLOOKUP`) zwischen zwei CSVs gehört perspektivisch in ein eigenes Streaming-Join-Tool („Mit zweiter CSV verknüpfen“), nicht in einen komplexen Formel-Parser.

* **Lösungsdesign & Teilpakete:**
  1. **Zeilenweise Datumsfunktionen (DE + EN Aliase, nutzt bestehende Parser in `dates.py`):**
     * `HEUTE()` / `TODAY()`, `JETZT()` / `NOW()`
     * `JAHR(x)` / `YEAR`, `MONAT(x)` / `MONTH`, `TAG(x)` / `DAY`, `WOCHENTAG(x; [typ])` / `WEEKDAY`, `KALENDERWOCHE(x)` / `ISOWEEKNUM`
     * `DATUM(j; m; t)` / `DATE(y, m, d)` (liefert ISO-Datumsstring `YYYY-MM-DD` oder konsistentes Datumsformat) und `TAGE(ende; start)` / `DAYS(end, start)`
     * Zeilenweise auswertbar (Skalar-Pfad + vektorisierter Polars-Pfad für 1M–10M Zeilen ohne Python-Row-Loop).
  2. **Büro-Text-, Logik- & Mathe-Klassiker (DE + EN Aliase, skalar + vektorisiert):**
     * Text: `FINDEN` / `FIND` (case-sensitiv, 1-basiert, `#VALUE!` bei Nicht-Treffer), `SUCHEN` / `SEARCH` (case-insensitiv, optional einfache `*`/`?`-Wildcards), `TEXTVERKETTEN` / `TEXTJOIN(trenner; leer_ignorieren; ...)`
     * Prüf-/Logikfunktionen: `ISTLEER` / `ISBLANK`, `ISTZAHL` / `ISNUMBER`, `ISTFEHLER` / `ISERROR`, `WENNS` / `IFS`
     * Mathe/Rundung: `AUFRUNDEN` / `ROUNDUP`, `ABRUNDEN` / `ROUNDDOWN`, `GANZZAHL` / `INT`, `REST` / `MOD`
  3. **Skalierbare bedingte Aggregate (`ZÄHLENWENN` / `COUNTIF`, `SUMMEWENN` / `SUMIF`, `MITTELWERTWENN` / `AVERAGEIF`):**
     * Unterstützt typische Kriterien: Exaktvergleich (Text case-insensitiv wie Calc, Zahlen), Vergleichsoperatoren (`">10"`, `"<=0"`, `"<>foo"`), einfache Wildcards (`"*abc*"`, `"?"`) sowie Zellbezug als Kriterium (`=ZÄHLENWENN(A:A; A2)`).
     * **10M-Zeilen-Performance-Schutz ($O(N)$ statt $O(N^2)$!):**
       * Bei Einzelzell-Auswertung: Streaming über 65k-Batches mit Projektions-Pushdown (nur Kriterien- und ggf. Summenspalte lesen).
       * Bei spaltenweiter Berechnung / Auto-Fill über eine ganze Spalte (`=ZÄHLENWENN($A:$A; A2)` bzw. `=SUMMEWENN($A:$A; A2; $B:$B)`): Einmalige Batch-Hash-Aggregation (Polars `group_by` bzw. Streaming-Hash-Map über `TempStore`) mit anschließendem $O(1)$-Lookup pro Zeile — niemals $O(N^2)$!
  4. **Modularität, Formel-Hilfe & i18n (`src/csv_editor/engine/formulas.py` bzw. Hilfsmodul, `formula_dialog.py`, `locales/*.json`):**
     * Bei weiterem Wachstum von `formulas.py` neue Funktionsgruppen sauber in fokussierte interne Hilfsmodule unter `src/csv_editor/engine/` (z. B. `_formula_dates.py` / `_formula_agg.py`) auslagern.
     * Funktions-Referenz / Kurz-Hilfe im `FormulaDialog` (DE + EN) um die neuen Funktionen ergänzen.

* **Akzeptanzkriterien:**
  1. Alle neuen Datums-, Text-, Prüf-, Mathe- und bedingten Aggregatfunktionen funktionieren sowohl unter deutschem als auch englischem Namen (inkl. `WENN`/`IF`-Kombinationen, Semikolon/Komma-Argumenttrennern und korrekter Fehlercodes wie `#VALUE!`/`#DIV/0!`).
  2. Bestehende Semantik von `ANZAHL` (`COUNT`) und `ANZAHL2` (`COUNTA`) bleibt für CSV/`all_as_text=True` unverändert konsistent.
  3. Spaltenweite Berechnung von `=ZÄHLENWENN($A:$A; A2)` und `=SUMMEWENN($A:$A; A2; $B:$B)` läuft in $O(N)$ über Hash-Aggregation (Bench-/Performance-Test mit `>= 100.000` Zeilen unter 2 s, kein $O(N^2)$-Hänger) und strikt im 65k-Batch-Modell über `TempStore`.
  4. Bestehende öffentliche Signaturen in `types.py` und `csv_engine.py` bleiben unverändert (`engine/` `PySide6`-frei, `ui/` `pyarrow`-frei, `locales/de.json` und `locales/en.json` 1:1 synchron); `pytest` und `ruff check .` laufen grün.

#### Copy-Paste-Prompt für Phase 34e (Calc-Formel-Komfort: Datums-, Text-/Prüffunktionen & `ZÄHLENWENN`/`SUMMEWENN`)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 34e) sowie `src/csv_editor/engine/formulas.py`, `src/csv_editor/engine/dates.py`, `src/csv_editor/ui/dialogs/formula_dialog.py` und `src/csv_editor/locales/de.json` + `en.json`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um! Ändere NICHT die CSV-Semantik von `ANZAHL`/`ANZAHL2`. Lagere größere neue Funktionsblöcke bei Bedarf in fokussierte interne Module unter `src/csv_editor/engine/` aus. Halte `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei und `locales/de.json` + `en.json` 1:1 synchron.

Aufgabe – Implementiere Phase 34e (Erweiterung der Calc-Formel-Engine für CSV-Büroalltag):

1. Datumsfunktionen (DE + EN, skalar & vektorisiert):
   - Ergänze `HEUTE`/`TODAY`, `JETZT`/`NOW`, `JAHR`/`YEAR`, `MONAT`/`MONTH`, `TAG`/`DAY`, `WOCHENTAG`/`WEEKDAY`, `KALENDERWOCHE`/`ISOWEEKNUM`, `DATUM`/`DATE` und `TAGE`/`DAYS` unter Nutzung der bestehenden Datumsparser in `dates.py`.

2. Büro-Text-, Prüf- & Mathefunktionen (DE + EN, skalar & vektorisiert):
   - Ergänze `FINDEN`/`FIND`, `SUCHEN`/`SEARCH`, `TEXTVERKETTEN`/`TEXTJOIN`, `ISTLEER`/`ISBLANK`, `ISTZAHL`/`ISNUMBER`, `ISTFEHLER`/`ISERROR`, `WENNS`/`IFS`, `AUFRUNDEN`/`ROUNDUP`, `ABRUNDEN`/`ROUNDDOWN`, `GANZZAHL`/`INT` und `REST`/`MOD`.

3. Bedingte Aggregate (`ZÄHLENWENN`/`COUNTIF`, `SUMMEWENN`/`SUMIF`, `MITTELWERTWENN`/`AVERAGEIF`):
   - Implementiere Streaming-Auswertung für Einzelzellen sowie $O(N)$-Hash-Aggregation (Polars/Streaming-Pass über `TempStore`, kein $O(N^2)$!) für spaltenweite Berechnungen wie `=ZÄHLENWENN($A:$A; A2)` und `=SUMMEWENN($A:$A; A2; $B:$B)` (inkl. Vergleichsoperatoren `>`,`>=`,`<`,`<=`,`<>` und Wildcards `*`/`?`).

4. UI-Hilfe & Tests:
   - Aktualisiere die Formel-Hilfe/Übersicht im `FormulaDialog` (`de.json` & `en.json`).
   - Schreibe umfassende Tests (alle DE/EN-Aliase, Skalar- vs. Vektor-Parität, Fehlerfälle, `100.000`-Zeilen-Performance-Test für spaltenweites `ZÄHLENWENN`/`SUMMEWENN`) und führe `pytest` sowie `ruff check .` aus, bis alles grün ist.
```

---

### Phase 34f (Bugfix- & Härtungsrunde für 34c–34e, ~2–3 h): Formel-Semantikfixes, NUL-Warnung, Fast-Import-Batch-Diagnose & Page-Fetch-Fehlermeldung

* **Motivation & Ausgangslage:**
  * Ein tiefgehendes Code-Review der Phasen 34c–34e hat vier echte, klar abgrenzbare Bugs sowie zwei sinnvolle Härtungen aufgedeckt, die vor weiteren Formel-Erweiterungen sauber behoben werden sollten:
    1. `_formula_agg.py` prüft für den Hash-Lookup bei `COUNTIF`/`SUMIF`/`AVERAGEIF` nur eine `512`-Zeilen-Stichprobe auf Operatoren/Wildcards — dynamische Kriterien ab Zeile 513 (z. B. `">100"`) können still als exakter Textvergleich ausgewertet werden.
    2. Der vektorisierte Polars-Pfad von `ROUNDUP`/`ROUNDDOWN` in `formulas.py` nutzt `1.0 ± 1e-12`, was Grenzwerte (z. B. `ROUNDUP(1.0000000000001; 0)` -> `1` statt `2`, `ROUNDDOWN(0.9999999999999; 0)` -> `1` statt `0`) falsch rundet und vom exakten `Decimal`-Scalar-Pfad abweicht.
    3. `KALENDERWOCHE` ist aktuell fälschlich 1:1 auf `ISOWEEKNUM` gemappt (`KALENDERWOCHE(DATUM(2022;1;1))` liefert `52` statt `1`); Excel/LibreOffice unterscheiden klar zwischen `WEEKNUM`/`KALENDERWOCHE` (mit Modus-Parameter) und `ISOWEEKNUM`/`ISOKALENDERWOCHE`.
    4. In `main_window.py` wird eine NUL-Byte-Warnung nur angezeigt, wenn zusätzlich Dekodierfehler oder Quote-Anomalien auftreten — Dateien mit gültigem UTF-8 und reinen NUL-Bytes werden still verändert.
    5. Der Fast-Import (Gang 1) erfasst NUL-Bytes (gültiges UTF-8!) und extrem vielzeilige Zellen (`> 100` Newlines) hinter dem 64-KB-Prefix noch nicht in `ImportDiagnostics`.
    6. `_PageFetchRunnable.run()` schluckt echte I/O-/Storage-Fehler beim Nachladen stumm weg, sodass Zellen kommentarlos leer bleiben können.
  * **Bewusste CSV-Editor-Abgrenzung (NICHT ändern):**
    * `ISNUMBER(A1)` und `ISBLANK(A1)` behalten auf CSV-Zellbezügen ihre CSV-freundliche Semantik (`all_as_text=True`, `""` == leer).
    * Keine Excel-Seriennummern (z. B. `46380`) in Tabellenzellen speichern! Optionale Datumsarithmetik (`DATUM(...) + 7`, `Datum1 - Datum2`) darf ausschließlich **formelintern** stattfinden und materialisiert am Ende wieder ein sauberes ISO-Datum (`YYYY-MM-DD`).

* **Lösungsdesign & Teilpakete:**
  1. **Formel-Semantikfixes (`src/csv_editor/engine/_formula_agg.py`, `formulas.py`, `_formula_dates.py`):**
     * **COUNTIF/SUMIF/AVERAGEIF:** Die 512-Zeilen-Stichprobe (`column_has_dynamic_criteria_syntax`) durch eine vollständige, vektorisierte Spaltenprüfung über alle 65k-Batches (mit Projektions-Pushdown auf die Kriterien-Spalte) ersetzen oder dynamische Kriterien-Zeilen exakt über den Streaming-Matcher auswerten — niemals still falsches Matching ab Zeile 513!
     * **ROUNDUP / ROUNDDOWN:** Pauschales `1.0 ± 1e-12` im vektorisierten `FormulaCompiler` entfernen und 100 % Parität zum exakten `Decimal`-Scalar-Pfad herstellen (inkl. Grenzwerten `1.0000000000001` und `0.9999999999999` sowie `digits == 0`, `> 0`, `< 0` und negativen Zahlen).
     * **WEEKNUM / KALENDERWOCHE vs. ISOWEEKNUM / ISOKALENDERWOCHE:** Als getrennte kanonische Funktionen implementieren (`WEEKNUM`/`KALENDERWOCHE` mit optionalem Modus-Parameter `1, 2, 11..17, 21`, Default `1`; `ISOWEEKNUM`/`ISOKALENDERWOCHE` strikt 1-parametrisch nach ISO-8601), sowohl skalar als auch vektorisiert.
     * *(Optionales Komfort-Plus, nur falls sauber & risikoarm):* Formelinterne Datumsarithmetik (`DATUM(...) + n`, `Datum1 - Datum2`), die am Ende stets als ISO-Datum (`YYYY-MM-DD`) bzw. Tageszahl ausgegeben wird (niemals als Excel-Seriennummer in der CSV).
  2. **Import-Integrität & Fast-Import-Batch-Diagnose (`src/csv_editor/engine/types.py`, `importer.py`, `src/csv_editor/ui/main_window.py`):**
     * `nul_byte_count > 0` in `ImportDiagnostics` / `MainWindow` eigenständig als Integritätswarnung auslösen (nicht mehr an `decoding_error_count > 0 or has_quote_anomalies` koppeln).
     * Im Gang-1-Fast-Import (Polars & PyArrow) beim ohnehin laufenden 65k-Batch-Stream vektorisiert auf den String-Spalten prüfen und zählen: NUL-Bytes (`\x00`, inkl. Ersetzung durch `\ufffd` wie in Gang 2) sowie Zellen mit `> SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD` Zeilenumbrüchen — ohne den Fast-Import auszubremsen oder extra Datei-Vorabscans einzuführen.
  3. **Page-Fetch-Fehlerdiagnose (`src/csv_editor/ui/workers.py`, `table_model.py`, `main_window.py`, `locales/*.json`):**
     * In `_PageFetchRunnable` / `DebouncedPageFetcher` ein `page_failed`-Signal (mit `generation`, `page_idx`, Fehlermeldung) ergänzen.
     * Fehler veralteter Generationen (Dokumentwechsel/Close) weiter still ignorieren; echte I/O-/Storage-Fehler der *aktuellen* Generation über Statusleiste/Log sichtbar machen statt Zellen kommentarlos leer zu lassen.

* **Akzeptanzkriterien:**
  1. `=COUNTIF($A:$A; B513)` mit `B513 = ">100"` liefert im Spalten- und Scalar-Pfad exakt die Anzahl der Werte `> 100` (kein Abbruch nach 512 Zeilen).
  2. `=ROUNDUP(1.0000000000001; 0)` liefert `2` und `=ROUNDDOWN(0.9999999999999; 0)` liefert `0` — identisch im Scalar- UND im vektorisierten Spalten-Pfad.
  3. `=KALENDERWOCHE(DATUM(2022;1;1))` liefert `1`, `=KALENDERWOCHE(DATUM(2022;1;1); 21)` liefert `52`, und `=ISOKALENDERWOCHE(DATUM(2022;1;1))` liefert `52` (skalar & vektorisiert).
  4. Eine gültige UTF-8-CSV mit NUL-Bytes (auch erst hinter 64 KB im Fast-Import!) ersetzt `\x00` sauber, zählt `nul_byte_count > 0` und löst in der UI eigenständig die Integritätswarnung aus.
  5. Ein simulierter Storage-/Lese-Fehler im `_PageFetchRunnable` auf der aktiven Generation wird über `page_failed` gemeldet und nicht stumm verschluckt.
  6. Bestehende öffentliche Signaturen in `types.py` und `csv_engine.py` bleiben unverändert (`engine/` `PySide6`-frei, `ui/` `pyarrow`-frei, `locales/de.json` und `locales/en.json` 1:1 synchron); alle neuen Regressionstests sowie `pytest` und `ruff check .` laufen grün.

#### Copy-Paste-Prompt für Phase 34f (Bugfix- & Härtungsrunde für 34c–34e)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 34f) sowie `src/csv_editor/engine/_formula_agg.py`, `src/csv_editor/engine/formulas.py`, `src/csv_editor/engine/_formula_dates.py`, `src/csv_editor/engine/importer.py`, `src/csv_editor/engine/types.py`, `src/csv_editor/ui/main_window.py`, `src/csv_editor/ui/workers.py` und `src/csv_editor/ui/table_model.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um! Behalte die CSV-freundliche Semantik von `ISNUMBER`/`ISBLANK` auf Zellbezügen bei und speichere niemals Excel-Seriennummern in Tabellenzellen. Halte `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei und `locales/de.json` + `en.json` 1:1 synchron.

Aufgabe – Implementiere Phase 34f (Bugfix- & Härtungsrunde für 34c–34e):

1. Formel-Semantikfixes (`_formula_agg.py`, `formulas.py`, `_formula_dates.py`):
   - Entferne die unsichere 512-Zeilen-Stichprobe in `column_has_dynamic_criteria_syntax()` zugunsten einer vollständigen vektorisierten Prüfung (oder sauberer dynamischer Zeilen-Auswertung), sodass z. B. `=COUNTIF($A:$A; B513)` mit `B513 = ">100"` garantiert korrekt zählt.
   - Entferne die pauschale `1.0 ± 1e-12`-Korrektur bei vektorisiertem `ROUNDUP`/`ROUNDDOWN` in `FormulaCompiler` und stelle exakte Parität zum `Decimal`-Scalar-Pfad her (`ROUNDUP(1.0000000000001; 0) == 2`, `ROUNDDOWN(0.9999999999999; 0) == 0`).
   - Trenne `WEEKNUM` / `KALENDERWOCHE` (mit Modus-Parameter `1, 2, 11..17, 21`, Default `1`) sauber von `ISOWEEKNUM` / `ISOKALENDERWOCHE` (skalar & vektorisiert) und aktualisiere ggf. die Formel-Hilfe.

2. Import-Integrität (`types.py`, `importer.py`, `main_window.py`):
   - Stelle sicher, dass `nul_byte_count > 0` eigenständig die Import-Integritätswarnung auslöst (auch ohne Dekodierfehler oder Quote-Anomalien).
   - Erfasse NUL-Bytes (inkl. Ersetzung durch `\ufffd`) und Zellen mit `> SUSPICIOUS_MULTILINE_NEWLINE_THRESHOLD` Zeilenumbrüchen auch im Gang-1-Fast-Import direkt vektorisiert pro 65k-Batch (ohne langsamen Extra-Vorabscan).

3. Page-Fetch-Fehlerdiagnose (`workers.py`, `table_model.py`, `main_window.py`, `locales/*.json`):
   - Melde echte Exceptions der aktuellen Generation aus `_PageFetchRunnable.run()` über ein `page_failed`-Signal an Model/Statusleiste (veraltete Generationen nach Dokumentwechsel weiter still ignorieren).

4. Schreibe gezielte Regressionstests für alle 6 Punkte (inkl. dynamisches Kriterium in Zeile > 512, ROUNDUP/ROUNDDOWN-Grenzwerte Scalar vs. Vektor, KALENDERWOCHE vs. ISOKALENDERWOCHE, NUL-only-CSV < 64 KB und > 64 KB, Page-Fetch-I/O-Fehler) und führe `pytest` sowie `ruff check .` aus, bis alles grün ist.
```

---

### Phase 35 (Multi-Format-Importer Basis & Tabellenkalkulation, ~1–2 Tage): `.xlsx`, `.xls`, `.xlsb` & `.ods` (Excel & LibreOffice Calc)

* **Motivation & Ausgangslage:**
  * ArpoGrid soll langfristig nicht nur Roh-CSV, sondern alle tabellarisch überführbaren Dateiformate öffnen, bearbeiten und als saubere CSV exportieren können.
  * `.xlsx`, `.xls`, `.xlsb` (Excel) sowie `.ods` (OpenDocument Spreadsheet – LibreOffice Calc als spiritueller Verwandter!) sind nativ tabellarisch und lassen sich mit einer einzigen schlanken Rust-Bibliothek (`python-calamine`) schnell und plattformübergreifend (Windows, Linux, macOS) einlesen — ohne Zwischen-CSV auf Platte und direkt in die bestehende `65.536`-Zeilen-`TempStore`-Architektur.

* **Lösungsdesign & Teilpakete:**
  1. **Erweiterbare Multi-Format-Importer-Schicht (`src/csv_editor/engine/importers/`):**
     * Gemeinsame interne Basisschnittstelle / Registry (z. B. `src/csv_editor/engine/importers/__init__.py` + `spreadsheet.py`), die ein Dateiformat anhand Endung/Magic-Bytes erkennt, eine Vorschau (`SniffResult` bzw. optional erweiterte Metadaten wie verfügbare Sheet-Namen) liefert und **direkt in 65.536-Zeilen Arrow-`RecordBatch`-Streams über `TempStore`** schreibt.
     * Bestehende CSV-Signaturen (`CsvEngine.sniff`, `CsvEngine.load_csv`, `CsvImportConfig`) bleiben 100 % abwärtskompatibel; neue optionale Felder (z. B. `source_format: str = "auto"`, `sheet_name: str | None = None`) erhalten Default-Werte.
     * **Quellformat-Schutz beim Speichern:** Beim Öffnen einer Nicht-CSV-Datei ist der direkte Überschreib-Pfad geschützt (kein versehentliches Überschreiben einer `.xlsx`/`.ods` mit CSV-Text!) — „Speichern“ leitet automatisch auf „Speichern unter (CSV)…“ mit vorgeschlagenem Dateinamen `<stem>.csv` um.
  2. **Tabellenkalkulations-Importer (`python-calamine` -> `TempStore`):**
     * Abhängigkeit `python-calamine` in `pyproject.toml` ergänzen (deckt `.xlsx`, `.xls`, `.xlsb` und `.ods` in Rust ab).
     * Streaming-/Chunk-Verarbeitung in `BATCH_SIZE = 65_536`-Blöcken inkl. `CancelToken`, `ProgressCallback` und vollem Respekt für `all_as_text`, `has_header`, `skip_rows`, `trim_whitespace` und Spaltentyp-Overrides (`column_types`).
     * Korrekter Umgang mit Excel-/Calc-Spezifika: Sheet-Auswahl (Default: erstes nicht-leeres Sheet), Datums-/Zeitwerte (ISO-Format / `import_date_target_format`), führende Nullen in Textzellen, leere Randzeilen/-spalten, Jagged Rows und gekürzte/versteckte Fehlerwerte (`#N/A`, `#DIV/0!`) ohne Absturz.
     * Klare Fehlermeldung bei passwortgeschützten oder nicht-tabellarischen/beschädigten Dateien.
  3. **Import-Assistent, Datei-Dialog & persistenter „Zuletzt geöffnet“-Ordner (`import_wizard.py`, `main_window.py`, `locales/*.json`):**
     * Datei-Öffnen-Dialog & Drag-and-Drop um `.xlsx`, `.xls`, `.xlsb`, `.ods` erweitern.
     * **Persistenter Öffnen-Ordner über Neustarts hinweg:** `MainWindow._last_open_dir` wird beim Öffnen einer Datei persistent gespeichert (z. B. über `QSettings`, analog zur UI-Sprache) und beim nächsten App-Start wieder geladen, sodass *„Datei → Öffnen“* direkt im zuletzt mit ArpoGrid genutzten Ordner startet (mit sauberem Fallback auf `Path.home()`, falls der Ordner inzwischen nicht mehr existiert).
     * Im `ImportWizardDialog` CSV-spezifische Felder (Trennzeichen, Encoding, Quote, EOL) bei Spreadsheet-Dateien sauber ausblenden und stattdessen ein **Arbeitsblatt-Dropdown („Tabelle / Sheet“)** mit sofortiger Live-Vorschau einblenden; gemeinsame Optionen (`has_header`, `skip_rows`, `all_as_text`, `trim_whitespace`, Spaltentyp-Dropdowns) bleiben unverändert nutzbar.

* **Akzeptanzkriterien:**
  1. `.xlsx`, `.xls`, `.xlsb` und `.ods` lassen sich über den Öffnen-Dialog und Drag-and-Drop laden, inklusive Arbeitsblatt-Auswahl mit Live-Vorschau im `ImportWizardDialog`.
  2. Alle Daten werden blockweise (`BATCH_SIZE = 65_536`) über `TempStore` (RAM-First + LZ4-Spill, niemals direktes `pa.OSFile`/`pa.ipc` außerhalb von `temp_store.py`) eingelesen; `all_as_text=True` erhält führende Nullen.
  3. „Speichern“ überschreibt niemals die Original-`.xlsx`/`.xls`/`.xlsb`/`.ods`-Datei, sondern bietet sauber den CSV-Export (`<stem>.csv`) an.
  4. *„Datei → Öffnen“* merkt sich den Ordner der zuletzt mit ArpoGrid geöffneten Datei persistent über App-Neustarts hinweg (inkl. sicherem Fallback auf `Path.home()`, wenn der Ordner gelöscht/verschoben wurde).
  5. Bestehende öffentliche Signaturen in `types.py` und `csv_engine.py` bleiben unverändert (`engine/` `PySide6`-frei, `ui/` `pyarrow`-frei); `locales/de.json` und `locales/en.json` sind 1:1 synchron.
  6. Automatisierte Engine- und `pytest-qt`-Tests (Multi-Sheet-`.xlsx`/`.ods`/`.xls`/`.xlsb`, Datums-/Zahlen-/Textzellen, `all_as_text`, Speichern-Schutz, persistenter Öffnen-Ordner inkl. Fallback, Fehlerfälle) sowie `pytest` und `ruff check .` laufen grün.

#### Copy-Paste-Prompt für Phase 35 (Multi-Format-Basis + `.xlsx`/`.xls`/`.xlsb`/`.ods`)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 35: „Multi-Format-Importer Basis & .xlsx/.xls/.xlsb/.ods“) sowie `pyproject.toml`, `src/csv_editor/engine/types.py`, `src/csv_editor/engine/importer.py`, `src/csv_editor/engine/csv_engine.py`, `src/csv_editor/ui/dialogs/import_wizard.py` und `src/csv_editor/ui/main_window.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um (ergänze nur optionale Felder/Parameter mit Default-Werten)! Halte `src/csv_editor/engine/` komplett frei von `PySide6`, `src/csv_editor/ui/` komplett frei von `pyarrow`, und nutze für Arrow-Streams ausschließlich `TempStore` (`BATCH_SIZE = 65_536`).

Aufgabe – Implementiere Phase 35 (Multi-Format-Importer-Grundlage & Tabellenkalkulations-Import `.xlsx`, `.xls`, `.xlsb`, `.ods`):

1. Abhängigkeit & Importer-Struktur (`pyproject.toml`, `src/csv_editor/engine/importers/`):
   - Ergänze `python-calamine` in `pyproject.toml`.
   - Erstelle eine saubere, erweiterbare Importer-Schicht unter `src/csv_editor/engine/importers/` (Format-Erkennung + `spreadsheet.py`), die `.xlsx`, `.xls`, `.xlsb` und `.ods` mit Sheet-Liste, 100-Zeilen-Vorschau und 65k-Batch-Streaming in den `TempStore` einliest (`CancelToken`, `ProgressCallback`, `all_as_text`, `has_header`, `skip_rows`, `trim_whitespace`, `column_types`).
   - Ergänze abwärtskompatible optionale Felder in `CsvImportConfig` / `SniffResult` (z. B. `source_format`, `sheet_name`, `available_sheets`).

2. UI, Quellformat-Schutz & persistenter Öffnen-Ordner (`import_wizard.py`, `main_window.py`, `locales/de.json`, `locales/en.json`):
   - Erweitere Datei-Filter und Drag-and-Drop um `.xlsx`, `.xls`, `.xlsb`, `.ods`.
   - Persistiere `MainWindow._last_open_dir` über Neustarts hinweg (z. B. via `QSettings`, mit Fallback auf `Path.home()`, falls der Ordner nicht mehr existiert), sodass „Öffnen“ immer im zuletzt mit der App genutzten Ordner startet.
   - Zeige im `ImportWizardDialog` für Spreadsheets die Sheet-Auswahl statt CSV-Dialektfeldern mit sofortiger Live-Vorschau.
   - Schütze importierte Nicht-CSV-Dateien vor direktem Überschreiben („Speichern“ -> „Speichern unter“ als `<name>.csv`).

3. Schreibe umfassende Tests (generierte Testdateien für `.xlsx`, `.ods` sowie gemockte/echte `.xls`/`.xlsb`-Tests, Multi-Sheet, `all_as_text`, Save-As-Schutz, persistenter Öffnen-Ordner inkl. Fallback, UI-Wizard) und führe `pytest` sowie `ruff check .` aus, bis alles grün ist.
```

---

### Phase 35b (Absturzsicherheit & Wiederherstellung, ~2 Tage): Crash-Safety, Delta-Auto-Save-Checkpoints & Recovery-Dialog (wie LibreOffice Calc)

* **Motivation & Ausgangslage:**
  * Bei längerer Arbeit an großen Tabellen (1M–10M Zeilen) darf ein unerwarteter Absturz (Python-Exception, nativer PyArrow/Polars/Qt-Crash, Stromausfall, OS-Neustart) nicht zum vollständigen Verlust ungespeicherter Änderungen führen.
  * **Besonderheit der ArpoGrid-Architektur:** Im RAM-First-Modus (`"auto"`/`"turbo"`) auf langsamen Disks (z. B. Amazon WorkSpaces) darf Auto-Save **niemals** alle paar Minuten eine 5-GB-CSV komplett neu auf Platte kopieren. Zudem löscht `cleanup_stale_sessions()` in `src/csv_editor/engine/temp_store.py` verwaiste Session-Ordner nach einem Absturz bisher automatisch.
  * **Lösung:** Schlankes, atomares **Delta-/Snapshot-Auto-Save** in einem eigenen, reboot-sicheren Recovery-Ordner (formatunabhängig für CSV, `.xlsx`/`.xls`/`.xlsb`/`.ods` sowie künftige Formate wie JSON/XML), kombiniert mit globalen Crash-Handlern (`sys.excepthook`, `threading.excepthook`, `faulthandler`) und einem klaren **Wiederherstellungs-Dialog beim Neustart**.

* **Lösungsdesign & Teilpakete:**
  1. **Persistenter Recovery-Store & Delta-Checkpoints (`src/csv_editor/engine/recovery.py`, `temp_store.py`, `csv_engine.py`, `user_config.py`):**
     * **Eigener, reboot-sicherer Recovery-Ordner (NICHT `/tmp` / `tmpfs`):** Plattformspezifischer persistenter Ordner (Windows `%LOCALAPPDATA%\ArpoGrid\recovery`, Linux `~/.local/share/ArpoGrid/recovery` bzw. `~/.cache/ArpoGrid/recovery`, macOS `~/Library/Application Support/ArpoGrid/recovery`), strikt getrennt vom flüchtigen `TempStore`-Session-Ordner, sodass `cleanup_stale_sessions()` niemals aktive Recovery-Checkpoints weglöscht.
     * **Formatunabhängiges, atomares Checkpoint-Format (`manifest.json` + Deltas):**
       * Schreibt jeden Checkpoint **atomar** (`.part` + `os.replace()` bzw. neues Generation-Verzeichnis + atomarer Pointer-Tausch), sodass selbst ein Absturz *während* des Speicherns den vorherigen intakten Checkpoint nicht beschädigt.
       * **Zero-5GB-Copy-Prinzip:** Statt die unveränderte Original-Quelldatei zu duplizieren, speichert der Checkpoint:
         1. Quellmetadaten (`source_path`, `source_format`, serialisiertes `CsvImportConfig` inkl. `sheet_name`/Spaltentypen, `source_size`, `source_mtime_ns`, `is_untitled`),
         2. den aktuellen `TableSnapshot`-Bauplan (Spalten-Metadaten, `active_filters`, `active_sorts`, `total_rows`, `visible_rows`, `description`),
         3. das serialisierte `EditOverlay` + Session-Formeln (LZ4-komprimiert / JSON-Stream, kein unbegrenzter RAM-Spike),
         4. **nur die tatsächlich neu erzeugten / geänderten Arrow-Sidecars & `base_row_ids` / `view_row_ids`** (per gekapselter `TempStore`-Export-Hilfsmethode als LZ4-komprimierte `.arrow`-Dateien; bei „Neue CSV“ ohne Quelldatei werden die erzeugten Spalten-Blöcke mitgesichert; respektiert konfigurierbares Größenlimit `autosave_max_mb` mit ehrlichem Hinweis statt Disk-Überlauf).
       * **Wiederherstellungs-Pfad:** Lädt zuerst die unveränderte Originaldatei per gespeichertem `CsvImportConfig` neu in den `TempStore` (prüft `size`/`mtime` und warnt ehrlich, falls die Originaldatei inzwischen extern verändert oder verschoben wurde) und montiert anschließend die gesicherten Sidecars, Row-IDs, `EditOverlay`, Formeln sowie Filter/Sortierungen exakt wieder ein (inkl. Quellformat-Schutz bei Nicht-CSV-Dateien).
     * **Sauberes Lifecycle- & Mehr-Instanzen-Handling:**
       * Jede Session trägt PID + Startzeitstempel (`session_id`, `pid`, `started_at`).
       * Beim normalen `Speichern` (`Strg+S`) wird der dirty-Checkpoint aufgeräumt; beim normalen Beenden (nach „Verwerfen“ oder „Speichern“) wird das Session-Recovery-Verzeichnis deterministisch gelöscht.
       * Beim Start erkennt der Recovery-Scanner nur Sessions **nicht mehr lebender PIDs** (nutzt `_pid_is_alive`, sodass parallel geöffnete ArpoGrid-Instanzen niemals fälschlich als abgestürzt gemeldet werden).
     * **Lock-Disziplin & Asynchronität:** Hintergrund-Auto-Save arbeitet über `QThreadPool` auf einem gepinnten Snapshot (`_pin_snapshot_with_formulas()`) und blockiert weder Main-Thread noch `CsvEngine._lock`.
     * **Konfigurierbar in `UserConfig` & `SettingsDialog`:** `autosave_enabled: bool = True`, `autosave_interval_seconds: int = 120`, `autosave_max_mb: int = 256`.
  2. **Absturzsicherheit zur Laufzeit & Crash-Diagnose (`src/csv_editor/main.py`, `src/csv_editor/engine/recovery.py`):**
     * Aktiviert `faulthandler` beim App-Start in eine rotierende, größenbegrenzte `crash.log` im persistenten App-Ordner (erfasst auch native Segfaults in C/Rust/Qt).
     * Installiert `sys.excepthook` und `threading.excepthook`: loggt Stacktrace + Kontext in `crash.log`, versucht bei ungespeicherten Änderungen einen schnellen **Best-Effort-Notfall-Checkpoint** (mit Zeit-/Exception-Schutz gegen Endlosschleifen) und zeigt bei GUI-Start einen verständlichen Crash-Dialog mit Pfad zur `crash.log`.
  3. **Wiederherstellungs-Dialog & UI-Integration (`src/csv_editor/ui/dialogs/recovery_dialog.py`, `main_window.py`, `settings_dialog.py`, `locales/*.json`):**
     * Zeigt beim Start automatisch den **Wiederherstellungs-Dialog** (analog zu LibreOffice Calc), sobald mindestens eine abgestürzte Session gefunden wird: Liste mit Dokumentname, Originalpfad, letztem Checkpoint-Zeitstempel und Status (*Original unverändert* / *Original verändert oder nicht gefunden*), mit Aktionen **„Wiederherstellen“**, **„Verwerfen“** und **„Später entscheiden“**.
     * Wiederhergestellte Dokumente öffnen im Status `is_dirty = True`, damit der Nutzer die Rettung bewusst per `Strg+S` / `Speichern unter…` abschließt.
     * Alle neuen Strings 1:1 synchron in `locales/de.json` und `locales/en.json`.

* **Akzeptanzkriterien:**
  1. Ungespeicherte Änderungen (Zell-Edits/Overlay, Formeln, Spalten-Operationen, gelöschte Zeilen, Sidecar-Spalten, Filter/Sortierungen sowie „Neue CSV“-Dokumente) erzeugen bei aktivem Auto-Save im Hintergrund einen atomaren Recovery-Checkpoint **ohne** die Original-CSV komplett zu kopieren und **ohne** `pa.OSFile`/`pa.ipc` außerhalb von `temp_store.py` zu nutzen.
  2. Ein simulierter Absturz (Session nicht sauber geschlossen + tote PID) wird beim nächsten Start zuverlässig erkannt; aktive parallele Instanzen (lebende PID) werden **nicht** fälschlich als abgestürzt angezeigt.
  3. „Wiederherstellen“ rekonstruiert Daten, Edits, Formeln, Struktur und Filter/Sortierungen korrekt (inkl. Save-As-CSV-Schutz bei Nicht-CSV-Quellen) und setzt `is_dirty = True`; „Verwerfen“ löscht die Recovery-Daten sauber; normales Speichern/Beenden hinterlässt keine verwaisten Recovery-Checkpoints.
  4. `cleanup_stale_sessions()` in `temp_store.py` löscht niemals geschützte Recovery-Verzeichnisse; eine extern geänderte/gelöschte Quelldatei wird ehrlich gemeldet statt still korrupt gemischt zu werden.
  5. `sys.excepthook`, `threading.excepthook` und `faulthandler` schreiben Absturzinformationen zuverlässig in `crash.log`; `UserConfig` & `SettingsDialog` persistieren die Auto-Save-Optionen.
  6. Bestehende öffentliche Signaturen in `types.py` und `csv_engine.py` bleiben unverändert (`engine/` `PySide6`-frei, `ui/` `pyarrow`-frei, `locales/de.json` und `locales/en.json` 1:1 synchron); umfassende Engine-, Crash-Simulations- und `pytest-qt`-Tests sowie `pytest` und `ruff check .` laufen grün.

#### Copy-Paste-Prompt für Phase 35b (Absturzsicherheit & Dokument-Wiederherstellung)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 35b: „Absturzsicherheit & Wiederherstellung“) sowie `src/csv_editor/engine/temp_store.py`, `src/csv_editor/engine/csv_engine.py`, `src/csv_editor/engine/user_config.py`, `src/csv_editor/main.py`, `src/csv_editor/ui/main_window.py` und `src/csv_editor/ui/dialogs/settings_dialog.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um! Kein Modul außerhalb von `temp_store.py` darf direkt `pa.OSFile`, `pa.ipc.new_file` oder `pa.ipc.open_file` aufrufen (nutze gekapselte Hilfsmethoden auf `TempStore`). Kopiere niemals unveränderte Multi-GB-Basis-CSVs komplett in den Auto-Save-Ordner. Halte `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei und `locales/de.json` + `en.json` 1:1 synchron.

Aufgabe – Implementiere Phase 35b (Crash-Safety, Delta-Auto-Save & Recovery-Dialog):

1. Engine Recovery-Store (`src/csv_editor/engine/recovery.py`, `temp_store.py`, `csv_engine.py`, `user_config.py`):
   - Erstelle einen persistenten, reboot-sicheren Recovery-Ordner (getrennt vom `TempStore`-Session-Ordner, geschützt vor `cleanup_stale_sessions()`).
   - Implementiere atomare Delta-/Snapshot-Checkpoints (`manifest.json` + serialisiertes `EditOverlay`/Formeln + nur geänderte/erzeugte Sidecar- & RowID-Dateien über `TempStore`, inkl. Größenlimit `autosave_max_mb` und „Neue CSV“-Support).
   - Implementiere PID-sichere Erkennung abgestürzter Sessions (lebende parallele Instanzen ignorieren), Prüfung auf extern geänderte/fehlende Quelldateien, vollständige Wiederherstellung (inkl. Quellformat-Schutz) und sauberes Aufräumen bei normalem Speichern/Beenden.
   - Ergänze `autosave_enabled`, `autosave_interval_seconds` und `autosave_max_mb` in `UserConfig` (inkl. `SettingsDialog`).

2. Laufzeit-Absturzsicherheit (`main.py`, `recovery.py`):
   - Aktiviere `faulthandler` in eine rotierende `crash.log` sowie `sys.excepthook` und `threading.excepthook` mit Best-Effort-Notfall-Checkpoint und verständlicher Fehleranzeige.

3. UI & Tests (`src/csv_editor/ui/dialogs/recovery_dialog.py`, `main_window.py`, `settings_dialog.py`, `locales/*.json`):
   - Integriere periodisches Hintergrund-Auto-Save (`QTimer` + `QThreadPool`, nur bei `is_dirty`) und den LibreOffice-ähnlichen Wiederherstellungs-Dialog beim Start (*Wiederherstellen* / *Verwerfen* / *Später*).
   - Schreibe umfassende Tests (Checkpoint-Erzeugung & Atomarität, simulierte tote vs. lebende PID, Wiederherstellung von Edits/Formeln/Sidecars/RowIDs/Neuem Dokument, Warnung bei extern geänderter Quelldatei, Größenlimit, `cleanup_stale_sessions()`-Schutz, `crash.log`-Hook, `RecoveryDialog` via `pytest-qt`) und führe `pytest` sowie `ruff check .` aus, bis alles grün ist.
```

---

### Phase 36 (Multi-Format-Importer JSON, ~1–1,5 Tage): `.json` & `.jsonl` / NDJSON (Streaming, Array-Pfad & Flattening)

* **Motivation & Ausgangslage:**
  * JSON-Exporte (REST-API-Dumps, Logs, Datenbank-Exporte) liegen in der Praxis entweder als zeilenbasiertes **NDJSON / `.jsonl`** (oft mehrere GB groß) oder als **JSON-Array von Objekten** (`[{...}, {...}]` bzw. `{ "data": { "items": [...] } }`) vor.
  * ArpoGrid soll alle tabellarisch darstellbaren JSON-Dateien speicherschonend öffnen, optional verschachtelte Objekte abflachen (`user.name`) und nicht-tabellarische JSON-Strukturen sauber erkennen und rückmelden.

* **Lösungsdesign & Teilpakete:**
  1. **Streaming-JSON- & NDJSON-Importer (`src/csv_editor/engine/importers/json_importer.py`):**
     * **Format-Erkennung (erste 256 KB):** Unterscheidet automatisch zwischen **NDJSON/JSONL** (mehrere JSON-Objekte zeilenweise) und **Standard-JSON** (Top-Level-Array `[...]` oder verschachteltes Daten-Array wie `data.items`).
     * **NDJSON / `.jsonl`:** Schneller Streaming-Pfad über `pl.scan_ndjson(...).collect_batches(chunk_size=65_536, lazy=True)` bzw. fehlertoleranten zeilenweisen JSON-Fallback (mit `errors="replace"` und Überspringen/Melden kaputter Zeilen) -> `TempStore`.
     * **Standard-JSON (`.json`):** Echter Streaming-Import via **`ijson`** (kein monolithisches `json.loads()` der Gesamtdatei!), sodass auch Multi-GB-JSON-Arrays im Eco-RAM-Budget (`< 750 MB` RSS) bleiben.
     * **Flattening & Schema-Drift:**
       * Konfigurierbare Flattening-Tiefe für verschachtelte Objekte (`a.b.c` mit konfigurierbarem Trenner `.`) sowie Umgang mit eingebetteten Listen (kompakte JSON-String-Darstellung).
       * Automatische Erkennung aller verfügbaren Array-Pfade im Sample (z. B. `root`, `data.items`) für die Auswahl im Import-Dialog; Schema-Scan über die ersten Batches + fehlertolerantes Auffüllen später auftretender Zusatzkeys (kein Datenverlust).
       * **Tabellarisierbarkeits-Prüfung:** Enthält das JSON kein sinnvolles Record-Array (z. B. einzelnes Objekt ohne Liste), wird optional ein 1-Zeilen-Flattening bzw. Key/Value-Modus angeboten oder eine klare Meldung ausgegeben.
  2. **Import-Assistent & UI (`import_wizard.py`, `main_window.py`, `locales/*.json`):**
     * Datei-Filter & Drag-and-Drop um `.json`, `.jsonl`, `.ndjson` erweitern.
     * Im `ImportWizardDialog` JSON-spezifische Optionen anzeigen: **JSON-Array-Pfad** (Dropdown der erkannten Pfade + freie Eingabe), **Verschachtelte Objekte abflachen** (Checkbox / maximale Tiefe) sowie Live-Vorschau der resultierenden Spalten & ersten 100 Zeilen.
     * Gleicher Quellformat-Schutz wie in Phase 35 („Speichern“ -> CSV-Export `<stem>.csv`).

* **Akzeptanzkriterien:**
  1. `.jsonl`/`.ndjson` und `.json` (Top-Level-Arrays sowie verschachtelte Arrays wie `{"records": [...]}`) werden blockweise (`BATCH_SIZE = 65_536`) über `TempStore` gestreamt — ohne `Path.read_text()` oder monolithisches `json.loads()`.
  2. Flattening verschachtelter Objekte (`customer.address.city`), Listen-Serialisierung, Schema-Drift (fehlende/zusätzliche Felder in einzelnen Records) und `all_as_text=True` funktionieren zuverlässig.
  3. Nicht-tabellarische oder syntaktisch defekte JSON-Dateien erzeugen keinen Absturz, sondern eine verständliche, lokalisierte Meldung (DE + EN).
  4. Bestehende öffentliche Signaturen bleiben unverändert (`engine/` `PySide6`-frei, `ui/` `pyarrow`-frei); Tests (inkl. RAM-Streaming-Test mit > 100k Records) sowie `pytest` und `ruff check .` laufen grün.

#### Copy-Paste-Prompt für Phase 36 (Multi-Format-Importer `.json` & `.jsonl`/NDJSON)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 36: „Multi-Format-Importer JSON & NDJSON“) sowie `pyproject.toml`, `src/csv_editor/engine/importers/`, `src/csv_editor/engine/types.py` und `src/csv_editor/ui/dialogs/import_wizard.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um! Lade NIEMALS ganze Dateien monolithisch per `read_text()` oder `json.loads()` in den RAM — streame stets in 65.536-Zeilen-Batches über `TempStore`. Halte `engine/` `PySide6`-frei und `ui/` `pyarrow`-frei.

Aufgabe – Implementiere Phase 36 (Streaming-Import für `.json`, `.jsonl` und `.ndjson`):

1. Engine (`pyproject.toml`, `src/csv_editor/engine/importers/json_importer.py`):
   - Ergänze `ijson` in `pyproject.toml` für echtes JSON-Streaming.
   - Implementiere automatische Erkennung (NDJSON vs. JSON-Array vs. verschachtelter Array-Pfad), Vorschau-Sniffing (inkl. erkannter Array-Pfade), konfigurierbares Objekt-Flattening (`a.b.c`), Listen-Serialisierung, Schema-Drift-Handling und `65_536`-Batch-Streaming in den `TempStore` (`CancelToken`, `ProgressCallback`, `all_as_text`, `trim_whitespace`, `column_types`).
   - Behandle nicht-tabellarisches oder defektes JSON fehlertolerant mit klarer Fehlermeldung.

2. UI & i18n (`import_wizard.py`, `main_window.py`, `locales/de.json`, `locales/en.json`):
   - Erweitere Öffnen-Dialog und Drag-and-Drop um `.json`, `.jsonl`, `.ndjson`.
   - Ergänze im `ImportWizardDialog` die Auswahl für JSON-Array-Pfad und Flattening-Optionen mit sofortiger Live-Vorschau; aktiviere den Save-As-CSV-Schutz.

3. Schreibe umfassende Unit-, Streaming- und `pytest-qt`-Tests (NDJSON, Array-JSON, verschachtelter Pfad, Flattening, Schema-Drift, defektes/nicht-tabellarisches JSON, UI-Vorschau) und führe `pytest` sowie `ruff check .` aus, bis alles grün ist.
```

---

### Phase 37 (Multi-Format-Importer XML, ~1–1,5 Tage): `.xml` (Streaming `iterparse`, Record-Tag-Erkennung & Flattening)

* **Motivation & Ausgangslage:**
  * Viele Fachsysteme, ERP-/Warenwirtschafts-Exporte und Behörden-Schnittstellen liefern tabellarische Daten als **XML** (z. B. `<Export><Item id="1"><Name>...</Name></Item>...</Export>`).
  * XML ist grundsätzlich baumförmig; daher muss der Importer die wiederholten Datensatz-Elemente (Record-Tags) automatisch vorschlagen, dem Nutzer eine Auswahl mit Live-Vorschau bieten und große XML-Dateien mit konstantem RAM streamen.

* **Lösungsdesign & Teilpakete:**
  1. **Streaming-XML-Importer (`src/csv_editor/engine/importers/xml_importer.py`):**
     * **Konstanter RAM via `iterparse` + `elem.clear()`:** Nutzt `xml.etree.ElementTree.iterparse` (Standardbibliothek, 0 Zusatz-Dependencies – optional `lxml` falls vorhanden, aber ohne harte Pflicht) und gibt verarbeitete Teilbäume sofort per `elem.clear()` frei (inkl. XXE-/Entity-Schutz, da `ElementTree` externe Entities standardmäßig nicht auflöst).
     * **Auto-Erkennung von Record-Kandidaten (Sample-Scan):** Analysiert die ersten paar Hundert KB / ersten ~500 Elemente und ermittelt die häufigsten wiederholten Knotenpfade (z. B. `Export/Row`, `Catalog/Product`) als Vorschlag für den Import-Dialog.
     * **Attribut- & Kind-Element-Flattening:**
       * XML-Attribute werden optional als `@attr`-Spalten (bzw. `tag@attr`) übernommen.
       * Verschachtelte Kind-Elemente werden über Pfadnamen (`address/city`) abgeflacht; mehrfach vorkommende Kind-Tags im selben Record werden deterministisch zusammengeführt (z. B. `; `-getrennt oder durchnummeriert).
       * XML-Namespaces (`{http://...}Tag`) lassen sich optional automatisch auf den lokalen Tag-Namen verkürzen (Default: an, damit Spaltennamen lesbar bleiben).
     * **Tabellarisierbarkeits-Prüfung:** Falls keine sinnvolle Record-Struktur existiert (z. B. reines Fließtext-/Dokument-XML), liefert der Sniffer einen klaren Hinweis statt einer unbrauchbaren 1-Zellen-Tabelle.
     * Direktes `65_536`-Batch-Streaming in den `TempStore` mit `CancelToken`, `ProgressCallback`, `all_as_text`, `trim_whitespace` und `column_types`.
  2. **Import-Assistent & UI (`import_wizard.py`, `main_window.py`, `locales/*.json`):**
     * Datei-Filter & Drag-and-Drop um `.xml` erweitern.
     * Im `ImportWizardDialog` XML-spezifische Optionen anzeigen: **Datensatz-Element (Record-Tag)** (Dropdown aller erkannten Kandidaten + freie Pfadangabe), Checkbox **Attribute einbeziehen (`@attr`)**, Checkbox **Namespaces ausblenden**, inkl. sofortiger Live-Vorschau.
     * Gleicher Save-As-CSV-Schutz wie in Phase 35/36 (`<stem>.csv`).

* **Akzeptanzkriterien:**
  1. Datensatzorientierte `.xml`-Dateien (mit Attributen, Namespaces, verschachtelten Kind-Elementen und fehlenden optionalen Tags) werden korrekt erkannt und mit konstantem RAM (`iterparse` + `elem.clear()`) in 65k-Batches in den `TempStore` gestreamt.
  2. Der `ImportWizardDialog` zeigt erkannte Record-Tag-Kandidaten, Attribut-/Namespace-Optionen und eine sofortige Live-Vorschau.
  3. Nicht-tabellarische oder wohlgeformtheitsfehlerhafte XML-Dateien werden sicher abgefangen und verständlich (DE + EN) gemeldet.
  4. Bestehende öffentliche Signaturen bleiben unverändert (`engine/` `PySide6`-frei, `ui/` `pyarrow`-frei); `pytest` und `ruff check .` laufen grün.

#### Copy-Paste-Prompt für Phase 37 (Multi-Format-Importer `.xml`)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 37: „Multi-Format-Importer XML“) sowie `src/csv_editor/engine/importers/`, `src/csv_editor/engine/types.py` und `src/csv_editor/ui/dialogs/import_wizard.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um! Lade NIEMALS ganze XML-Dateien vollständig in den DOM-Speicher — nutze Streaming (`iterparse` mit sofortigem `elem.clear()`) und schreibe in 65.536-Zeilen-Batches in den `TempStore`. Halte `engine/` `PySide6`-frei und `ui/` `pyarrow`-frei.

Aufgabe – Implementiere Phase 37 (Streaming-Import für `.xml`):

1. Engine (`src/csv_editor/engine/importers/xml_importer.py`):
   - Implementiere Record-Tag-Erkennung über ein Anfangs-Sample, optionales Attribut-Flattening (`@attr`), Kind-Element-Flattening (`parent/child`), optionales Namespace-Stripping und speicherschonendes `iterparse`-Streaming (`elem.clear()`) in 65k-Arrow-Batches über `TempStore` (`CancelToken`, `ProgressCallback`, `all_as_text`, `trim_whitespace`, `column_types`).
   - Melde defektes oder nicht-tabellarisches XML sauber und absturzsicher.

2. UI & i18n (`import_wizard.py`, `main_window.py`, `locales/de.json`, `locales/en.json`):
   - Erweitere Öffnen-Dialog und Drag-and-Drop um `.xml`.
   - Ergänze im `ImportWizardDialog` die Record-Tag-Auswahl, Checkboxen für Attribute & Namespaces und sofortige Live-Vorschau; aktiviere den Save-As-CSV-Schutz.

3. Schreibe umfassende Unit-, Streaming- und `pytest-qt`-Tests (Attribute, Namespaces, verschachtelte Elemente, fehlende Tags, ungültiges/nicht-tabellarisches XML, UI-Wizard) und führe `pytest` sowie `ruff check .` aus, bis alles grün ist.
```

---

### Phase 38 (Plattform-Erweiterung & Release, ~1–2 Tage): macOS-Release (`.app` / `.dmg`, macOS-Feinschliff & GitHub-Actions-Build)

* **Motivation & Ausgangslage:**
  * ArpoGrid ist im Backend (`polars`, `pyarrow`, `PySide6`, `psutil`, `python-calamine`, `ijson`, Lockfiles, `pa.OSFile`) bereits weitgehend plattformunabhängig.
  * Ziel dieser Phase ist ein vollwertiges, sauber bedienbares **macOS-Release** (primär Apple Silicon `arm64`, optional Intel `x86_64`) als natives `.app`-Bundle / `.dmg`-Image, reproduzierbar gebaut über GitHub Actions.

* **Lösungsdesign & Teilpakete:**
  1. **macOS-Integration & UX-Feinschliff (`main.py`, `user_config.py`, `main_window.py`, `table_view.py`):**
     * **Finder-Integration (`QFileOpenEvent`):** Eigene `QApplication`-Unterklasse in `main.py` / `main_window.py`, die `QFileOpenEvent` abfängt, damit Doppelklick im Finder, „Öffnen mit ArpoGrid“ und Ziehen einer Datei auf das Dock-Icon (für `.csv`, `.tsv`, `.xlsx`, `.xls`, `.xlsb`, `.ods`, `.json`, `.jsonl`, `.xml`) zuverlässig funktionieren.
     * **Shortcuts, Menüleiste & Modifier-Audit:**
       * `QAction.MenuRole` für *Einstellungen* (`PreferencesRole`), *Beenden* (`QuitRole`) und *Über* (`AboutRole`) sauber setzen, damit das macOS-App-Menü idiomatisch aussieht.
       * Alle `ControlModifier`- / `MetaModifier`-Checks in `table_view.py` (Auto-Fill `copy_only`, Navigation, Mehrfachauswahl) sowie Trackpad-Scrolling und HiDPI/Retina-Darstellung auf macOS-Konventionen (`⌘` / `⌥`) prüfen und ggf. plattformspezifisch abstimmen.
     * **Idiomatischer Config-Pfad (`user_config.py`):** Unter `sys.platform == "darwin"` Standardpfad `~/Library/Application Support/ArpoGrid/config.json` (mit automatischem Fallback/Lesen von `~/.config/ArpoGrid/config.json`, falls bereits vorhanden).
  2. **PyInstaller-macOS-Spec & `.dmg`-Erzeugung (`packaging/macos/`):**
     * PyInstaller-`.spec`-Datei für `ArpoGrid.app` inkl. `Info.plist` (`CFBundleDocumentTypes` für unterstützte Dateiendungen, `NSHighResolutionCapable=True`, Version/Bundle-ID), App-Icon (`.icns`) und korrektem Einbinden von `src/csv_editor/locales/*.json`.
     * Skript zum Erstellen eines sauberen `.dmg`-Images (`hdiutil create`) inkl. `Applications`-Symlink sowie Rauchtest (`ArpoGrid.app/Contents/MacOS/ArpoGrid run --help` + GUI-Starttest).
  3. **Automatisierte GitHub-Actions-Release-Pipeline (`.github/workflows/release-macos.yml`):**
     * Baut auf `macos-14` / `macos-15` (Apple Silicon `arm64`) automatisch bei Release-Tags (`v*`) oder manuellem `workflow_dispatch`: `pytest`, `ruff check`, PyInstaller `.app`-Build, `.dmg`-Erzeugung und Upload als Release-/Workflow-Artefakt.
     * **Optionales Code-Signing & Apple-Notarization (vorbereitet via GitHub Secrets):** Wenn `APPLE_DEVELOPER_ID`, `APPLE_CERT_P12`, `APPLE_ID` / `APPLE_APP_PASSWORD` / `APPLE_TEAM_ID` als Secrets hinterlegt sind, werden `codesign --options runtime` und `xcrun notarytool submit --wait` + `xcrun stapler staple` automatisch ausgeführt; ohne Secrets läuft der Build trotzdem erfolgreich als unsigniertes Community-`.dmg` durch (inkl. dokumentiertem Hinweis für Nutzer in `README.md`).

* **Akzeptanzkriterien:**
  1. `QFileOpenEvent`, macOS-`MenuRole`, Retina/HiDPI und Config-Pfad (`~/Library/Application Support/ArpoGrid/config.json`) sind implementiert und durch Unit-/Mock-Tests abgesichert (auch unter Windows/Linux ausführbar).
  2. Bestehende öffentliche Signaturen in `types.py` und `csv_engine.py` bleiben unverändert (`engine/` `PySide6`-frei, `ui/` `pyarrow`-frei).
  3. PyInstaller-Spec (`ArpoGrid.app`), `.dmg`-Build-Skript und GitHub-Actions-Workflow erzeugen auf einem macOS-Runner ein startfähiges `ArpoGrid.app` / `.dmg` inkl. eingebetteter Sprachdateien (`locales/*.json`) und dokumentierten Dokumenttypen (`Info.plist`).
  4. Optionales Code-Signing & Notarization greift automatisch bei gesetzten Secrets und überspringt sauber, wenn keine Apple-Developer-Credentials konfiguriert sind.
  5. `README.md` dokumentiert die macOS-Installation (inkl. Gatekeeper-Hinweis bei unsignierten Builds sowie `uv`/Homebrew-Alternative); `pytest` und `ruff check .` laufen grün.

#### Copy-Paste-Prompt für Phase 38 (macOS-Release)
```text
Kontext: Lies zuerst `AGENTS.md` und `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 38: „macOS-Release“) sowie `pyproject.toml`, `src/csv_editor/main.py`, `src/csv_editor/engine/user_config.py`, `src/csv_editor/ui/main_window.py` und `src/csv_editor/ui/table_view.py`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um! Halte `src/csv_editor/engine/` komplett frei von `PySide6` und `src/csv_editor/ui/` komplett frei von `pyarrow`.

Aufgabe – Implementiere Phase 38 (macOS-Integration, `.app`/`.dmg`-Packaging & GitHub-Actions-Build):

1. macOS-Feinschliff im Code:
   - Unterstütze `QFileOpenEvent` beim GUI-Start (`main.py` / `main_window.py`) für Finder-Doppelklick und Dock-Drop.
   - Setze korrekte `QAction.MenuRole`-Werte im `MainWindow` und prüfe Modifier-Handling (`ControlModifier`/`AltModifier`) in `table_view.py` auf macOS-Tauglichkeit.
   - Ergänze in `user_config.py` den idiomatischen macOS-Pfad (`~/Library/Application Support/ArpoGrid/config.json` unter `darwin`, inkl. Abwärts-Fallback auf `~/.config/ArpoGrid/config.json`).

2. Packaging & CI-Release (`packaging/macos/`, `.github/workflows/release-macos.yml`, `README.md`):
   - Erstelle eine PyInstaller-Spec für `ArpoGrid.app` (inkl. `Info.plist` mit `CFBundleDocumentTypes` für alle unterstützten Formate, `NSHighResolutionCapable`, gebündelten `locales/*.json`) sowie ein `.dmg`-Build-Skript.
   - Erstelle einen GitHub-Actions-Workflow (`macos-14` / `arm64`), der `pytest`, `ruff check`, `.app`/`.dmg`-Build, Smoke-Tests und optionales `codesign` + `notarytool` (sofern Secrets gesetzt sind) ausführt.
   - Dokumentiere Build & Installation für macOS in `README.md`.

3. Schreibe Tests für den macOS-Config-Pfad, `QFileOpenEvent`-Handling und `MenuRole` und führe `pytest` sowie `ruff check .` aus, bis alles grün ist.
```

---

### Phase 39 (Sicherheits- & Datenintegritäts-Audit-Härtung, ~3–4 Tage): Vollständige Behebung aller Befunde zu Datensicherheit, Datenverlust & stiller Korruption

* **Motivation & Ausgangslage:**
  * Ein tiefes Code-Audit über alle ~50 Engine-, Importer-, UI-, Packaging- und CI-Module (Fokus: **Datenunsicherheit** – sowohl *Security/Vertraulichkeit* als auch *Datenintegrität & Schutz vor Datenverlust*) hat konkrete Sicherheitslücken, Nebenläufigkeits-/Überschreibungsfehler und Fälle stiller Datenkorruption identifiziert.
  * Ziel dieser Phase ist die vollständige, **100 % vertragskonforme** Behebung aller Audit-Befunde (ohne Umbenennung öffentlicher Klassen/Felder/Signaturen in `types.py` oder `csv_engine.py`, `engine/` strikt `PySide6`-frei, `ui/` strikt `pyarrow`-frei) in drei sauber getesteten Teilwellen (**39a → 39b → 39c**).
  * *Abgrenzung:* Persistentes Delta-Auto-Save & Absturz-Wiederherstellung sind bereits separat in **Phase 35b** spezifiziert und werden hier nicht dupliziert.
  * *Produkt-Entscheidung (Export-Rohdatentreue):* **Maximale Rohdatentreue bleibt immer der Standard.** Schutz gegen CSV-/Excel-Formel-Injection (`=`, `+`, `-`, `@`, `\t`, `\r`) wird ausschließlich als **standardmäßig deaktivierte Opt-in-Option** beim Speichern/Exportieren angeboten (`sanitize_formulas: bool = False`).

* **Lösungsdesign & Teilpakete (3 Wellen):**

  #### Teilpaket 39a (Welle 1 / P0 – Kritische Sicherheit, Datenverlust- & Nebenläufigkeitsschutz, ~1–1,5 Tage)
  1. **Ausdrucks-Sandbox & Sicherheitswarnungen härten (`formulas.py`, `recipe.py`, `recipe_panel.py`, `python_calc.py`, `locales/*.json`):**
     * **Keine rohen Module in `eval()`:** In `formulas.py` die rohen Module `pl`, `re` und `datetime` durch eingefrorene Allowlist-Proxies ersetzen (`SafePolarsNamespace` nur mit reinen Ausdrucks-Konstruktoren wie `col`, `lit`, `when`, `coalesce`, `concat_str` – **keine** `os`/`selectors`/`DataFrame`/`LazyFrame`/Datei-/Netzwerk-/Clipboard-I/O-APIs und kein `map_elements`; für Python-Modus nur reine Funktions-Proxies für `re`/`datetime`).
     * **AST-Allowlist:** `_validate_safe_expr_ast()` auf strikte Node-Allowlist umstellen (verbiete `GeneratorExp`, `Lambda`, `NamedExpr`, `format`/`format_map`, Frame-Attribute `gi_frame`/`cr_frame`/`ag_frame`/`tb_frame`/`f_back`/`f_globals`/`f_builtins`/`f_locals` sowie `_BLOCKED_PYTHON_NAMES` auch auf `ast.Attribute`). Sicherheitshinweis in `RecipeCodeWarningDialog` klar formulieren (Vertrauensgrenze = Nutzerfreigabe).
     * **HTML-/RichText- & CLI-Injection schließen:** In `RecipeCodeWarningDialog`, `RecipePanelDialog`, `ImportWizardDialog`, `JaggedRepairDialog`, `ColumnTypeDialog`, `DateFormatDialog` sowie allen `QMessageBox`-/`QToolTip`-Aufrufen mit Dateinamen, Rezeptnamen, Lock-Infos oder Zellinhalten konsequent `html.escape()` (bei HTML-Labels) bzw. `Qt.TextFormat.PlainText` setzen. In `format_code_steps_preview()` ANSI-Escapes (`\x1b[...]`) und Steuerzeichen (`\r`) sichtbar maskieren.
     * **CLI-Copy & Rezept-Dateiname sanitizen (`recipe_panel.py`, `recipe.py`):** In `_build_cli_command()` und `_on_save_template()` `recipe.name` per strikter Dateinamen-Allowlist (`[^A-Za-z0-9._-]`) bereinigen, plattformgerecht quoten (`shlex.quote` / PowerShell-Single-Quotes), `--allow-code` nicht blind vorbefüllen; `Recipe.load()` mit Größenlimit (z. B. 5 MB), `Recipe.save()` atomar (`.part` + `os.replace()`), unbekannte `step.kind` per `ValueError` ablehnen statt still zu ignorieren.
  2. **Datenverlust-Schutz bei Speichern, Abbrechen & Nebenläufigkeit (`main_window.py`, `workers.py`, `csv_engine.py`, `temp_store.py`):**
     * **Filtered-Save + Close/Open/New-Bug schließen (`main_window.py`):** `Strg+S` darf bei aktivem Filter (`visible_rows < total_rows`) die Originaldatei nicht ungeschützt auf den Filterausschnitt verkürzen (bei „Nur gefilterte Zeilen“ zwingend in „Speichern unter“ auf neue Datei verzweigen); `close_after_save` / `on_saved_callback` nur ausführen, wenn das Gesamtdokument tatsächlich gespeichert (`_clean_snapshot` == gespeicherter Snapshot) wurde.
     * **Post-Commit-Cancel-Race & Optimistic Concurrency (`workers.py`, `csv_engine.py`, `main_window.py`):** `raise_if_cancelled()` *nach* `self._fn(...)` in `TaskWorker.run()` entfernen (Abbruch nur *vor* Commit in der Engine). In `CsvEngine._push_snapshot()` / `_commit_with_overlay()` CAS-Prüfung (`self._current_snapshot is source_snapshot` + Dokument-Generation-ID) erzwingen und in allen 12 betroffenen Mutatoren `_pin_snapshot()` bis *nach* dem Commit halten. Eingehende `QFileOpenEvent`/Drop-Events während aktiver Schreib-Tasks sperren/einreihen.
     * **`TempStore`-GC, Spill-Rollback, Reader-Synchronisation & Permissions (`temp_store.py`, `main_window.py`):**
       * Aktive `ManagedIpcWriter`-Ziele und OOC-Scratch-Dateien vor `release_unreferenced()` schützen; `PermissionError` bei `unlink()` unter Windows verzögert aufräumen statt den Commit abzubrechen.
       * In `_spill_in_memory_file_locked()` RAM-Eintrag erst *nach* erfolgreichem Disk-Write+Close entfernen und Cleanup-Fehler im `except`-Block separat abfangen (0 % Risiko eines RAM-Verlusts bei `ENOSPC`/AV-Lock).
       * `ManagedIpcReader` per Lock/Refcounting thread-sicher kapseln; `close_all()` auf gepinnte Reader warten lassen bzw. deterministisch absichern.
       * Session-Temp-Verzeichnisse (`_session_dir`, `_polars_temp_dir`) unter POSIX atomar mit `0o700` anlegen (`tempfile.mkdtemp` / `os.chmod`) und `atexit`-Cleanup registrieren; `csv_editor_crash.log` aus dem geteilten `/tmp` in einen privaten Benutzerordner (`0o600`) verlagern. *(Entscheidung: Stufe A genügt vorerst; optionale Verschlüsselung ruhender Spill-Dateien lässt sich dank zentraler `TempStore`-Kapselung später bei Bedarf sauber nachrüsten.)*
  3. **Spreadsheet-OOM- & ZIP-Bomben-Schutz (`spreadsheet.py`):**
     * Vor `CalamineWorkbook.from_path()` ZIP-Einträge via `zipfile.ZipFile` auf maximale dekomprimierte Gesamt-/Einzelgröße und Kompressionsrate prüfen sowie Worksheet-Dimensionen (`<dimension ref="..."/>` / Zellspannweite) gegen Sparse-Matrix-Bomben (`A1` + `XFD1048576`) validieren; `_preview_cache` nach Byte-/Zellzahl begrenzen und doppeltes Sheet-Laden bei `sheet_name=None` beseitigen.
  4. **CI-Script-Injection sofort schließen (`.github/workflows/release.yml`):**
     * `inputs.release_version` ausschließlich über `env:` übergeben und streng gegen `^[0-9A-Za-z._-]+$` validieren; `permissions: contents: read` auf Top-Level und `contents: write` nur im Job `publish-release`; `secrets: inherit` durch explizite Secret-Liste ersetzen.

  #### Teilpaket 39b (Welle 2 / P1 – Stille Datenkorruption & Export-/Locking-Integrität eliminieren, ~1–1,5 Tage)
  1. **Exakte IDs, Zahlen, Daten, Text- & Formel-Integrität (`importer.py`, `numbers.py`, `dates.py`, `mojibake.py`, `operations.py`, `formulas.py`, `_autofill.py`, `_arrow_utils.py`, `overlay.py`):**
     * **>53-/64-Bit-ID-Schutz:** Ganzzahlen außerhalb `[INT64_MIN, INT64_MAX]` bei Typ-Inferenz/`"number"` niemals still zu `Float64` runden (als `String` erhalten); Gang-1 `column_types="number"` direkt über `Int64`-Parser statt `Float64`-Roundtrip; `Int64 -> Float64`-Aufweitung bei Werten `|v| > 2^53` vermeiden; in `_autofill.py` Ganzzahlreihen mit Python-`int` berechnen und pauschales `round(val, 10)` entfernen; `infer_arrow_type_from_sample()` bei gemischtem `bool` + Zahl zu `pa.string()` statt `0`/`1`.
     * **Zahlenkonvertierung (`numbers.py`):** Tausender-/Dezimaltrennzeichen spaltenbasiert auflösen (verhindert Faktor-1.000-Verfälschung bei `"1,000"`/`"1.000"`); Python-Unterstrich-Literale (`"2024_01"`) ablehnen; fehlende `pa.types.is_string`-Prüfung bei Batch-1+ `target_type="number"` + `keep_text` ergänzen; `live_phys_mask` berücksichtigen (gelöschte Zeilen dürfen Konvertierung nicht sabotieren); `try_parse_float()` gegen `"1.2,5"` härten.
     * **Datumskonvertierung (`dates.py`, `_formula_dates.py`):** Spaltenweite DMY-vs.-MDY-Erkennung statt zeilenweiser Vertauschung; Zeitzonen-Offsets nach UTC normalisieren oder kennzeichnen; `changed_count` auch bei `keep_unparsed=False` korrekt zählen; `unix_ts` für s/ms/µs/ns und `inf`/`nan` absichern; Excel-1900-Serial `1..59` korrigieren.
     * **Anti-Mojibaker, Replace All & Formeln:** In `mojibake.py:_is_improvement()` mindestens `new_exp >= orig_exp` und plausible Ziel-Codepoints fordern (kein Korruptieren von `'heiß“'`, `'Spaß…'`, `'groß–klein'`); in `operations.py:1255` bei case-insensitivem Literal-Replace `$` → `$$` escapen; in `formulas.py` den `1 + 1e-12`-Rundungshack entfernen, `ROUNDUP`/`ROUNDDOWN`-Float-Kanten fixen, `FormulaCompiler` bei Nicht-`CellRefNode`-Kriterien in `COUNTIF`/`SUMIF`/`AVERAGEIF` korrekt behandeln, `only_visible=False` konsistent auf `unfiltered_snap` auswerten und `calc_parser.py` gegen tiefe Rekursion / >4300-stellige Literale / `DATE(1e20;1;1)` absichern.
  2. **CSV-Sniffer, Importer & Multi-Format-Importer (`sniffer.py`, `importer.py`, `json_importer.py`, `xml_importer.py`, `spreadsheet.py`, `importers/__init__.py`):**
     * Bei explizitem `line_terminator` nicht nur die ersten 64 KB prüfen; PyArrow Gang-1 `time32`/`inf`/`nan`-Mutationen unterbinden; in `sniffer.py` CP1250/CP1251/etc. nicht pauschal auf `cp1252` überschreiben, `final=(not is_truncated)` setzen und `advance_quote_state()` / Explicit-EOL-`O(N²)`-Pufferung fixen.
     * **JSON:** `ijson(..., use_float=False)` (behebt `uint64 >= 2^63`-Crash & Dezimalverlust), Flatten-Key-Kollisionen disambiguieren, iteratives Flattening + Tiefen-/Größenlimits für `"$"`-Root/NDJSON-Zeilen, robuste `.jsonl`-Erkennung bei defekter Zeile 1, Encoding-/NUL-Diagnostik durchreichen.
     * **XML:** Expat-DTD-/Entity-Handler strikt sperren (`XmlImportError`), Mixed-Content `child.tail` & leere Wiederholungs-Slots erhalten, iteratives Flattening + Limits, Diagnostik durchreichen.
     * **Spreadsheet:** `_MAX_EXACT_INT_FLOAT = float(1 << 53)`, Hinweis auf fehlende/fehlerhafte Formel-Caches in `ImportDiagnostics`, Vorschau-/Import-Spaltenindex-Konsistenz und endungslose `.xls`-Dateien korrekt zulassen.
  3. **Atomarer Export, Formel-Injection Opt-in & `file_lock.py` (`exporter.py`, `types.py`, `export_dialog.py`, `file_lock.py`, `main_window.py`):**
     * **CSV-Export (`exporter.py`):** Optionale `sanitize_formulas: bool = False` in `CsvExportConfig` (Standard `False` = 100 % Rohdatentreue!) + entsprechende Opt-in-Checkbox im `ExportDialog`; bei `os.fsync()` nur `EINVAL`/`ENOTSUP`/`EROFS` ignorieren (niemals `EIO`/`ENOSPC`); POSIX-Dateirechte erhalten & Symlinks auflösen; Elternverzeichnis-`fsync()` unter POSIX; `QUOTE_NONE`-/Escapechar-Parität mit Importer herstellen.
     * **Kooperatives Locking (`file_lock.py`):** Atomarer Heartbeat (`.part` + `os.replace()`, `O_NOFOLLOW`, 64-KB-Leselimit); Token-Mismatch invalidiert `_lock_path` und `check_foreign_lock()`/`acquire()` prüfen immer gegen Disk; Stale-Takeover-TOCTOU entschärfen; Fingerprint *vor* Import erfassen und unmittelbar vor `os.replace()` erneut prüfen; alten Lock erst nach erfolgreichem Laden freigeben.

  #### Teilpaket 39c (Welle 3 / P2 – UI-/Clipboard-Härtung, Eco-RAM-Stabilität & CI/Packaging-Hygiene, ~1 Tag)
  1. **UI-Schutz, `[Read-Only]`, Viewport-Model & Clipboard (`main_window.py`, `export_dialog.py`, `table_model.py`, `table_view.py`, `_editing.py`, `jagged_repair.py`, `mojibake_repair.py`, `jagged_repair_dialog.py`):**
     * Zentrales `[Read-Only]`-Gate im `VirtualCsvTableModel` (`flags()`, `setData()`) und allen mutierenden Aktionen in `MainWindow`/`CsvTableView`.
     * Überschreib-Bestätigung im `ExportDialog` (wenn Datei existiert) und in der Rezept-Dropzone; `_current_file` & Lock bei Teil-Export (`only_visible=True`) unverändert lassen; Warnung vor `Strg+S` bei `skip_rows > 0` oder Import-Integritätswarnungen; Weg-2-Jagged-Repair nach Laden als `is_dirty = True` markieren; `_on_exported()` gegen den tatsächlich exportierten Snapshot prüfen.
     * `table_model.py`: `_generation` in `setData()` erhöhen; `_header_tooltips` in `_apply_materialized_edit()` aktualisieren (`IndexError`-Fix); Cache-Miss-`EditRole` gegen versehentliches Überschreiben mit `""` schützen.
     * `table_view.py` / `_editing.py`: `Ctrl+Arrow` frei von GUI-Aufrufen auf Worker-Threads halten; einspaltige Leerzellen beim TSV-Paste erhalten; Paste respektiert ausgeblendete Spalten; `\x00` beim Paste bereinigen; disjunkte `delete_cells_shift`-Selektionen korrekt behandeln (keine Bounding-Box-Löschung unselektierter Zellen); `copy_selection()` nach Zellanzahl begrenzen/asynchronisieren; Dialog-Worker beim Schließen sauber abbrechen.
     * Weg 1A/1B in `jagged_repair.py`: `_is_empty_cell` statt `is not None` und `cur_overlay`-Typen respektieren.
  2. **Out-of-Core-Stabilität, ReDoS & Hygiene (`_out_of_core.py`, `temp_store.py`, `overlay.py`, `operations.py`, `user_config.py`, `.github/workflows/*`, `packaging/*`):**
     * Multi-Pass-Fan-In-Limit für `_merge_sorted_runs_to_row_ids()` + LRU-Handle-Cap für `TempStore._open_readers` + `glob=False` bei `pl.scan_ipc()` + volle 200er-Stichprobe für `run_merge`-Datumserkennung.
     * Instanz-sicheres `POLARS_TEMP_DIR`-Management ohne gegenseitiges Löschen paralleler Instanzen; `memory_custom_budget_mb` im `"turbo"`-Modus gegen `safe_avail` absichern; `overlay.py:columns_exceeding()` auf `physical_edit_count()` umstellen + `pa.large_string()` unterstützen + Multi-Column-Promotion-Cleanup.
     * ReDoS- & Backtracking-Abdeckungen (Stufen-/Timeout-/Cancel-Checks in `operations.py`, `jagged_repair.py`, Calc-`SEARCH` & Multi-Arg-`_stream_range_values`); `Batch`-Konsistenz bei Filter + Overlay und `Boolean`-String-Parität (`"True"`/`"False"`).
     * `user_config.py`: `_is_text_encoding` prüfen, `delimiter != quote_char` erzwingen, Windows-`os.replace`-Retry & `0o600`.
     * **CI & Packaging:** Alle GitHub Actions auf volle 40-stellige Commit-SHAs pinnen, `uv sync --frozen --extra dev`, `ARPOGRID_RELEASE_VERSION`/`ARCH` validieren (`-LiteralPath` in PowerShell), kaputtes Smoke-Test-Rezeptschema (`"kind": "trim"`, `"cols"`) in allen 3 Build-Skripten reparieren, UTF-8-ohne-BOM + Pfad-Quoting in `build_windows.ps1`, `trap`-Cleanup & Keychain-Profil in macOS-Signing, `run.sh` auf LF normalisieren und untracked `src/csv_editor.zip` entfernen / `.gitignore` ergänzen.

* **Akzeptanzkriterien:**
  1. **Security-Regressionstests:** Alle verifizierten Sandbox-Escapes (`pl.os`, `pl.selectors.builtins`, `pl.read_csv`/`write_csv`, `datetime.sys`, `re.enum.bltns`, `gi_frame`, `str.format`), HTML-Injection in `RecipeCodeWarningDialog`, CLI-Command-Injection, Spreadsheet-ZIP-/Sparse-Matrix-Bomben und XML-DTD-Entitäten werden deterministisch blockiert.
  2. **Datenverlust- & Concurrency-Tests:** Filtered-Save beim Schließen verliert keine Zeilen; Post-Commit-Cancel und überlappende Worker/`QFileOpenEvent` führen zu keiner Datei-Verwechslung oder stillen Edit-Verlusten; `TempStore`-GC schützt aktive Writer, fehlgeschlagener Disk-Spill erhält die RAM-Kopie, Session-Temp-Ordner haben unter POSIX `0o700`.
  3. **Datenintegritäts-Tests:** >53-/64-Bit-IDs, `1,000`/`1.000`, `"2024_01"`, US-vs.-DE-Datumsspalten, `'heiß“'`/`'Spaß…'` im Anti-Mojibaker, case-insensitives Literal-Replace mit `"$100"`, `ROUND(1e12; 0)`, `COUNTIF($A:$A; ">" & B1)`, JSON-`uint64`/Flatten-Kollisionen, XML-`child.tail`, einspaltige Leerzellen-Pastes sowie ausgeblendete Spalten bleiben 100 % verlust- und verfälschungsfrei.
  4. **Export-Rohdatentreue:** `CsvExportConfig.sanitize_formulas` ist standardmäßig `False` (unveränderte Rohdaten bei `Strg+S` und Default-Export); nur bei bewusstem Opt-in im `ExportDialog` werden Formelpräfixe mit `'` neutralisiert.
  5. **Vertrags- & Architektur-Treue:** Keine bestehenden öffentlichen Klassen/Felder/Methodensignaturen in `types.py` oder `csv_engine.py` umbenannt; `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei, `locales/de.json` und `locales/en.json` 1:1 synchron; `uv run ruff check .`, `uv run mypy` und `uv run pytest` laufen komplett grün.

#### Copy-Paste-Prompt für Phase 39a (Welle 1 / P0 – Security, Save/Cancel-Safety, TempStore & Spreadsheet-Schutz)
```text
Kontext: Lies zuerst `AGENTS.md`, `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 39 – Teilpaket 39a) sowie `src/csv_editor/engine/formulas.py`, `src/csv_editor/engine/recipe.py`, `src/csv_editor/engine/csv_engine.py`, `src/csv_editor/engine/temp_store.py`, `src/csv_editor/engine/importers/spreadsheet.py`, `src/csv_editor/ui/workers.py`, `src/csv_editor/ui/main_window.py`, `src/csv_editor/ui/dialogs/recipe_panel.py`, `src/csv_editor/ui/dialogs/python_calc.py` und `.github/workflows/release.yml`.
WICHTIG: Benenne KEINE bestehenden öffentlichen Klassen, Felder oder Methodensignaturen in `types.py` oder `csv_engine.py` um! Halte `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei und `locales/de.json` + `en.json` 1:1 synchron.

Aufgabe – Implementiere Teilpaket 39a (P0-Sicherheits- & Datenverlust-Härtung):

1. Sandbox, Warning-UI & Rezepte:
   - Ersetze rohe `pl`/`re`/`datetime`-Module in `formulas.py` durch eingefrorene Allowlist-Proxies (keine Datei-/OS-/Builtins-Exposition) und härte `_validate_safe_expr_ast()` (Node-Allowlist, Frame-/Format-Sperre, `_BLOCKED_PYTHON_NAMES` auch auf Attributen).
   - Schließe HTML-/RichText-Injection in `RecipeCodeWarningDialog`, `RecipePanelDialog`, Wizard-/Reparatur-Dialogen, `QMessageBox` und `QToolTip` (`html.escape` bzw. `PlainText`) sowie ANSI-Spoofing in `format_code_steps_preview()`.
   - Sanitize `recipe.name` in `_build_cli_command()` & `_on_save_template()`, entferne automatisches `--allow-code` bei fremden Rezepten, begrenze `Recipe.load()` in der Größe, mache `Recipe.save()` atomar und werfe `ValueError` bei unbekanntem `step.kind`.

2. Save-, Cancel-, Concurrency- & TempStore-Schutz:
   - Verhindere Datenverlust bei Filtered-Save + Close/Open/New/Sprachwechsel in `main_window.py` (kein stilles Überschreiben der Hauptdatei auf Filterausschnitt, kein Schließen bei unvollständigem Save).
   - Behebe die Post-Commit-Cancel-Race in `workers.py`, ergänze CAS-/Dokument-Generations-Prüfung & vollständiges Snapshot-Pinning beim Commit in `csv_engine.py` und serialisiere eingehende `QFileOpenEvent`/Drop-Events während aktiver Schreib-Tasks.
   - Schütze aktive `ManagedIpcWriter`/Scratch-Dateien vor `TempStore.release_unreferenced()`, mache `_spill_in_memory_file_locked()` rollback-sicher (RAM-Eintrag erst nach erfolgreichem Disk-Write entfernen), synchronisiere `ManagedIpcReader`, setze `0o700` + `atexit`-Cleanup auf Session-Temp-Ordner und verlagere `csv_editor_crash.log` in einen privaten Benutzerordner (`0o600`).

3. Spreadsheet-DoS & CI-Injection:
   - Prüfe ZIP-Größe/Kompressionsrate und Worksheet-Dimensionen vor `CalamineWorkbook.from_path()` gegen ZIP- und Sparse-Matrix-Bomben; begrenze `_preview_cache` und vermeide doppeltes Sheet-Laden.
   - Behebe die Bash-/GITHUB_OUTPUT-Injection und zu breiten `permissions`/`secrets: inherit` in `.github/workflows/release.yml`.

4. Schreibe gezielte Sicherheits- und Concurrency-Regressionstests und führe `ruff check .`, `mypy` und `pytest` aus, bis alles grün ist.
```

#### Copy-Paste-Prompt für Phase 39b (Welle 2 / P1 – Datenintegrität, Importer, Export Opt-in & Locking)
```text
Kontext: Lies zuerst `AGENTS.md`, `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 39 – Teilpaket 39b) sowie `src/csv_editor/engine/importer.py`, `src/csv_editor/engine/sniffer.py`, `src/csv_editor/engine/numbers.py`, `src/csv_editor/engine/dates.py`, `src/csv_editor/engine/mojibake.py`, `src/csv_editor/engine/operations.py`, `src/csv_editor/engine/formulas.py`, `src/csv_editor/engine/calc_parser.py`, `src/csv_editor/engine/_formula_dates.py`, `src/csv_editor/engine/_autofill.py`, `src/csv_editor/engine/_arrow_utils.py`, `src/csv_editor/engine/exporter.py`, `src/csv_editor/engine/file_lock.py` und `src/csv_editor/engine/importers/`.
WICHTIG: Maximale Rohdatentreue bleibt immer Standard (`CsvExportConfig.sanitize_formulas: bool = False`, im Export-Dialog deaktiviertes Opt-in). Keine bestehenden öffentlichen Signaturen brechen; `locales/de.json` + `en.json` 1:1 synchron halten.

Aufgabe – Implementiere Teilpaket 39b (Datenintegritäts-, Parser-, Export- & Locking-Fixes):

1. IDs, Zahlen, Daten, Mojibake, Replace & Formeln:
   - Schütze >53-Bit- und >64-Bit-IDs gegen stille `Float64`-Rundung (`importer.py`, `numbers.py`, `_autofill.py`, `overlay.py`, `_arrow_utils.py`); behebe `bool`+Zahl-Koerzion in `infer_arrow_type_from_sample()`.
   - Behebe Faktor-1.000-Fehler (`"1,000"`/`"1.000"`), Python-Unterstrich-Literale (`"2024_01"`), Batch-1+-`ArrowInvalid`-Crash und gelöschte Zeilen (`live_phys_mask`) in `numbers.py` sowie spaltenweite DMY/MDY-Erkennung, Zeitzonen, `changed_count` und `unix_ts`/Excel-Serial-`1..59` in `dates.py`/`_formula_dates.py`.
   - Fixe `mojibake.py:_is_improvement()` (kein Korruptieren valider deutscher UTF-8-Zeichen wie `'heiß“'`), `$`-Escaping bei case-insensitivem Literal-`replace_all_op`, `ROUND`-Nudge/`ROUNDUP`-Float-Bug, `COUNTIF`/`SUMIF`/`AVERAGEIF` mit Ausdrucks-Kriterien, `only_visible=False`-Konsistenz und `calc_parser.py`-Rekursions-/Ziffern-/`DATE()`-Crashes.

2. CSV-, JSON-, XML- & Spreadsheet-Importer:
   - Behebe 64-KB-Präfix-Blindheit bei expliziten EOLs, PyArrow-`time32`/`inf`/`nan`-Mutationen, Sniffer-CP1250/CP1251→CP1252-Override, `final=False` bei kurzen Dateien und Explicit-EOL-Quote-State/`O(N²)`-Pufferung.
   - Umstellung `json_importer.py` auf `use_float=False`, Flatten-Kollisionsschutz, iterative/begrenzte Verarbeitung & Diagnostik; in `xml_importer.py` Expat-DTD/Entity-Sperre, `child.tail`- & Leer-Slot-Erhalt; in `spreadsheet.py` `_MAX_EXACT_INT_FLOAT = float(1 << 53)`, Formel-/Fehler-Diagnostik & endungslose `.xls`-Freigabe.

3. Atomarer Export & Locking:
   - Ergänze optionales `sanitize_formulas: bool = False` in `CsvExportConfig` + deaktivierte Opt-in-Checkbox im `ExportDialog`; verschlucke keine `EIO`/`ENOSPC`-`fsync`-Fehler, erhalte POSIX-Rechte/Symlinks, ergänze Dir-`fsync` und kläre `QUOTE_NONE`-Parität.
   - Härte `file_lock.py` (atomarer Heartbeat mit `O_NOFOLLOW`/64-KB-Limit, Disk-Prüfung bei `check_foreign_lock`/`acquire`, Stale-TOCTOU, Fingerprint vor Import & vor `os.replace()`).

4. Schreibe gezielte Regressionstests für alle behobenen Korruptionsfälle und führe `ruff check .`, `mypy` und `pytest` grün aus.
```

#### Copy-Paste-Prompt für Phase 39c (Welle 3 / P2 – UI-/Clipboard-Härtung, Eco-OOC-Stabilität & CI/Packaging)
```text
Kontext: Lies zuerst `AGENTS.md`, `IMPLEMENTATION_PLAN.md` (Abschnitt 5, Phase 39 – Teilpaket 39c) sowie `src/csv_editor/ui/main_window.py`, `src/csv_editor/ui/table_model.py`, `src/csv_editor/ui/table_view.py`, `src/csv_editor/ui/dialogs/export_dialog.py`, `src/csv_editor/ui/dialogs/mojibake_repair.py`, `src/csv_editor/ui/dialogs/jagged_repair_dialog.py`, `src/csv_editor/engine/_editing.py`, `src/csv_editor/engine/jagged_repair.py`, `src/csv_editor/engine/_out_of_core.py`, `src/csv_editor/engine/overlay.py`, `src/csv_editor/engine/temp_store.py`, `src/csv_editor/engine/user_config.py`, `packaging/` und `.github/workflows/`.
WICHTIG: Keine bestehenden öffentlichen Signaturen brechen; `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei, `locales/de.json` + `en.json` 1:1 synchron.

Aufgabe – Implementiere Teilpaket 39c (UI-, Clipboard-, OOC- & CI/Packaging-Härtung):

1. UI, `[Read-Only]`, Model & Clipboard:
   - Setze `[Read-Only]` zentral in `VirtualCsvTableModel` und allen mutierenden Aktionen durch; ergänze Überschreib-Bestätigung in `ExportDialog` & Rezept-Dropzone; bewahre `_current_file`/Lock bei Teil-Export (`only_visible=True`); warne bei `Strg+S` nach `skip_rows > 0` / Import-Integritätswarnungen; markiere Weg-2-Jagged-Repair als dirty; prüfe `_on_exported` gegen den tatsächlich exportierten Snapshot.
   - Fixe `table_model.py` (`_generation` in `setData()`, `_header_tooltips` in `_apply_materialized_edit()`, Cache-Miss-`EditRole`-Schutz), `table_view.py` (`Ctrl+Arrow`-Thread-Safety, Zelllimit/Async für `copy_selection`, disjunkte `delete_cells_shift`-Selektionen), `_editing.py` (einspaltige Leerzellen-Paste, ausgeblendete Spalten, `\x00`-Bereinigung, `np.bool_`-Maske in `delete_visual_rows_op`), Dialog-Worker-Lifecycle und `jagged_repair.py` Weg 1A/1B (`_is_empty_cell` & Overlay-Typen).

2. Out-of-Core, ReDoS & Config:
   - Begrenze Fan-In im `_out_of_core.py`-`run_merge` (Multi-Pass) + LRU-Cap für `TempStore._open_readers` + `glob=False` bei `pl.scan_ipc` + volle 200er-Sample-Größe; mache `POLARS_TEMP_DIR` mehrinstanzsicher; kappe `memory_custom_budget_mb` sicher an `safe_avail`; nutze `physical_edit_count()` & `pa.large_string()` in `overlay.py`; ergänze ReDoS-/Backtracking-/Multi-Arg-Range-Schutz und `user_config.py`-Validierung (`_is_text_encoding`, `delimiter != quote_char`, Windows-Retry).

3. CI & Packaging:
   - Pinne alle GitHub Actions auf volle 40-Zeichen-Commit-SHAs, nutze `uv sync --frozen --extra dev`, validiere `ARPOGRID_RELEASE_VERSION`/`ARCH` (`-LiteralPath` in PowerShell), korrigiere das Smoke-Test-Rezeptschema (`"kind": "trim"`, `"cols"`), UTF-8-ohne-BOM & Pfad-Quoting in `build_windows.ps1`, `trap`-Cleanup & Keychain-Profil beim macOS-Signing, normalisiere `run.sh` auf LF und bereinige `src/csv_editor.zip` / `.gitignore`.

4. Schreibe/ergänze alle zugehörigen Engine- und `pytest-qt`-Tests und führe `ruff check .`, `mypy` und `pytest` grün aus.
```

---

### Phase 40 (Performance- & Speicher-Audit-Optimierung, ~4–5 Tage): Beseitigung von I/O-, CPU-, `O(N²)`-, RAM-Engpässen & Phase-39-Regressionen für 1M–10M+ Zeilen & 50–200 Spalten

> **Status:** `40a` (`28befb6`), `40b` (`dc22ff4`), `40c` (`c2313d1`), `40d` (`0e0029a`) und `40e` **abgeschlossen** (Phase 40 vollständig abgeschlossen). Bereinigter & abgestimmter Post-Phase-39-Plan (abgeglichen gegen Commit `7217cea` + Hotfixes für `cut_selection()`-Async-Race & `dates.py`-TZ-5,6×-Regression bereits umgesetzt & per Tests verifiziert). Durch Phase 39 bereits erledigte Audit-Punkte wurden entfernt.
> **Hinweis für ausführende Agenten:** Gemäß `AGENTS.md` Abschnitt 3 nur die beim jeweiligen Teilpaket genannten **Relevante Dateien** (große Dateien >500 Zeilen gezielt per Symbolsuche) und den passenden Abschnitt in `docs/phase40_performance_audit.md` lesen; keine Research-Subagents; erst `Ziel-Tests` grün, am Ende einmalig `ruff check .`, `mypy` und die volle `pytest`-Testsuite.

* **Verbindliche Architektur-Entscheidungen für Phase 40 (abgestimmt):**
  1. **Breite Basis-Tabellen (40a):** `TempStore.get_columns_batch()` wird **immer** eingeführt; zusätzlich werden neu importierte Basis-Tabellen ab **`> 32` Spalten** in **16-Spalten-Gruppen** (separate IPC-Dateien pro Gruppe, bestehender `ColumnRef`-Vertrag bleibt 100 % unverändert) gespeichert.
  2. **`IF`/`IFERROR`/`IFS`-Typ-Semantik (40c):** `"any"` + `"str"` werden immer als `pl.String` vektorisiert; gemischtes `"num"` + `"str"` (z. B. `=IFERROR(A1/B1; "")`) wird über ein Flag `allow_string_coercion=True` im **Bulk-/Sidecar-Modus** (`apply_expression_column_op` & großes `auto_fill > 10k`, wo Arrow ohnehin auf `pa.string()` aufweitet) als `pl.String` kompiliert, während kleine Overlay-Einzelzellen 100 % exakte gemischte Python-Typen behalten.
  3. **Eco-Out-of-Core-Dedup & sortierter Spill-Export (40b & 40d):** `eco`-Deduplizierung nutzt **Hash-Partitionierung** (`hash(keys) % P` in `<= 24 MB` `TempStore`-Partitionen mit exaktem `__seq__`-Erhalt für `keep="first"/"last"`); sortierter Multi-GB-Spill-Export nutzt **gebucketete sequenzielle Passes** (bzw. Polars `scan_ipc` + `sink_csv` im Clean-UTF-8-Fall ohne Overlay).
  4. **UI-`PageCache` & Explicit-EOL-Prüfung (40b & 40e):** `PageCache` nutzt ein **horizontales Spalten-Fenster** (sichtbare + Frozen Columns + `±8` Spalten Puffer) plus ein hartes **Byte-Cap (`48 MB` `eco` / `192 MB` `auto`/`turbo`)**; `_file_has_strict_eol_mismatch()` behält den C-Speed-1-MB-Binary-Scan, erhält aber `CancelToken`, `str.find()`-Sprünge und Ergebnis-Caching für Gang-2 (kein doppelter Vollscan).

* **Gemessene Post-Phase-39 Baseline-Engpässe (Referenzziele):**
  * `TempStore.get_column_batch()` RAM-Hit auf Windows: `1,2–4,5 ms` / Call (durch `Path.resolve()`) → **Ziel `< 20 µs`**.
  * 30-Spalten-Export (`eco`, 2 Batches): `60` Disk-Reads statt `2` (30×–200× Amplifikation bei `use_cache=False`); Export-Durchsatz `6–20 MB/s` → **Ziel `disk_reads == num_batches` & `> 200 MB/s`**.
  * `read_row_ids_slice()` beim Scrollen (`eco`): `20` ungecachte Disk-Reads für 10 Pages im selben Batch → **Ziel `1` gecachter Read**.
  * Datumskonvertierung (`dates.py`, `auto_dmy`, 65k Batch): nach Hotfix `1.197 ms` (vorher `9.046 ms`) → **Ziel `< 30 ms`** via Short-Circuit (~1,8–4 s / 10M).
  * Calc-Formeln auf Default-`all_as_text=True`-Spalten (`=A1+B1`, `=ROUNDUP(...)`, `=IF(A1="x"; B1; "y")`, `=IFERROR(A1/B1; "")`): aktuell Minuten bis Row-by-Row-Fallback → **Ziel `< 1–5 s` / 10M** und `try_compile(...) is not None`.

* **Arbeitspakete (empfohlene Reihenfolge: `40a` → `40b` → `40c` → `40d` → `40e`):**

  #### Teilpaket 40a (P0, ~1 Tag – `TempStore`, Lock-Contention, Row-ID-Caching, 16er-Spaltengruppen & Overlay-Budgets) — **abgeschlossen (`28befb6`)**
  * **Relevante Dateien:** `docs/phase40_performance_audit.md` (`## 40a`), `src/csv_editor/engine/temp_store.py`, `exporter.py`, `_arrow_utils.py`, `csv_engine.py`, `overlay.py`, `importer.py`, `operations.py`, `_autofill.py`, `_out_of_core.py`.
  * **Ziel-Tests:** `tests/test_phase40a_storage_and_io.py`, `tests/test_adaptive_cache.py`, `tests/test_concurrent_access.py`, `tests/test_memory_and_scale.py`.
  1. **`Path.resolve()`-Cache in `TempStore` (`temp_store.py`):**
     * Kanonische Pfade aus `next_path()` direkt ohne wiederholte Win32-`path.resolve()`-Syscalls über einen internen `_resolved_cache: dict[Path, Path]` (bzw. Fast-Path-Check in `_in_memory_files`/`_spilled_files`) auflösen; Cache-Einträge in `remove_file()`/`release_unreferenced()`/`close_all()` mitbereinigen.
  2. **Multi-Column-Batch-Read (`temp_store.py`, `exporter.py`, `operations.py`, `_autofill.py`):**
     * `TempStore.get_columns_batch(path, batch_idx, col_names, *, use_cache=True) -> list[pa.Array]` implementieren, das pro `(path, batch_idx)` genau **1×** `ipc_reader.get_batch(batch_idx)` ausführt (und `_managed._io_lock` respektiert!) und alle angefragten Spalten extrahiert.
     * Alle Multi-Column-Batch-Leser in `exporter.py` (`read_columns_as_polars_frame`, `read_columns_for_physical_ids`) und Call-Sites in `operations.py`/`_autofill.py` auf `get_columns_batch()` umstellen.
  3. **`TempStore._lock` & Phase-39-Reader-Drain entkoppeln (`temp_store.py`, `csv_engine.py`):**
     * `get_memory_status()` non-blocking machen (gecachete Zähler / `acquire(blocking=False)`), damit `_ram_timer` niemals den UI-Thread inkl. ProgressDialog-Abbrechen blockiert.
     * Disk-Spills in `_spill_in_memory_file_locked()` zweistufig außerhalb des globalen Locks schreiben (Eintrag schützen, LZ4-Write ohne Lock, danach unter Lock committen); nach größeren Spills/Evictions `pa.default_memory_pool().release_unused()` aufrufen.
     * **Per-File-Refcounting statt globalem `_active_reader_ops`:** `ManagedIpcReader.get_batch()` darf nicht zweimal das globale `TempStore._lock` gegen laufende Spills blockieren, und `close_reader()` darf in `_gc_temp_store()` (unter `CsvEngine._lock`) niemals bis 5 s auf unbeteiligte Reader warten; `MAX_OPEN_READERS`-Eviction darf nur Reader mit `refcount == 0` schließen (und bei Re-Open transparent neu öffnen statt `RuntimeError`).
  4. **Row-ID-Zugriffe cachen (`exporter.py`, `_arrow_utils.py`, `temp_store.py`):**
     * `batch0_rows: int | None` lazy auf `ManagedIpcReader` cachen; `read_row_ids_slice()` & `read_row_ids_slice_numpy()` über `TempStore`-Block-Cache (`get_column_batch(..., "row_id", use_cache=...)`) statt direktem uncached `reader.get_batch()` leiten.
     * `resolve_visual_rows()` (`_arrow_utils.py`) auf NumPy-Indexing (`col.to_numpy(zero_copy_only=False)[offs]`) umstellen.
  5. **16-Spalten-Gruppen für breite Tabellen, koordinierte Budgets & Overlay-Promotion (`importer.py`, `temp_store.py`, `_out_of_core.py`, `overlay.py`, `_arrow_utils.py`):**
     * Basis-Tabellen mit **`num_cols > 32`** in Gang-1 und Gang-2 beim Import automatisch in **16-Spalten-Gruppen** (`base_g0_XXXX.arrow`, `base_g1_XXXX.arrow`, …) schreiben (`ColumnRef.ipc_path` zeigt pro Spalte auf ihre Gruppe; deterministisches Abort-/Cleanup bei Fehler/Cancel; Schema-Widening betrifft nur noch die jeweilige 16er-Gruppe!).
     * `POLARS_OOC_MEMORY_BUDGET_MB` & `compute_ooc_key_budget_bytes` konservativ gegen `TempStore` koordinieren (Clean-Read-Cache vor OOC-Akkumulation evicten).
     * Globales Gesamt-Overlay-Zelllimit einführen (z. B. `200_000` Zellen in `eco`, `1_000_000` in `auto`/`turbo`) und `promote_overlay_column()` (`overlay.py`) via Polars `Series.scatter` / `pc.cast` statt `to_pylist()` vektorisieren; `drop_formulas_for_edits()` (`_arrow_utils.py`) auf CoW (nur geänderte Spalten kopieren) umstellen.

  #### Teilpaket 40b (P0, ~1 Tag – Polars-CSV-Export, Sort-Spill-Export, CSV-Import/CP1252/EOL & JSON/XML/Spreadsheet) — **abgeschlossen (`dc22ff4`)**
  * **Relevante Dateien:** `docs/phase40_performance_audit.md` (`## 40b`), `src/csv_editor/engine/exporter.py`, `importer.py`, `sniffer.py`, `importers/json_importer.py`, `importers/xml_importer.py`, `importers/spreadsheet.py`.
  * **Ziel-Tests:** `tests/test_phase40b_export_and_import.py`, `tests/test_sniffer_and_importer.py`, `tests/test_phase29_fast_import.py`, `tests/test_phase34d_data_integrity.py`, `tests/test_phase35_spreadsheet_import.py`, `tests/test_phase36_json_import.py`, `tests/test_phase37_xml_import.py`.
  1. **Schneller Rust-/Polars-CSV-Export & sortierter Spill-Export (`exporter.py`):**
     * Fast-Path bei vorhandenem `quote_char`: 65k-Batches via `read_columns_as_polars_frame(..., use_cache=False)` (nutzt `get_columns_batch` aus 40a!) + `read_row_ids_slice_numpy()` lesen, optionales `sanitize_formulas=True` vektorisiert in Polars anwenden, per `df.write_csv(..., separator=..., quote_char=..., line_terminator=...)` in `buffering=4 * 1024 * 1024` schreiben (Nicht-UTF-8 über `codecs.getincrementalencoder(cfg.encoding)(errors=error_policy)` unter Erhalt von `ExportEncodingError`).
     * Fallback (`quote_char=None`): `buffering=4 * 1024 * 1024`, `zip(*ordered_cols)`, ohne Python-`_format_csv_cell` wenn `not sanitize_formulas`.
     * **Sortierter Multi-GB-Spill-Export (kein `O(B²)`-Thrashing):** Wenn `row_ids_path` aktiv, nicht-kontiguierlich und Quelldateien gespillt sind (> Cache-Budget), entweder bei Clean-UTF-8-Fällen ohne Overlay via Polars OOC (`scan_ipc` + Join/Gather + `sink_csv`), oder über **gebucketete sequenzielle Passes** (Output-Batches in RAM-begrenzten Gruppen verarbeiten, sodass jeder Quell-Batch sequenziell statt `B²`-mal gelesen wird).
  2. **Gang-1 & Gang-2 CSV-Import + `sniffer.py` (`importer.py`, `sniffer.py`):**
     * **Phase-39-Regression `_file_has_strict_eol_mismatch()` (`importer.py:697-846, 930-933, 1765`):** `cancel: CancelToken | None` durchreichen, die Zeichen-für-Zeichen-Python-Schleife (`L795-836`) durch `str.find()`-Sprünge ersetzen, das Ergebnis an `open_raw_csv_rows()` weiterreichen (kein doppelter Vollscan bei Gang-2-Fallback), und bei `line_terminator == "auto"` weiterhin komplett überspringen.
     * Gang-1: Multiline-Regex-Scan (`count_matches(r"\r\n|\n|\r")`) überspringen wenn `backend == "pyarrow" and not has_quoted_newline` oder `quote_char is None`; sonst SIMD-Precheck `contains("\n", literal=True).any() or contains("\r", literal=True).any()` und Regex nur auf `s_c.filter(len_bytes > 100)`. Bei `backend == "pyarrow"` + `all_as_text=True` + `not trim_whitespace` ohne Polars-Triple-Copy direkt in PyArrow puffern/schreiben; sonst `pending_dfs: list` gebündelt einmalig concat-en.
     * Gang-2 / CP1252: Streaming-UTF-8-Transcoding-`io.RawIOBase` (1-MB-Chunks + `memoryview`-Cursor) vor `pa_csv.open_csv` für saubere CP1252/Latin-1/ISO-8859-15-Dateien; in `import_row_iterator_to_ipc` `batch_rows.clear()` sofort nach `_rows_to_columns()` und Spalten nach Arrow-Konvertierung freigeben; Gang-2-Numeric-Overrides vektorisieren; `_read_fast_import_first_row` mit 4-MB-Byte-Limit & `CancelToken` schützen.
     * `sniffer.py`: Zeichen-für-Zeichen-Python-Loops in `advance_quote_state()` & `_parse_csv_record()` auf C-`str.find()` + Substring-Slices umstellen; `cn_from_bytes(raw[:65_536])`.
  3. **JSON-, XML- & Spreadsheet-Importer (`importers/json_importer.py`, `xml_importer.py`, `spreadsheet.py`):**
     * `_Utf8Reader` & `_XmlUtf8Reader`: `io.BufferedReader(..., buffer_size=256 * 1024)`, `xml_importer._READ_CHUNK = 256 * 1024`, kopierfreies `readinto()` via `memoryview`, und in `json_importer.py` prüfen ob `use_float=False` auf Fließkommazahlen ohne Präzisionsverlust für >`2^53`-Ints vermeidbar ist (z. B. `Decimal` nur bei Bedarf / Single-Pass spart bereits 50 %!).
     * JSON & XML auf **Single-Pass-Streaming** über die vorhandenen dynamischen Overhang-Sidecars aus `import_row_iterator_to_ipc` umstellen (optionaler `pl.scan_ndjson`-Fast-Path für flaches NDJSON); in `xml_importer.py` `children = list(cur)` durch `if len(cur):` ersetzen, `_format_tag` bei `inside_depth > 0` überspringen/memoisieren und `cancel` alle 4.096 End-Events prüfen.
     * `spreadsheet.py`: `_scan_extent`-Zweitpass eliminieren (Single-Pass-Streaming über `sheet.iter_rows()`); `_validate_zip_spreadsheet_safety()`-2-MB-Regex-Fallback straffen.

  #### Teilpaket 40c (P0/P1, ~1 Tag – Formel-Compiler CSE/Staging, `IF`/`IFERROR`, Short-Circuit-Datum, `numbers.py`, Mojibake, `COUNTIF` & `RecipeRunner`) — **abgeschlossen (`c2313d1`)**
  * **Relevante Dateien:** `docs/phase40_performance_audit.md` (`## 40c`), `src/csv_editor/engine/formulas.py`, `_formula_agg.py`, `_formula_dates.py`, `calc_parser.py`, `dates.py`, `numbers.py`, `mojibake.py`, `recipe.py`, `_autofill.py`.
  * **Ziel-Tests:** `tests/test_phase40c_formulas_dates_agg_recipe.py`, `tests/test_formulas_and_python.py`, `tests/test_phase34e_calc_functions.py`, `tests/test_dates.py`, `tests/test_mojibake.py`, `tests/test_recipe_and_codegen.py`.
  1. **`FormulaCompiler`, `eval_batch_polars_series` & `calc_parser.py` (`formulas.py`, `calc_parser.py`):**
     * In `eval_batch_polars_series()` sofort auf `df.lazy().select(...).collect()` umstellen (Polars-CSE) und `CompiledFormula` um `precompute: tuple[pl.Expr, ...]` erweitern, damit jede referenzierte String-Spalte pro Batch nur **1×** numerisch/datumsmäßig geparst wird.
     * `IF`/`IFERROR`/`IFS`: `"any"` + `"str"` immer direkt als `pl.String` vektorisieren; gemischtes `"num"` + `"str"` (z. B. `=IFERROR(A1/B1; "")`) über `allow_string_coercion: bool = False` (auf `True` in `apply_expression_column_op` & großem Sidecar-`auto_fill`) als `pl.String` kompilieren — kleine Overlay-Zellen bleiben 100 % typ-paritätisch. `COUNTA` & Same-Row-Ranges in `AND`/`OR` vektorisieren.
     * Row-by-Row-Fallback: `@lru_cache(maxsize=1024)` auf `tokenize_calc_formula()` (Tuple zurückgeben) & `parse_calc_formula()`, Batch-Spalten-Preload statt `_read_single_cell()`, `cancel.raise_if_cancelled()` alle 1.024 Zeilen.
     * `_aggregate_range()` & `_iter_range_values()` auf vektorisiertes Polars-Streaming (`read_columns_as_polars_frame(..., use_cache=False)`) umstellen; identische absolute Bereichsaggregate in `try_compile` memoisieren.
     * `only_visible=True` in `apply_expression_column_op()`: Batches mit `not np.any(sub_mask)` zero-copy überspringen, teilgefilterte Batches in Polars (`pl.when(sub_mask)`) statt `.to_list()` mischen; `INSERTED_ROW_BIT`-Scan vektorisieren (`np.flatnonzero`).
     * `mode="python"`: AST-basierter Projection-Pushdown (nur referenzierte Spalten laden!) & Vermeidung von 2 Dict-Allokationen pro Zeile.
  2. **Adaptives Short-Circuit-Datumsparsing, `numbers.py` & `mojibake.py` (`dates.py`, `_formula_dates.py`, `numbers.py`, `mojibake.py`):**
     * `dates.py` & `_formula_dates.py`: Adaptiven Batch-Datumsparser bauen, der das zuletzt erfolgreiche Format zuerst per `str.to_date`/`str.to_datetime` prüft, **nur noch verbleibende Null-Zeilen** (`s.filter(still_null)`) an weitere Formate übergibt, sofort abbricht sobald `remaining == 0`, und bei Batches ohne `:` alle 23 Zeit-Formate + 2 Zeit-Regexes überspringt. *(Ergänzt den bereits erfolgten TZ-Hotfix um weitere ~50–100×!)*
     * `numbers.py`: `apply_column_type_conversion_op()` (inkl. Phase-39 `oversize_int`/`_has_over53`) über `.lazy()`/`.with_columns` stagen; `keep_text` vektorisiert über `pl.coalesce` + `safe_series_to_sidecar_batch()` statt dauerhaftem `.to_list()`-Fallback; `use_cache=False`; redundante `pc.min_max`-Zweitscans vermeiden.
     * `mojibake.py`: ASCII-Batches per Polars `~s.str.contains(r"[^\x00-\x7F]")` zero-copy überspringen (`use_cache=False`), nur Treffer-Indizes mit bounded Memoisierung reparieren und via `Series.scatter` zurückschreiben; `_char_stats()` mit Regex-Pre-Filter.
  3. **`COUNTIF`/`SUMIF`/`AVERAGEIF` & `RecipeRunner` (`_formula_agg.py`, `recipe.py`):**
     * `_formula_agg.py`: Bei hoher Kardinalität (wenn `partials` einen Budget-Anteil überschreitet) über `TempStore` + Polars OOC `scan_ipc` + Streaming-Left-Join auswerten statt `partials`-OOM und 153×/306× `replace_strict`-Rebuilds; dynamische Wildcard-/Operator-Keys isoliert auswerten statt die gesamte Spalte in `O(N²)` abzubrechen; `read_row_ids_slice_numpy` & `CancelToken` durchreichen; `eval_conditional_agg_streaming()` auf `.lazy()` umstellen und `SUMIF`-Count sparen.
     * `recipe.py`: Optionales `memory_mode` / `custom_budget_mb` in `RecipeRunner.run()` akzeptieren, Undo-Stack nach jedem Schritt leeren (`clear_history()` / `enable_undo=False`, verhindert 5–15 GB tote Temp-Dateien), und aufeinanderfolgende `filter`/`sort`-Schritte vor Ausführung fusionieren.

  #### Teilpaket 40d (P0/P1, ~1 Tag – `O(N²)`-Eliminierung in Editing/AutoFill/Jagged, Batch-Outer-Operations & Eco-OOC-Dedup) — **abgeschlossen (`0e0029a`)**
  * **Relevante Dateien:** `docs/phase40_performance_audit.md` (`## 40d`), `src/csv_editor/engine/_editing.py`, `_autofill.py`, `jagged_repair.py`, `operations.py`, `_out_of_core.py`, `_columns.py`.
  * **Ziel-Tests:** `tests/test_phase40d_ops_and_ooc.py`, `tests/test_engine_editoops_undo.py`, `tests/test_phase23_autofill_series.py`, `tests/test_jagged_repair.py`, `tests/test_filter_sort_mass_ops.py`, `tests/test_phase24_find_replace_selection.py`, `tests/test_phase32_ooc_and_performance.py`.
  1. **Editing, Auto-Fill & Jagged Repair (`_editing.py`, `_autofill.py`, `jagged_repair.py`):**
     * `delete_cells_shift_op` (`_editing.py`) & `collapse_cells_and_shift_left_op` (`jagged_repair.py`): Ab `> OVERLAY_PROMOTION_THRESHOLD` in **einem einzigen `O(N)`-Stream-Pass** direkt in neue Sidecars schreiben statt alle ~2 Batches volle 10M-Zeilen-Rewrites via `promote_oversized_columns()` auszulösen (und `affected_cols` nicht stale lassen!).
     * `_autofill.py`: Privates mutierbares Scratch-Dict für `refs_self`-`eval_overlay` (`O(1)` statt `O(N²)`); zyklische Muster (`len(src_vals) > 1`), gefilterte Serien & `fill_right_columns_op` (inkl. `O(1)`-CoW-Share bei Vollspalten) streamen statt 10M-Dicts im RAM aufzubauen; unberührte Batches in `stream_fill_column_to_sidecar` zero-copy durchreichen; `build_selection_mask` zwischen Spalten cachen & via `read_row_ids_slice_numpy` vektorisieren.
     * `delete_visual_rows_op` (`_editing.py:722-725`): `O(1)`-Clamp für `step_slices` in `_deleted_mask_for_chunk()`.
     * `jagged_repair.py`: `CancelToken` in `_solve_delimiter_excess`, Byte-Cap (`32 MB`) für `RawCsvPreviewCache`, `overhang_non_empty` wiederverwenden statt redundanter 10M-Scans, saubere Batches im `is_full_identity`-Pfad zero-copy durchreichen.
  2. **Operations, Eco-OOC-Dedup & Run-Merge (`operations.py`, `_out_of_core.py`, `_columns.py`):**
     * `replace_all_op`, `replace_in_selection_op`, `transform_text_op`, `compute_selection_stats_op`: Nach `ipc_path` gruppieren und **batch-outer** iterieren; Lazy-Sidecar-Writer erst beim ersten Treffer anlegen + `try/except BaseException:`-Cleanup bereits geschriebener Sidecars; `sel_phys_mask` nach Zeilen-Range cachen; vorgebuckete `edits_by_batch` direkt nutzen statt Gesamt-Overlay-Rescan.
     * `compute_selection_stats_op` & `distinct_column_sample_op`: Bei sortierter Ansicht in physischer Batch-Reihenfolge über `np.bool_`-Maske scannen (vermeidet `O(B²)`-Thrashing); `extra_indices` über `resolve_visual_rows` statt Einzel-Seeks; `unique().head(limit + 1)`.
     * `find_next_op`: `use_cache=(temp_store.memory_mode != "eco")`, sofortiger `best_r == 0`-Abbruch, Folgespalten auf `s.slice(0, best_r)` kürzen.
     * **`_out_of_core.py` (Eco-Hash-Partition-Dedup & Run-Merge):** Bounded-RAM `eco`-Pfad für `deduplicate_key_batches_hybrid` via **Hash-Partitionierung** (`pl.struct(target_ids).hash() % P` in `<= 24 MB` `TempStore`-Partitionen, pro Partition deduplizieren und über `__seq__` in Originalreihenfolge zusammenführen); im `run_merge` lineare `mask_expr.sum()` durch `search_sorted`-Binärsuche ersetzen, Run-Buffer nach Bytes begrenzen (~1–2 MB/Run), und `_can_use_run_merge` in `eco` bei `< 200` Samples nicht abschalten.
     * `_columns.py`: `sample_non_ascii_values_multi_op` mit einmaliger `live_phys_mask` + Batch-Outer-Polars-Scan.

  #### Teilpaket 40e (P0/P1/P2, ~1 Tag – UI-`PageCache`-Projektion/Byte-Cap, Main-Thread-Entlastung, Dialoge & `i18n`) — **abgeschlossen**
  * **Relevante Dateien:** `docs/phase40_performance_audit.md` (nur Abschnitt `## 40e`), `src/csv_editor/ui/workers.py`, `src/csv_editor/ui/table_model.py`, `src/csv_editor/ui/table_view.py`, `src/csv_editor/ui/main_window.py`, `src/csv_editor/ui/formula_bar.py`, `src/csv_editor/ui/dialogs/` (`import_wizard.py`, `jagged_repair_dialog.py`, `date_format.py`, `column_type.py`, `python_calc.py`), `src/csv_editor/engine/csv_engine.py`, `src/csv_editor/engine/file_lock.py`, `src/csv_editor/i18n.py`. *(Andere Dateien nur bei konkretem Bedarf z. B. für Aufrufer-Checks lesen; große Dateien >500 Zeilen gezielt per Symbolsuche lesen; `ui/` bleibt `pyarrow`-/`polars`-frei; `locales/de.json` + `en.json` 1:1 synchron halten.)*
  * **Ziel-Tests (während Entwicklung):** `tests/test_phase40e_ui_and_responsiveness.py` (neu anlegen: PageCache-Spaltenprojektion + Byte-Cap, Seitengrenzen-Fetch ohne Blank-Half-Screen, Disjoint-Multi-Range-Clear async, O(1)-Formelfehler-Cache, `i18n`-Lookup), `tests/test_ui_table_and_clipboard.py`, `tests/test_phase34c_viewport_optimizations.py`, `tests/test_import_wizard_column_dropdowns.py`, `tests/test_phase20_number_format_alignment_and_scrollbar.py`, `tests/test_i18n.py`, `tests/test_phase39_security_and_integrity.py`.
  * **Abschluss-Check (am Ende von 40e):** `uv run ruff check .`, `uv run mypy`, volle Suite `uv run pytest`, danach Status von `40e` auf `abgeschlossen` setzen.
  1. **`PageCache` (Horizontale Spalten-Projektion + Byte-Cap) & `DebouncedPageFetcher` (`workers.py`, `table_model.py`, `table_view.py`, `main_window.py`):**
     * Sichtbares horizontales Spaltenfenster (Viewport-Spalten + Frozen Columns + `±8` Spalten Puffer) aus `SpreadsheetTableView` an `VirtualCsvTableModel` / `DebouncedPageFetcher` melden und gezielt per `col_ids` nachladen (bei horizontalem Scrollen fehlende Spalten in gecachte Pages nachmergen).
     * Hartes Byte-Cap auf `_page_cache` (`48 MB` in `eco`, `192 MB` in `auto`/`turbo`) zusätzlich zum Page-Limit (verhindert 1–2 GB UI-Heap bei 200 Spalten).
     * `DebouncedPageFetcher`: Kleines Set fehlender Viewport-Pages statt skalarem `_pending_page` (behebt Blank-Half-Screen an Seitengrenzen & verworfene Nachbar-Fetches nach `setData()`/`_generation`-Bump) und eigenen `QThreadPool(maxThreadCount=2)` mit Generation-/Staleness-Guard am Anfang von `_PageFetchRunnable.run()`.
     * `invalidate_cache()` am aktuellen Viewport ausrichten statt pauschal Page 0; in `apply_snapshot_with_fill_patch()` `dataChanged` auf den gefüllten Spaltenbereich begrenzen.
  2. **Main-Thread-Freezes beseitigen (`table_view.py`, `main_window.py`, `table_model.py`, `file_lock.py`, `formulas.py`):**
     * Disjoint Multi-Range Clear/Fill (`len(ranges) > 1`) streaming & asynchron ab `ASYNC_CELL_THRESHOLD` (analog `selection_blocks`).
     * `apply_memory_mode("eco")` bei aktiven RAM-Dateien asynchron ausführen; `refresh_heartbeat()` (führt seit 39 `.part` + `os.fsync()` + `os.replace()` aus!) und Lock-Checks vom Main-Thread in einen Hintergrund-Worker auslagern.
     * Row-Index-Rewrites (`insert_rows_interactive`, `insert_rows_above_selection`, `delete_selected_rows`, Phantom-Append ab `50_000` Zeilen) anhand `max(delta_cells, snap.total_rows)` asynchronisieren; ebenso `merge_next_unfiltered_row_at`, `open_collapse_overlong_dialog` (wenn `drop_empty_overhang_cols=True`), `_on_find_next` (zellbasiertes Gate `visible_rows * target_cols >= 50_000`), `Ctrl+Arrow` (kein synchroner 4k-Main-Thread-Scan auf sortierten/`eco`-Tabellen, redundanten 2-Zeilen-Fetch entfernen) und `PythonCalcDialog` (`preview_expression_op` im 1-Thread-Pool + bei `COUNTIF`-Preview nur auf die `<= 20` Sample-Keys filtern).
     * Formel-Fehlerdetails in `CsvEngine` neben `_formulas` cachen, sodass `get_cell_formula_error()` in `O(1)` antwortet statt bei jedem Zellklick 10M Zeilen neu zu scannen.
  3. **Dialog-, Frame-Rate- & `i18n`-Feinschliff (`dialogs/*`, `table_view.py`, `table_model.py`, `formula_bar.py`, `i18n.py`):**
     * `ImportWizardDialog` (256-KB-Sample cachen, 120-ms-Debounce, `setUpdatesEnabled(False)`, keine 200× `setGeometry` pro Scroll-Pixel), `JaggedRepairDialog` (kein `ResizeToContents` auf 200-Spalten-Widget-Tabelle, inkrementelles Styling), `DateFormatDialog`/`ColumnTypeDialog` (20-Zeilen-Sample cachen + 150-ms-Debounce).
     * Frame-Rate: Keine vollen `viewport().update()`- & `setStyleSheet("")`-Calls bei jeder Pfeiltaste; `QFont` in `headerData` cachen; `_FastVerticalHeaderView` für 200+ Spalten; `Ctrl+Space`/`Shift+Space` auf reale Daten clampen; `i18n.t()` ohne 5× `RLock`/unnötigen Fallback-Lookup im Englischen & `available_languages()` cachen.

* **Messbare Akzeptanzkriterien (Phase 40 insgesamt):**
  1. **`TempStore` & I/O-Amplifikation (40a):** `TempStore.get_column_batch()` RAM-Hit `< 50 µs` auf Windows; 30-Spalten-Export in `eco` (2 Batches) verursacht genau `disk_read_count == 2` (nicht `60`); 10 Scroll-Pages innerhalb desselben gespillten `row_ids`-Batches verursachen `<= 1` Disk-Read; breite Tabellen (`> 32` Spalten) erzeugen 16er-Spaltengruppen und lesen beim Filtern einer Spalte nur deren Gruppe.
  2. **Export & Import (40b):** UTF-8-CSV-Export erreicht im Benchmark `> 150–250 MB/s` bei 100 % byte-/dialekt-treuer Parität inkl. `sanitize_formulas`; `_file_has_strict_eol_mismatch()` respektiert `CancelToken` und scannt Gang-2-Dateien nicht doppelt; CP1252-CSVs laufen über Gang-1-PyArrow-Streaming; JSON/XML/Spreadsheet importieren in einem einzigen Pass.
  3. **Formeln & Parser (40c):** `FormulaCompiler.try_compile('=IF(A1="x"; B1; "y")')` und `try_compile('=IFERROR(A1/B1; "")', allow_string_coercion=True)` liefern `!= None` auf `pl.String`-Spalten; `=A1+B1` & `=ROUNDUP(...)` nutzen `.lazy()`-CSE + Precompute; `dates.convert_series_date_format` (65k Batch `auto_dmy`) läuft in `< 30 ms`; `COUNTIF($A:$A; A1)` bleibt im `eco`-Modus unter Budget und löst bei einzelnen Wildcards keinen `O(N²)`-Abbruch aus; `RecipeRunner.run()` akkumuliert keine toten Undo-Temp-Dateien.
  4. **Operations & Out-of-Core (40d):** `delete_cells_shift_op`, `jagged_repair.collapse`, `auto_fill` (`refs_self`, zyklische Muster, `fill_right`), `replace_all_op` & `transform_text_op` laufen strikt in `O(N)` mit `<= 1×` Basis-Read pro Batch und bereinigen Sidecars bei Cancel; `eco`-Deduplizierung über 1M+ hoch-kardinale Keys hält Peak-RSS sicher im `eco`-Zielrahmen (`< 750 MB`).
  5. **UI & Threading (40e):** `PageCache` lädt bei 200 Spalten nur das sichtbare Spaltenfenster (+ Frozen + Puffer) und hält das Byte-Cap strikt ein; Seitengrenzen zeigen keinen Blank-Half-Screen; Disjoint-Multi-Range-Clear/Fill, `apply_memory_mode("eco")`, `refresh_heartbeat()` und Row-Index-Rewrites blockieren den Qt-Main-Thread nicht.
  6. **Vertrags- & Architektur-Treue:** Keine bestehenden öffentlichen Klassen/Felder/Methodensignaturen in `types.py` oder `csv_engine.py` umbenannt; `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei, `locales/de.json` und `locales/en.json` 1:1 synchron; `uv run ruff check .`, `uv run mypy` und `uv run pytest` komplett grün.

---

### Phase 41 (Startup-UX, Splash Screen, Konsolenlose Desktop-Auslieferung & Crash-Logging, ~0,5–1 Tag)

> **Status:** `abgeschlossen`
> **Relevante Dateien:** `src/csv_editor/main.py`, `src/csv_editor/ui/splash.py` *(neu)*, `src/csv_editor/crash_log.py` *(neu)*, `src/csv_editor/ui/main_window.py` *(nur `run_app()` & Top-Level-Imports gezielt per Symbolsuche prüfen)*, `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`, `packaging/windows/ArpoGrid.spec`, `packaging/windows/build_windows.ps1`, `run.ps1`. *(Andere Dateien nur bei konkretem Bedarf z. B. für Aufrufer-Checks lesen; `engine/` bleibt `PySide6`-frei, `ui/` bleibt `pyarrow`-/`polars`-frei.)*

* **Architektur-Hinweis (bewusste Entscheidung gegen PyInstaller-Tk-Splash):**
  * `packaging/*/ArpoGrid.spec` schließt `tkinter` bewusst aus (`excludes=["tkinter", ...]`), und PyInstallers `Splash(...)` startet vor `sys.argv`-Parsing über Tcl/Tk — das würde Headless-CLI-Aufrufe (`run`, `--version`) und Server-/Offscreen-Umgebungen stören.
  * Stattdessen wird ein schlanker, plattformübergreifender **`QSplashScreen` (Windows, Linux, macOS)** direkt nach `QApplication` angezeigt, während schwere Imports (`polars`, `pyarrow`, `CsvEngine`, Hauptfenster-Module) gezielt **erst nach** `splash.show()` geladen werden.

* **Aufgaben:**
  1. **Start-Ladeanzeige (`QSplashScreen`) & Lazy-Startup (`src/csv_editor/ui/splash.py`, `main.py`, `main_window.py`, `locales/*.json`):**
     * Leichtgewichtiges `StartupSplash(QSplashScreen)` mit App-Logo/Icon, Titel (`ArpoGrid`), Version und lokalisierter Statuszeile (`t("startup....")`) implementieren (saubere Optik im hellen/dunklen Theme; keine Imports aus `engine/`).
     * Start-Reihenfolge in `main.py` / `run_app()` so strukturieren, dass `QApplication` + `StartupSplash.show()` + `app.processEvents()` laufen, **bevor** `polars`, `pyarrow`, `CsvEngine` und schwere UI-Module importiert/initialisiert werden (Splash erscheint in `< 250 ms`).
     * Statusmeldungen während des Starts aktualisieren (z. B. Oberfläche laden → Daten-Engine initialisieren → Startdatei öffnen) und den Splash deterministisch im `try/finally` bzw. via `splash.finish(window)` schließen, sobald `MainWindow` sichtbar ist.
     * Im Headless-CLI-Modus (`csv-editor run ...`, `--version`) wird weiterhin weder `PySide6` noch der Splash geladen; bei `QT_QPA_PLATFORM=offscreen` (CI/Tests) läuft der Start fehlerfrei durch.
  2. **Konsolenlose GUI-EXE + separates Windows-CLI-Binary (`packaging/windows/ArpoGrid.spec`, `packaging/windows/build_windows.ps1`, `run.ps1`):**
     * `ArpoGrid.exe` behält verbindlich `console=False` (kein schwarzes Commandline-Fenster für Endnutzer).
     * In `packaging/windows/ArpoGrid.spec` ein zweites kleines `EXE(..., name="ArpoGrid-cli", console=True, exclude_binaries=True)` in denselben `COLLECT`-Ordner aufnehmen (teilt sich alle DLLs/Daten mit `ArpoGrid.exe` → kaum Mehraufwand in MB), damit Admins/Power-User unter Windows `ArpoGrid-cli.exe run ...` und `--version` mit sauberem `stdout`/`stderr` und Exit-Code nutzen können.
     * `packaging/windows/build_windows.ps1` erweitern, sodass `ArpoGrid-cli.exe` mitgeprüft wird (inkl. `--version`-Ausgabe & Headless-Recipe-Smoke-Test).
     * In `run.ps1` optionalen `-NoConsole`-Parameter (startet `.venv\Scripts\pythonw.exe`) für konsolenlosen lokalen Dev-Start ergänzen; Standardverhalten für CLI-Nutzung bleibt kompatibel.
  3. **Startup- & Unhandled-Crash-Logging (`src/csv_editor/crash_log.py`, `main.py`, `locales/*.json`):**
     * Da Endnutzer bei `console=False` keinen Terminal-Traceback sehen: zentrales Crash-Log-Modul (ohne `PySide6`-Import!) mit Größenbegrenzung/Rotation im plattformüblichen Log-Ordner (`%LOCALAPPDATA%/ArpoGrid/logs/crash.log` auf Windows, `~/.local/state/ArpoGrid/logs/crash.log` auf Linux, `~/Library/Logs/ArpoGrid/crash.log` auf macOS).
     * Startup- und `sys.excepthook`-Fehler in `main.py` / `run_app()` sicher ins Crash-Log schreiben und im GUI-Modus (sofern `QApplication` verfügbar und nicht `offscreen`) einen lokalisierten Fehlerdialog mit Log-Pfad anzeigen.
     * Alle neuen sichtbaren Texte 1:1 synchron in `src/csv_editor/locales/de.json` und `src/csv_editor/locales/en.json` pflegen.

* **Akzeptanzkriterien:**
  1. Beim GUI-Start erscheint der `StartupSplash` vor Initialisierung von `MainWindow`/`CsvEngine` und wird nach `window.show()` (sowie bei Start-Exception) zuverlässig geschlossen.
  2. `csv-editor --version` und `csv-editor run ...` importieren weiterhin kein `PySide6` und zeigen keinen Splash.
  3. `packaging/windows/ArpoGrid.spec` definiert `ArpoGrid` mit `console=False` und `ArpoGrid-cli` mit `console=True` im selben `COLLECT`-Bundle (ohne `tkinter` wieder aufzunehmen).
  4. Unbehandelte Startup-/Runtime-Exceptions schreiben einen vollständigen Traceback ins OS-Crash-Log (mit Größenlimit, ohne selbst bei nicht schreibbarem Pfad abzustürzen).
  5. `de.json` und `en.json` bleiben 1:1 synchron; `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei; `uv run ruff check .`, `uv run mypy` und `uv run pytest` komplett grün.

* **Ziel-Tests (während Entwicklung):**
  * `tests/test_phase41_startup_and_packaging.py` *(neu anlegen: `StartupSplash`-Lifecycle inkl. `finish`/Fehlerfall, Lazy-Import-Check dass `main.py` im `--version`/`run`-Pfad kein `PySide6` lädt, Crash-Log-Schreiben & Größenrotation, Spec-Prüfung für `ArpoGrid` `console=False` + `ArpoGrid-cli` `console=True` + kein `tkinter`)*
  * `tests/test_release_workflows.py`
  * `tests/test_i18n.py`
  * `tests/test_phase38_macos.py`
* **Abschluss-Check (am Ende von Phase 41):** `uv run ruff check .`, `uv run mypy`, volle Suite `uv run pytest`, danach Status von Phase 41 auf `abgeschlossen` setzen.

---

### Phase 42 (LibreOffice-konforme Original-Zeilennummern im Filter-Modus & `Strg+G`, ~0,5–1 Tag)

> **Status:** `abgeschlossen`
> **Relevante Dateien:** `src/csv_editor/engine/operations.py` *(nur Filter-/Sort-Erzeugung von `view_row_ids_path` gezielt per Symbolsuche)*, `src/csv_editor/engine/_arrow_utils.py`, `src/csv_editor/engine/exporter.py` *(nur `read_row_ids_slice*`)*, `src/csv_editor/engine/csv_engine.py`, `src/csv_editor/engine/formulas.py` *(gezielt prüfen, ob Zellbezüge/Adressierung konsistent bleiben)*, `src/csv_editor/ui/workers.py`, `src/csv_editor/ui/table_model.py`, `src/csv_editor/ui/table_view.py`, `src/csv_editor/ui/main_window.py` *(nur `Ctrl+G`/Go-To & Status-/Formelleisten-Zelladresse per Symbolsuche)*, `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`. *(Andere Dateien nur bei konkretem Bedarf z. B. Pflicht-Caller-Grep lesen; große Dateien >500 Zeilen gezielt per Symbolsuche; bestehende öffentliche Signaturen in `types.py`/`csv_engine.py` nicht brechen!)*

* **Verhaltens-Ziel (LibreOffice Calc / Excel-Parität):**
  * **Nur bei aktivem Filter (ohne aktive Sortierung):** Der linke Zeilenkopf zeigt die **ungefilterte 1-basierte Zeilennummer** (z. B. `1, 5, 42, 108`) in leicht hervorgehobener Farbe (wie blau in Calc/Excel), damit sofort sichtbar ist, dass Zeilen dazwischen ausgeblendet sind.
  * **Bei aktiver Sortierung (mit oder ohne Filter):** Zeilenköpfe bleiben `1, 2, 3, ...` (wie nach „Sortieren“ in Calc/Excel).
  * **`Strg+G` („Gehe zu Zeile / Zelle“):** Bezieht sich bei aktivem Filter (ohne Sortierung) auf die **ungefilterte Zeilennummer**. Ist die Zielzeile sichtbar, wird direkt dorthin gesprungen; ist sie durch den Filter ausgeblendet, wird zur nächstgelegenen sichtbaren Zeile gesprungen mit lokalisiertem Statusbar-Hinweis.

* **Aufgaben:**
  1. **Engine: Ungefilterte Zeilennummern ohne Extra-I/O bereitstellen (`operations.py`, `_arrow_utils.py`, `exporter.py`, `csv_engine.py`):**
     * Wenn `active_filters` aktiv und `not active_sorts`:
       * Bei `base_row_ids_path is None` ergibt sich die 1-basierte ungefilterte Zeilennummer direkt als `physical_row_id + 1` (0 Extra-Bytes).
       * Bei `base_row_ids_path is not None` (vorher gelöschte oder eingefügte Zeilen mit `INSERTED_ROW_BIT = 0x8000_0000`) in `apply_filter_and_sort_op()` eine optionale `UInt32`-Spalte `base_row_idx` (0-basierter Index in der ungefilterten Tabelle) direkt mit in `view_row_ids_path` schreiben (fällt beim sequenziellen Scan gratis mit an und bleibt 100 % abwärtskompatibel für alle Leser der `"row_id"`-Spalte).
     * Neue additive Fassaden-Methode (oder optionaler Parameter ohne Signaturbruch an bestehenden `fetch_page*`-Methoden) bereitstellen, die für eine Page (`1_024` Zeilen) die zugehörigen 1-basierten Zeilennummern (`list[int] | None`) direkt beim Page-Fetch mitliefert (0 zusätzliche Disk-Reads).
     * `O(log N)`-Lookup-Helfer auf `CsvEngine` ergänzen (z. B. `find_visual_row_for_unfiltered_row(unfiltered_row_1based: int) -> tuple[int, bool, int]` → `(visual_row, exact_match, actual_unfiltered_row_1based)`), der via Binärsuche auf den streng monoton steigenden Batches von `view_row_ids_path` auch bei 10M Zeilen in `< 5 ms` antwortet (ohne alle Batches zu scannen).
  2. **UI: Zeilenköpfe, Header-Breite, Adressanzeige & `Strg+G` (`workers.py`, `table_model.py`, `table_view.py`, `main_window.py`, `locales/*.json`):**
     * `DebouncedPageFetcher` & `VirtualCsvTableModel`: Gecachte `row_numbers` pro Page neben `_page_cache` (unter Einbezug ins bestehende Byte-Cap!) ablegen; bei Page-Ankunft `headerDataChanged.emit(Qt.Orientation.Vertical, first_row, last_row)` senden.
     * `VirtualCsvTableModel.headerData()`:
       * Bei aktivem Filter ohne Sortierung im `DisplayRole` die gecachte ungefilterte Zeilennummer anzeigen (bei noch nicht geladener Page sauberer Fallback ohne Blockieren / ohne I/O auf dem Main-Thread; Ziel `< 1 µs`!), und im `ForegroundRole` eine dezente Filter-Highlight-Farbe (Theme-kompatibel) zurückgeben.
       * Phantom-Zeilen am Tabellenende zeigen konsistent `total_rows + 1 + offset` bzw. bleiben klar erkennbar.
     * Vertikale Header-Breite in `SpreadsheetTableView` / `_FastVerticalHeaderView` anhand `max(total_rows, visible_rows)` bemessen, damit mehrstellige Nummern (z. B. `9876543`) bei wenigen Filtertreffern nicht abgeschnitten werden.
     * `Strg+G` (`main_window.py`) & Zell-Adressanzeige (Namensfeld/Statusleiste): Im Filter-Modus (ohne Sortierung) gegen ungefilterte Zeilennummern auflösen; bei ausgeblendeter Zielzeile zur nächstgelegenen sichtbaren Zeile springen und lokalisierten Hinweis (`t("goto.row_filtered_nearest", ...)`) anzeigen.
     * Konsistenz-Check mit `formulas.py`: Sicherstellen, dass Status-/Formelleiste und ggf. Zellbezugs-Anzeige bei aktivem Filter nicht widersprüchlich wirken (dokumentieren bzw. konsistent halten).
     * Alle neuen sichtbaren Strings 1:1 synchron in `de.json` und `en.json` pflegen.

* **Akzeptanzkriterien:**
  1. Bei aktivem Filter (ohne Sortierung) zeigt der vertikale Zeilenkopf die exakten ungefilterten 1-basierten Zeilennummern (z. B. `1, 5, 42`), inkl. nach vorherigem Zeilen-Löschen und Zeilen-Einfügen (`INSERTED_ROW_BIT` erscheint niemals als `2147483649`!).
  2. Bei aktiver Sortierung (mit oder ohne Filter) zeigt der vertikale Zeilenkopf `1, 2, 3, ...`.
  3. `VirtualCsvTableModel.headerData()` bleibt strikt O(1) / `< 1 µs` ohne Disk-I/O oder Locks auf dem Main-Thread; die vertikale Header-Breite schneidet auch 8-stellige Zeilennummern (`10000000`) bei kleinen Filterergebnissen nicht ab.
  4. `Strg+G` springt im Filter-Modus (ohne Sortierung) in `O(log N)` exakt zur gesuchten ungefilterten Zeile — oder bei ausgeblendeter Zeile zur nächstgelegenen sichtbaren Zeile inkl. Statusbar-Meldung.
  5. Bestehende öffentliche Signaturen in `types.py`/`csv_engine.py` bleiben unverändert; `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei, `de.json`/`en.json` 1:1 synchron; `uv run ruff check .`, `uv run mypy` und `uv run pytest` komplett grün.

* **Ziel-Tests (während Entwicklung):**
  * `tests/test_phase42_filtered_row_numbers.py` *(neu anlegen: Filter-only Originalnummern mit/ohne `base_row_ids_path` & eingefügten Zeilen, Sort-Modus zeigt `1..N`, `O(log N)`-`Strg+G` exakt & ausgeblendet → nächste sichtbare Zeile + Hinweis, `headerData` DisplayRole/ForegroundRole & Header-Breite bei großen Zeilennummern)*
  * `tests/test_filter_sort_mass_ops.py`
  * `tests/test_ui_table_and_clipboard.py`
  * `tests/test_phase34c_viewport_optimizations.py`
  * `tests/test_phase40e_ui_and_responsiveness.py`
  * `tests/test_i18n.py`
* **Abschluss-Check (am Ende von Phase 42):** `uv run ruff check .`, `uv run mypy`, volle Suite `uv run pytest`, danach Status von Phase 42 auf `abgeschlossen` setzen.

---

### Phase 43 (Storage-, Lock-, GC- & Concurrency-Lifecycle-Härtung: Atomarer Stale-Lock-Takeover, Polars-OOC-Bootstrap, Atomares Staging, Import-Generation & Sicheres Schließen, ~1,5–2 Tage)

> **Status:** `abgeschlossen`
> **Relevante Dateien:** `src/csv_editor/engine/file_lock.py`, `src/csv_editor/engine/_polars_bootstrap.py` *(neu: reines Stdlib-Modul ohne `polars`/`pyarrow`/`PySide6`-Import für Pre-Import-Env-Konfiguration)*, `src/csv_editor/main.py` *(früher Polars-OOC-Bootstrap vor erstem `import polars`)*, `src/csv_editor/engine/temp_store.py` *(gezielt `ManagedIpcWriter._switch_to_disk_spill`/`close`, `resolve_default_temp_root`, `_configure_polars_ooc_env_locked`, `_DiskReaderEntry.mark_closing_and_wait`/`release`, `close_reader`, `remove_file`, `pin_paths`/Staging-Scope, `_retry_pending_deletes_locked`, `release_unreferenced`, `_pending_deletes`, `close_all`)*, `src/csv_editor/engine/csv_engine.py` *(gezielt `_iter_live_snapshots`, `_gc_temp_store`, `_try_pin_snapshot_with_formulas`, `_check_commit_locked`, `_push_snapshot`, `clear_history`, `load_csv`, `load_csv_repaired`, `_reset_document_state_locked`, `close`, Operations-Aufrufer für Staging-Scope)*, `src/csv_editor/engine/operations.py` *(Aufrufer mehrstufiger Writer-Operationen gezielt prüfen)*, `src/csv_editor/engine/exporter.py` *(nur `has_external_modification`-Aufrufstelle gezielt prüfen)*, `src/csv_editor/ui/main_window.py` *(gezielt `_run_background_task`, `closeEvent`, `_complete_language_restart`)*, `src/csv_editor/ui/workers.py` *(gezielt `DebouncedPageFetcher` Shutdown/Drain & `TaskWorker`)*, `src/csv_editor/ui/table_model.py` *(gezielt Shutdown-/Drain-Hook für `DebouncedPageFetcher`)*. *(Andere Dateien nur bei konkretem Bedarf z. B. Pflicht-Caller-Grep lesen; bestehende öffentliche Signaturen in `types.py`/`csv_engine.py` nicht brechen; `engine/` bleibt 100 % `PySide6`-frei, `ui/` bleibt 100 % `pyarrow`-frei!)*

* **Architektur-Leitplanken (bewusste Abgrenzungen):**
  * **Kein Dateiinhalt-Hash beim Speichern:** `FileFingerprint` darf für 5-GB-Dateien (und langsame SMB-/WorkSpaces-Laufwerke) **keinen** vollständigen Content-Hash berechnen; optionale Härtung nutzt ausschließlich kostenlose `stat()`-Metadaten (0 Extra-Disk-Reads).
  * **Polars-2.2-Realität (`OnceLock`):** Polars 2.2.0 besitzt kein `pl.Config.set_memory_budget()` und friert `POLARS_TEMP_DIR`, `POLARS_OOC_SPILL_DIR` sowie `POLARS_OOC_MEMORY_BUDGET_MB` einmalig beim ersten `import polars` ein. Das Setzen erfolgt daher zwingend vor dem ersten `import polars` (Live-Profilwechsel im laufenden Prozess greifen weiterhin sofort über `TempStore` und die eigenen Eco-`run_merge`/Hash-Partition-Pfade).
  * **Commit als atomare Abbruchgrenze:** Vor dem Commit (inkl. `_reset_document_state_locked()` bei Imports) ist eine Operation sauber abbrechbar; nach erfolgtem Commit gilt sie deterministisch als erfolgreich abgeschlossen (`TaskWorker` darf einen bereits committeten Zustand nicht nachträglich als `cancelled` verwerfen).
  * **Deadlock-freies Deferred-Close statt hartem Fremd-Close:** Bei `TempStore` darf ein abgelaufenes `mark_closing_and_wait()`-Timeout an **keiner** Stelle (`close_reader`, `remove_file`, `release_unreferenced`, `close_all`) ein noch aktives `pa.OSFile`-Handle unter einem laufenden Leser schließen oder löschen; stattdessen schließt das letzte `entry.release()` das Handle deterministisch bei `refcount == 0` und überlässt ausstehende Löschungen `_pending_deletes`.

* **Aufgaben:**
  1. **Atomare Stale-Lock-Übernahme, sicheres `release()` & `st_ino`-Fingerprint (`file_lock.py`):**
     * In `DocumentLockManager._acquire_locked()` die Stale-Lock-Übernahme über eine kurzlebige, exklusive Guard-Datei (`O_CREAT | O_EXCL | O_NOFOLLOW`, z. B. `.<lockname>.takeover`) serialisieren; **nach** Erwerb der Guard-Datei nochmals verifizieren, dass das Haupt-Lock auf Disk noch exakt dem zuvor erkannten veralteten Zustand (`token`/`lstat`) entspricht, bevor ersetzt wird; Guard-Datei im `finally` per `unlink(missing_ok=True)` aufräumen (Stale-Timeout `> 10 s` für abgestürzte Guard-Dateien); Verlierer liefern sauber `acquired=False` mit aktuellem `FileLockInfo`.
     * In `DocumentLockManager.release()` strikt auf eindeutigen eigenen Besitz prüfen (`info is not None and bool(info.token) and info.token == token and info.pid == self._pid`, Parität zu `refresh_heartbeat()`) — niemals fremde/unlesbare Lockfiles löschen.
     * Optionales `ino: int | None = None` in `FileFingerprint` ergänzen und in `has_external_modification()` nur bei gültigen, stabilen Inodes auf beiden Seiten vergleichen (0 Extra-I/O, 100 % abwärtskompatibel).
  2. **Korrekte Writer-RAM-Reservierung während Spill, Polars-2.2-Pre-Import-Bootstrap & Linux-`tmpfs`-Warnung (`temp_store.py`, `_polars_bootstrap.py`, `main.py`):**
     * In `ManagedIpcWriter._switch_to_disk_spill()` die gespeicherten RAM-Batches erst vollständig auf Disk schreiben und `self._ram_batches.clear()` ausführen, **bevor** `_release_writer_reservation(freed_bytes)` aufgerufen und `self._reserved_bytes = 0` gesetzt wird (bei Fehler bleibt `_reserved_bytes` bis `abort()` erhalten).
     * Reines Stdlib-Bootstrap-Modul `_polars_bootstrap.py` (ohne `polars`/`pyarrow`/`PySide6`-Import!) anlegen und frühzeitig in `main.py` (sowie `csv_editor/__init__.py` via `os.environ.setdefault(...)`) **vor** dem ersten `import polars` aufrufen: ermittelt das reale Disk-Temp-Verzeichnis, liest das gespeicherte Memory-Profil aus `user_config.json` (Fallback `"auto"`) und setzt `POLARS_TEMP_DIR`, `POLARS_OOC_SPILL_DIR` (Prozess-Spill-Verzeichnis mit `atexit`-Cleanup) sowie `POLARS_OOC_MEMORY_BUDGET_MB` (Eco z. B. `64–128 MB`).
     * In `resolve_default_temp_root()`: Wenn unter Linux nur ein `tmpfs`-Fallback übrig bleibt, nicht abbrechen, sondern eine eindeutige `logging.warning(...)`-Meldung ausgeben.
  3. **Gezielte TempStore-GC, atomares Writer-to-Commit-Staging & Multi-File-Rollback (`temp_store.py`, `csv_engine.py`, `operations.py`):**
     * Transaktionalen Context-Manager `TempStore.staging_scope()` einführen: Jeder im Scope abgeschlossene `ManagedIpcWriter.close()` überführt seinen Pfad **unter demselben `TempStore._lock`** atomar aus `_active_writers` in `_protected_paths` (0-Mikrosekunden-Lücke vor Commit). Erst **nach** erfolgreichem `_push_snapshot()` / `_reset_document_state_locked()` wird der Pin gelöst; bei Exception / `OperationCancelledError` / `ConcurrentModificationError` entfernt der Scope deterministisch alle für diese Operation erzeugten Dateien (inkl. fertiger Zwischendateien mehrstufiger Operationen). Zentrale Commit-Pfade in `CsvEngine` über `staging_scope()` absichern.
     * `CsvEngine._push_snapshot()` führt `self._gc_temp_store()` (und `release_unreferenced()` inkl. `_session_dir.iterdir()`) nur noch aus, wenn tatsächlich etwas bereinigt werden könnte (Redo verworfen, `MAX_UNDO_STEPS` überschritten, Undo aus, ausstehendes `_gc_needed`-Flag nach verspätetem Unpin, `_pending_deletes` vorhanden oder unreferenzierte getrackte Pfade im RAM). Bei gewöhnlichen Overlay-Edits entfallen `iterdir()` und unnötige GC-Durchläufe. `clear_history()`, `_reset_document_state_locked()` und Cancel-/Conflict-Pfade rufen weiter deterministisch `_gc_temp_store()` auf.
  4. **Sichere `_retry_pending_deletes_locked()`-Prüfung & Reader-Lifecycle an allen 4 `mark_closing_and_wait()`-Stellen (`temp_store.py`):**
     * In `TempStore.release_unreferenced()` zuerst das vollständige `keep`-Set (`referenced_paths` ∪ `_active_writers` ∪ `_protected_paths` ∪ `_spilling_paths`) aufbauen und erst danach `_retry_pending_deletes_locked(keep=keep)` ausführen (Pfade in `keep` werden nicht gelöscht, sondern sauber aus `_pending_deletes` entfernt; Pfade mit aktivem Reader bleiben bis zum letzten `release()` aufgeschoben).
     * Alle 4 Aufrufer von `mark_closing_and_wait()` (`close_reader()`, `remove_file()`, `release_unreferenced()`, `close_all()`) werten den Rückgabewert stets aus: Bei `False` (Reader noch aktiv) kein Fremd-`close_os_file()` und kein sofortiges `unlink()`, sondern Deferred-Close im `_DiskReaderEntry` (letztes `entry.release()` schließt deterministisch). Konfigurierbares `reader_close_timeout` für schnelle CI-Tests vorsehen.
  5. **Import-Generation & atomarer Pre-Reset-Cancel-Check (`csv_engine.py`):**
     * Monoton steigende Import-Sequenz `self._import_seq` einführen (wird bei Start jedes `load_csv()` / `load_csv_repaired()` sowie bei `close()` / `new_empty_csv()` unter `self._lock` inkrementiert).
     * Beide Import-Methoden laufen über `staging_scope()` und prüfen unmittelbar vor `_reset_document_state_locked()` **atomar unter `self._lock`** auf `not self._closing`, `cancel.raise_if_cancelled()` und `my_import_seq == self._import_seq`. Veraltete oder vor dem Reset abgebrochene Imports lassen das aktive Dokument unberührt und bereinigen sämtliche eigenen Temp-Dateien.
  6. **Sicheres `CsvEngine.close()`, aktiver Writer-Drain & sauberer UI-Worker-Shutdown (`csv_engine.py`, `temp_store.py`, `main_window.py`, `workers.py`, `table_model.py`):**
     * In `CsvEngine`: `self._closing`-Flag + `threading.Condition` auf `_pinned_snapshots`; `close()` setzt `self._closing = True` unter `self._lock`, wartet **außerhalb** von `self._lock` kontrolliert auf auslaufende `_pinned_snapshots` und ruft danach `self._temp_store.close_all()` auf.
     * In `TempStore.close_all()`: Neben `_spilling_paths` und Lesern auch auf `_active_writers` per Condition warten; `_active_writers` niemals blind leeren und `self._session_dir` niemals per `shutil.rmtree()` entfernen, solange noch ein Writer aktiv schreibt oder ein Reader noch offen ist.
     * In `MainWindow.closeEvent()` & `_complete_language_restart()`: Laufende Worker abbrechen **und** sowohl `QThreadPool.globalInstance()` als auch `DebouncedPageFetcher._pool` (über expliziten `shutdown()`/`wait_for_done()`-Hook an `VirtualCsvTableModel`/`DebouncedPageFetcher`) vollständig auslaufen lassen, bevor `self._engine.close()` läuft.
     * In `MainWindow._run_background_task()`: Aktuelle Dokument-Generation erfassen und in `_handle_finished()` / `_handle_failed()` gegen Dokumentwechsel bzw. `_is_closing` absichern.

* **Akzeptanzkriterien:**
  1. **Locks & Fingerprint:** Paralleler Stale-Takeover liefert garantiert höchstens einmal `acquired=True`; `release()` löscht niemals fremde/unlesbare Lockfiles (`info is None`); `FileFingerprint` liest 0 Bytes Content und bleibt abwärtskompatibel.
  2. **Spill-Reservierung, `ENOSPC` & Polars-2.2-Bootstrap:** Während `_switch_to_disk_spill()` bleibt `_reserved_bytes` bis nach `self._ram_batches.clear()` gebucht (zwei parallele Writer überschreiten Budget nicht); `ENOSPC` beim RAM-to-Disk-Spill belässt RAM-Kopie intakt; Subprozess-Test mit `POLARS_OOC_LOG_METRICS=1` beweist wirksames Polars-OOC-Budget & Spill-Verzeichnis; Linux-`tmpfs`-Fallback loggt Warnung.
  3. **Gezielte GC & Atomares Staging:** Gewöhnliche `set_cells`-Edits lösen kein `release_unreferenced()`/`iterdir()` aus (0 Leaks bei Redo-Verwurf / `MAX_UNDO_STEPS` / Undo-Aus / verspätetem Unpin / `clear_history()`); Writer-Close → paralleler GC → Commit hinterlässt stets einen intakten Snapshot; abgebrochene mehrstufige Operationen hinterlassen 0 verwaiste Dateien.
  4. **Pending Deletes & Reader-Timeout:** Pfade in `keep` oder mit aktivem Reader werden niemals gelöscht; ein aktiver Reader über das Timeout hinaus liest fehlerfrei zu Ende und schließt/bereinigt Handle + Datei beim letzten `release()`.
  5. **Import-Generation & Sicherer Shutdown:** Zwei parallele Imports in umgekehrter Fertigstellungsreihenfolge lassen Dokument B aktiv und räumen A auf; Cancel vor Reset verhindert Dokumentwechsel, Cancel nach Commit belässt Zustand intakt; `close()`/`close_all()` während laufender Reader/Writer crasht nicht; `MainWindow`-Shutdown wartet auf `DebouncedPageFetcher` + Worker; veraltete `_run_background_task`-Callbacks nach Dokumentwechsel/Closing ändern keine UI.
  6. Keine bestehenden öffentlichen Signaturen in `types.py`/`csv_engine.py` umbenannt; `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei; `uv run ruff check .`, `uv run mypy` und `uv run pytest` komplett grün.

* **Ziel-Tests (während Entwicklung):**
  * `tests/test_phase43_storage_and_lifecycle_hardening.py` *(neu anlegen: paralleler Stale-Takeover + `.takeover`-Recovery, `release()` bei korruptem/fremdem Lockfile, `FileFingerprint`-Inode, `_switch_to_disk_spill()`-Reservierungs-Invariante + 2 parallele Writer, `ENOSPC`-Spill-Fehler belässt RAM-Kopie intakt, Subprozess-Nachweis Polars-2.2-OOC-Pre-Import-Bootstrap, Linux-`tmpfs`-Warnlog, `set_cells`-Fast-Path ohne `release_unreferenced()` + 0-Leak-GC-Fälle, Writer-Close → paralleler GC → Commit via Barriere, `_pending_deletes` + erneute Referenzierung, aktiver Reader über Timeout hinaus bei `remove_file()`/`release_unreferenced()`/`close_all()`, zwei parallele Imports in umgekehrter Reihenfolge, Cancel unmittelbar vor vs. nach Commit/Import-Reset, `close()`/`close_all()` bei aktivem Reader und Writer, Abbruch mehrstufiger Operation → 0 verwaiste Dateien, GUI-Generation-Guard in `_run_background_task` & `DebouncedPageFetcher`-Drain beim Schließen)*
  * `tests/test_concurrent_access.py`
  * `tests/test_phase39_security_and_integrity.py`
  * `tests/test_engine_editoops_undo.py`
  * `tests/test_engine_invariants.py`
  * `tests/test_adaptive_cache.py`
  * `tests/test_memory_and_scale.py`
  * `tests/test_phase40e_ui_and_responsiveness.py`
* **Abschluss-Check (am Ende von Phase 43):** `uv run ruff check .`, `uv run mypy`, volle Suite `uv run pytest`, danach Status von Phase 43 auf `abgeschlossen` setzen.

---

### Phase 44 (Daten-, Export-, Datums-, Rezept- & CLI-Korrektheit: `base_row_idx`-Monotonie, Export-Robustheit, Zeitzonen-Parität & strikte Rezept-/CLI-Härtung, ~1–1,5 Tage)

> **Status:** `abgeschlossen`
> **Relevante Dateien:** `src/csv_editor/engine/_editing.py` *(gezielt `insert_rows_op`, `delete_visual_rows_op`)*, `src/csv_editor/engine/_arrow_utils.py` *(gezielt `insert_into_view_row_ids_with_base_idx`, `find_visual_row_for_unfiltered_row_from_snapshot`, `materialize_phantom_grid`)*, `src/csv_editor/engine/exporter.py` *(gezielt `csv.Error` bei `quote_char=None` & Post-`os.replace()`-Commit/`_fsync_directory_posix`)*, `src/csv_editor/engine/dates.py` *(gezielt `apply_tz_utc_normalization` als nicht-private Hilfsfunktion exportieren)*, `src/csv_editor/engine/_formula_dates.py` *(gezielt `build_parse_calc_date_expr`)*, `src/csv_editor/engine/recipe.py` *(gezielt `RecipeStep.from_dict`, `Recipe`, `Recipe.validate`, `RecipeRunner`)*, `src/csv_editor/ui/dialogs/recipe_panel.py` *(gezielt `_build_cli_command`, `_on_save_template`)*, `src/csv_editor/main.py` *(gezielt `_run_headless_cli`)*, `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json` *(1:1 neue Keys für `quote_char=None`-Exportfehler, Save-Fehlerdialog, CLI-Abbruch & Validierungsfehler)*. *(Andere Dateien nur bei konkretem Bedarf z. B. Pflicht-Caller-Grep lesen; bestehende öffentliche Signaturen in `types.py`/`csv_engine.py` nicht brechen; `engine/` bleibt 100 % `PySide6`-frei, `ui/` bleibt 100 % `pyarrow`-frei!)*

* **Architektur-Leitplanken (bewusste Korrekturen gegenüber statischen Audit-Vorschlägen):**
  * **Starke `base_row_idx`-Monotonie statt Verzicht auf Binärsuche:** Im gefilterten, unsortierten Modus bleibt `base_row_idx` stets **streng monoton steigend** und **exakt gleich** dem 0-basierten Index in `base_row_ids_path` (erhält `O(log N)`-`Ctrl+G` auf 10M Zeilen und Calc-Einfügeposition nach Aufheben des Filters).
  * **Kein blindes Umschreiben von `read_columns_for_physical_ids()` und kein `ISBLANK`/`COUNTA`-Bruch für CSVs:** `ISBLANK`/`COUNTA` behandeln für CSV-Kompatibilität bewusst `None` und `""` einheitlich als leer; `exporter.py` führt kein Backslash-Escaping bei `quote_char=None` ein (würde Windows-Pfade beschädigen).

* **Aufgaben:**
  1. **Fix `insert_rows_op()` & `base_row_idx`-Monotonie-Invariante (`_editing.py`, `_arrow_utils.py`):**
     * In `insert_rows_op()` bei `is_filtered_unsorted(snapshot)`:
       * Falls `pos == snapshot.visible_rows`: `base_pos = snapshot.total_rows`.
       * Falls `0 <= pos < snapshot.visible_rows`: aktuellen `base_row_idx` an visueller Position `pos` in O(1) auslesen (`base_pos`).
       * Neue Zeilen in `base_row_ids_path` exakt an **`base_pos`** einfügen (statt ans Ende `snapshot.total_rows`).
       * `insert_into_view_row_ids_with_base_idx()` (optionaler Parameter `shift_following_base_by: int = 0`, abwärtskompatibel!) fügt `(new_ids, arange(base_pos, base_pos + count))` an `pos` ein und erhöht alle nachfolgenden `base_row_idx` im selben Stream um `+count`.
     * Dadurch bleiben `find_visual_row_for_unfiltered_row_from_snapshot()` (`O(log N)`-`Ctrl+G`) und der `del_prefix`-Shift in `delete_visual_rows_op()` mathematisch exakt; alle weiteren Stellen, die `view_row_ids_path` mit `base_row_idx` schreiben (`jagged_repair.py`, `operations.py`, `_arrow_utils.py`), gegenprüfen.
  2. **Export-Robustheit (`quote_char=None` & Post-`os.replace()`-Commit) (`exporter.py`, `de.json`, `en.json`):**
     * Im CSV-Export-Fallback `csv.Error` bei `cfg.quote_char is None` sauber abfangen und als lokalisierte Meldung (`t("engine.exporter.quote_none_unrepresentable", ...)`) mit Hinweis auf Trennzeichen/Zeilenumbrüche und Quote-Zeichen ausgeben (bestehende Zieldatei bleibt dank `.part` unberührt).
     * Nach erfolgreichem `_atomic_replace_with_retry(tmp_path, out_path)` ein `replaced = True`-Flag setzen: `tmp_path.unlink(missing_ok=True)` im `except`-Block nur bei `not replaced`, und Fehler in `_fsync_directory_posix()` nach bereits erfolgtem `os.replace()` nur als Best-Effort-Warnung loggen statt den bereits erfolgreichen Export als fehlgeschlagen zu melden.
  3. **Zeitzonen-Parität in `_formula_dates.py` (`dates.py`, `_formula_dates.py`):**
     * Bestehende UTC-Offset-Normalisierung in `dates.py` als nicht-private Hilfsfunktion `apply_tz_utc_normalization(dt_expr, raw_col)` bereitstellen (kein Cross-Module-Import privater `_...`-Funktionen!) und in `_formula_dates.py: build_parse_calc_date_expr()` vor dem Cast auf `pl.Date` anwenden — skalarer und vektorisierter Pfad liefern bei Tages-/Jahreswechseln (`YEAR("2024-01-01T00:30:00+02:00") == 2023`, `YEAR("2023-12-31T23:30:00-02:00") == 2024`) identische Ergebnisse.
  4. **Strikte Rezept-Validierung, Vorabprüfung & Versions-Metadaten (`recipe.py`):**
     * Zentrale Helper `_strict_bool(value, field_name)` (`isinstance(value, bool)`) und `_strict_int(value, field_name)` (`isinstance(value, int) and not isinstance(value, bool)`) durchgängig in `RecipeStep.from_dict()`, `Recipe.from_dict()` und `RecipeRunner` verwenden (verhindert `"false"` → `True`, `1.5` → `1`, `True` → `1`).
     * `Recipe.validate()` ergänzen und in `RecipeRunner.run()` **vor** `load_csv()` ausführen: prüft alle Import-/Export-Parameter, Schrittarten, Filteroperatoren (`VALID_FILTER_OPERATORS`), Pflichtparameter und Typen in `< 1 ms`.
     * Optionale, abwärtskompatible Metadaten `engine_version` (`csv_editor.__version__`) und `polars_version` (`pl.__version__`) in `Recipe` ergänzen (Default `None` beim Laden älterer Rezepte).
  5. **Windows-CLI-Quoting, GUI-Save-Fehlerdialog & CLI-`Ctrl+C` (`recipe_panel.py`, `main.py`, `de.json`, `en.json`):**
     * In `recipe_panel.py: _build_cli_command()` unter Windows statt PowerShell-spezifischer `'...'`-Quotes `subprocess.list2cmdline([filename])` verwenden (funktioniert in `cmd.exe` **und** PowerShell).
     * In `recipe_panel.py: _on_save_template()` `self.build_recipe().save(path)` mit `try ... except Exception as exc:` absichern und bei I/O-/Rechtefehler einen lokalisierten `QMessageBox.warning(...)`-Dialog anzeigen (Parität zu `_on_load_template()`).
     * In `main.py: _run_headless_cli()` einen `CancelToken` an `RecipeRunner.run()` übergeben, temporären `signal.SIGINT`-Handler setzen (`cancel.cancel()`), `OperationCancelledError` / `KeyboardInterrupt` abfangen, sauber lokalisiert auf `stderr` melden und Exit-Code `130` zurückgeben.

* **Akzeptanzkriterien:**
  1. **Row-ID, `base_row_idx` & Undo-Ketten:** Nach *Filtern → Einfügen (Anfang/Mitte/Ende) → `Ctrl+G`* und *Filtern → Einfügen → Löschen* ist `base_row_idx` streng monoton steigend und stimmt 1:1 mit `base_row_ids_path` überein; nach Aufheben des Filters steht die Zeile an ihrer Calc-Position. 25× Edit → 25× Undo → 25× Redo, Undo → neuer Edit → Redo leer sowie kombinierte Sequenzen (*Filtern → Sortieren → Einfügen → Filter entfernen*, *Sortieren → Löschen → Undo*, *Mehrfach Einfügen → Löschen → Filtern*, *Spalten verschieben + Formeln*) sind grün.
  2. **Export- & Datums-Konsistenz:** `quote_char=None`-Export mit Delimiter/Newline wirft eine lokalisierte Fehlermeldung ohne Beschädigung der Zieldatei; ein Fehler in `_fsync_directory_posix()` nach erfolgreichem `os.replace()` meldet keinen fehlgeschlagenen Export; Zeitzonen-Tages-/Jahreswechsel liefern skalar und vektorisiert identische Ergebnisse (`YEAR("2024-01-01T00:30:00+02:00") == 2023`, `YEAR(TRIM(A1))`).
  3. **Rezept- & CLI-Härtung:** `"false"` statt `false`, `1.5`/`True` statt `int` und ungültige Filteroperatoren werden deterministisch mit `ValueError` **vor** dem CSV-Import abgelehnt; GUI- und CLI-Ausführung liefern byte-identische Exporte; ältere Rezepte ohne Versions-Metadaten laden fehlerfrei; Windows-CLI-Befehl nutzt keine `'...'`-Quotes (`cmd.exe`- & PowerShell-tauglich); Save-Schreibfehler im GUI-Panel zeigt Warn-Dialog statt Absturz; CLI bricht bei `SIGINT`/`KeyboardInterrupt` sauber über `CancelToken` mit Exit-Code `130` ab.
  4. Keine bestehenden öffentlichen Signaturen in `types.py`/`csv_engine.py` umbenannt; `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei; `de.json`/`en.json` 1:1 synchron; `uv run ruff check .`, `uv run mypy` und `uv run pytest` komplett grün.

* **Ziel-Tests (während Entwicklung):**
  * `tests/test_phase44_data_export_and_recipe_integrity.py` *(neu anlegen: Filtern → Einfügen → `Ctrl+G`, Filtern → Einfügen → Löschen → `base_row_idx`-Verifikation gegen `base_row_ids_path`, kombinierte Operations-Sequenzen & 25× Undo/Redo-Kette, lokalisierte `quote_char=None`-Export-Fehlermeldung & Post-`os.replace()`-`_fsync_directory_posix`-Fehler, Zeitzonen-Tages-/Jahreswechsel-Parität in `_formula_dates.py`, `"false"`/`1.5`/`True` & unbekannter Filteroperator vor Import abgelehnt, deaktivierter Löschschritt, GUI-vs-CLI-Byte-Parität, Abwärtskompatibilität alter Rezepte, Windows-`_build_cli_command()`, `_on_save_template()` bei `PermissionError`, CLI `SIGINT`/`CancelToken` Exit-Code `130`)*
  * `tests/test_phase42_filtered_row_numbers.py`
  * `tests/test_engine_editoops_undo.py`
  * `tests/test_engine_invariants.py`
  * `tests/test_phase40b_export_and_import.py`
  * `tests/test_phase34e_calc_functions.py`
  * `tests/test_dates.py`
  * `tests/test_formulas_and_python.py`
  * `tests/test_recipe_and_codegen.py`
  * `tests/test_phase31_security_and_benchmark.py`
  * `tests/test_i18n.py`
* **Abschluss-Check (am Ende von Phase 44):** `uv run ruff check .`, `uv run mypy`, volle Suite `uv run pytest`, danach Status von Phase 44 auf `abgeschlossen` setzen.

---

### Phase 45 (Spaltenfilter-Upgrade: „Nicht einzigartig“ (`non_unique`) & „Einzigartig“ (`is_unique`) in Setz-Reihenfolge, ~0,5–1 Tag)

> **Status:** `abgeschlossen`
> **Relevante Dateien:** `src/csv_editor/engine/types.py` *(additiv `FilterOperator` erweitern)*, `src/csv_editor/engine/operations.py` *(gezielt `_compile_filter_plan`, `_apply_filter_plan`, `apply_filters_and_sort_op`)*, `src/csv_editor/engine/recipes.py` *(prüfen, ob neue `FilterOperator`-Werte sauber serialisiert/validiert werden)*, `src/csv_editor/ui/dialogs/autofilter.py`, `src/csv_editor/ui/main_window.py` *(nur `open_autofilter_dialog` für stabile Setz-Reihenfolge gezielt prüfen)*, `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`. *(Andere Dateien nur bei konkretem Bedarf z. B. Pflicht-Caller-Grep auf `FilterOperator` lesen; bestehende öffentliche Signaturen nicht brechen; `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei!)*

* **Fachliche Semantik:**
  * **`non_unique` („Nicht einzigartig / Duplikate“):** Behält alle Zeilen, deren Wert in der Filterspalte **`> 1`-mal** vorkommt (zeigt also alle beteiligten Duplikat-Zeilen zum Prüfen, Vergleichen, Sortieren oder gezielten Löschen).
  * **`is_unique` („Einzigartig“):** Behält alle Zeilen, deren Wert in der Filterspalte **genau `1`-mal** vorkommt.
  * **Leere Zellen (`None` / `""`):** Werden standardmäßig **nicht** als Duplikate gezählt (leere Werte matchen weder `non_unique` noch erzeugen 50.000 Leerzeilen einen Fehlalarm; auch bei `is_unique` bleiben leere Zellen konsistent ausgeschlossen).
  * **Groß-/Kleinschreibung:** Nutzt die bestehende `case_sensitive`-Checkbox aus `FilterCondition` / `AutoFilterDialog` (Default `False` = Groß-/Kleinschreibung wird ignoriert, z. B. `"abc"` und `"ABC"` gelten als gleich; Unterscheidung gilt **nur**, wenn die Checkbox aktiv gesetzt ist).
  * **Auswertungs-Reihenfolge (Setz-Reihenfolge entscheidet):** Filter in `active_filters` werden in exakt der Reihenfolge ausgewertet, in der sie gesetzt wurden. Wird z. B. zuerst `Land = DE` und danach `Kunden_ID = non_unique` gesetzt, zählen Duplikate innerhalb der `DE`-Zeilen; wird umgekehrt zuerst `Kunden_ID = non_unique` und danach `Land = DE` gesetzt, werden zuerst global mehrfache Kunden-IDs ermittelt und anschließend auf `DE` eingeschränkt.

* **Aufgaben:**
  1. **Vertrag & Rezept-Unterstützung (`types.py`, `recipes.py`):**
     * `FilterOperator` in `src/csv_editor/engine/types.py` rein additiv um `"non_unique"` und `"is_unique"` ergänzen.
     * In `recipes.py` (falls Operatoren explizit whitelisted/validiert werden) `"non_unique"` und `"is_unique"` aufnehmen, damit Rezepte inkl. CLI `csv-editor run` die neuen Filter sauber reproduzieren.
  2. **Out-of-Core-sichere 2-Pass-Filterausführung in Setz-Reihenfolge (`operations.py`):**
     * Wenn `filters` keine Aggregationsoperatoren (`non_unique`/`is_unique`) enthält, bleibt der bestehende schnelle 1-Pass-Streaming-Pfad **100 % unverändert**.
     * Sobald mindestens eine `non_unique`-/`is_unique`-Bedingung enthalten ist, `filters` entlang der Setz-Reihenfolge in Stufen segmentieren:
       * Vorgelagerte zeilenlokale Filter schränken den aktuellen `UInt32`-Zeilenbestand ein.
       * Für jede `non_unique`-/`is_unique`-Stufe im 1. Pass mit striktem **Projektions-Pushdown** (nur die eine Filterspalte) die Menge der doppelt vorkommenden, nicht-leeren Schlüssel (`count > 1`) per Polars-Streaming (`group_by(...).len().filter(pl.col("len") > 1)`, im Eco-/OOC-Fall über temporäre gespillte Scratch-IPC-Datei via `TempStore` + `pl.scan_ipc(..., memory_map=False)` + `collect(engine="streaming")`) berechnen.
       * **Speicher-Trick für `is_unique`:** Auch für `is_unique` niemals alle N eindeutigen Werte im RAM sammeln, sondern ebenfalls `duplicated_values` (`count > 1`) berechnen und im 2. Pass invertieren (nicht-leer UND nicht in `duplicated_values` bzw. Polars-Streaming-Anti-Join bei sehr vielen Duplikat-Keys).
       * Alle nachfolgenden zeilenlokalen Filter laufen wie gewohnt auf den überlebenden `UInt32`-Zeilen-IDs; `base_row_idx` (Phase 42 Original-Zeilennummern) und optionales anschließendes Sortieren bleiben 100 % intakt.
  3. **UI & i18n (`autofilter.py`, `main_window.py`, `locales/de.json`, `locales/en.json`):**
     * Im `AutoFilterDialog` (`_get_condition_operators()`) die beiden neuen Einträge *„Nicht einzigartig (Duplikate)“* (`non_unique`) und *„Einzigartig“* (`is_unique`) ergänzen.
     * In `_update_condition_inputs()` die Werte-Eingabefelder (`_val1_edit`, `_val2_edit`) für `non_unique`/`is_unique` analog zu `is_empty`/`not_empty` ausblenden/deaktivieren, während die `case_sensitive`-Checkbox aktiv bleibt.
     * In `MainWindow.open_autofilter_dialog()` prüfen, dass die Setz-Reihenfolge in `active_filters` konsistent erhalten bleibt (neu hinzugefügte Filter am Ende; beim bloßen Anpassen eines bestehenden Filters derselben Spalte optional Position bewahren oder konsistent dokumentieren).
     * Alle neuen Texte 1:1 synchron in `de.json` und `en.json` pflegen.

* **Akzeptanzkriterien:**
  1. `non_unique` liefert alle Zeilen, deren nicht-leerer Spaltenwert `>= 2`-mal vorkommt; `is_unique` liefert alle Zeilen mit nicht-leerem Wert, der genau `1`-mal vorkommt; `None`/`""` werden nicht fälschlich als Duplikate gewertet.
  2. `case_sensitive=False` vs. `case_sensitive=True` unterscheidet bei Textspalten korrekt zwischen `"abc"` und `"ABC"`.
  3. Die Setz-Reihenfolge zweier Filter (z. B. `[B == "DE", A non_unique]` vs. `[A non_unique, B == "DE"]`) liefert deterministisch die jeweils erwarteten Ergebnisse.
  4. Funktioniert korrekt bei `EditOverlay`-Änderungen, nach Zeilen-Löschen/-Einfügen (`base_row_ids_path` + Phase-42-Original-Zeilennummern), in Kombination mit Sortierung sowie im `"eco"`-Modus (Out-of-Core ohne OOM) und in `.csvrecipe.json`-Rezepten.
  5. `de.json`/`en.json` 1:1 synchron; `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei; `uv run ruff check .`, `uv run mypy` und `uv run pytest` komplett grün.

* **Ziel-Tests (während Entwicklung):**
  * `tests/test_phase45_unique_filters.py` *(neu anlegen: `non_unique` & `is_unique` auf Strings/Zahlen/Nulls/Leerstrings, `case_sensitive` True/False, Setz-Reihenfolge `[B=="DE", A non_unique]` vs. `[A non_unique, B=="DE"]`, `EditOverlay`-Overrides, `base_row_ids_path` + Phase-42-Original-Zeilennummern, Kombination mit Sortierung, Eco-/OOC-Modus, Rezept-Roundtrip, `AutoFilterDialog`-UI-Eingabefelder & Bedingungsbau)*
  * `tests/test_filter_sort_mass_ops.py`
  * `tests/test_phase42_filtered_row_numbers.py`
  * `tests/test_recipe_and_codegen.py`
  * `tests/test_i18n.py`
* **Abschluss-Check (am Ende von Phase 45):** `uv run ruff check .`, `uv run mypy`, volle Suite `uv run pytest`, danach Status von Phase 45 auf `abgeschlossen` setzen.

---

### Phase 46 (UI-Responsiveness, Windows-Qt-Timer-Hygiene & Mehrstufiger Standardfilter mit `UND` / `ODER`, „Daten“-Menüpunkt & Calc-Toolbar-Symbol, ~1,5 Tage)

> **Status:** `abgeschlossen`
> **Relevante Dateien:** `src/csv_editor/engine/types.py` *(additiv optionale Felder auf `FilterCondition`)*, `src/csv_editor/engine/operations.py` *(gezielt `_compile_filter_plan`, `_apply_filter_plan`, `apply_filters_and_sort_op`)*, `src/csv_editor/engine/recipe.py` *(Serialisierung/Deserialisierung & `Recipe.validate()` für optionale `stage`/`combinator`-Felder)*, `src/csv_editor/ui/dialogs/import_wizard.py` *(gezielt `_rebuild_column_dropdowns` & Popup-Breite)*, `src/csv_editor/ui/dialogs/jagged_repair_dialog.py` *(gezielt `QComboBox`-Erzeugung in `rules_table`)*, `src/csv_editor/ui/dialogs/standard_filter_dialog.py` *(neu)*, `src/csv_editor/ui/workers.py`, `src/csv_editor/ui/table_model.py` *(gezielt `_estimate_col_values_bytes`, `_store_page`, `_on_page_loaded`, `debounce_ms`)*, `src/csv_editor/ui/main_window.py` *(gezielt Icon-Helper, Toolbar-Buttons, `data_menu`, `open_standard_filter_dialog`, `open_autofilter_dialog`, `_update_ui_state`, modale `Dialog(...)`-`deleteLater()`-Aufrufstellen)*, `src/csv_editor/ui/table_view.py` *(Spaltenkopf-Filter-Indikator für aktive Filter aus dem Standardfilter prüfen)*, `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`. *(Andere Dateien nur bei konkretem Bedarf z. B. Pflicht-Caller-Grep auf `FilterCondition` lesen; bestehende öffentliche Signaturen nicht brechen; `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei!)*

* **Hintergrund & Architektur-Konzept:**
  * **Windows-Qt-6.12-Timer-Ursache (reproduziert):** Qt 6 stuft unter Windows **jeden** Timer mit `interval <= 20 ms` (selbst `CoarseTimer`) als WinMM-`PreciseTimer` (`timeSetEvent`, hartes Limit von **16 gleichzeitigen Timern pro Prozess**) ein. `QComboBox.setSizeAdjustPolicy()` + `setMinimumContentsLength()` pro Spalte in `ImportWizardDialog` / `JaggedRepairDialog` lösen 20-ms-Timer-Kaskaden aus (`48×` Warnungen bei 40 Spalten); zusätzlich belegt `DebouncedPageFetcher` mit `debounce_ms=15` einen WinMM-Slot, und modale Dialoge mit `parent=self` werden in `MainWindow` bislang nicht per `deleteLater()` freigegeben.
  * **Stufen-Modell für den Standardfilter (löst Reihenfolge UND `UND`/`ODER`-Klammerung eindeutig):** Ein Filter besteht aus einer geordneten Liste von **Stufen (`Stufe 1`, `Stufe 2`, …)**, die **streng nacheinander** (logisches `UND` in definierter Ausführungsreihenfolge) laufen (`Stufe 1` ➜ `Stufe 2` ➜ …). **Innerhalb einer Stufe** werden beliebig viele Bedingungen über **`UND`** oder **`ODER`** verknüpft (jede Stufe = sichtbare Klammergruppe, keine versteckten Präzedenz-Fallen!). Oben im Dialog zeigt eine **Live-Klartext-Vorschau** die exakte Auswertungs-Pipeline (z. B. `1. (Land = "DE")  ➜  2. (Kunden_ID nicht einzigartig ODER Kunden_ID ist leer)`). Spalten-Autofilter erscheinen automatisch als Stufen in ihrer Setz-Reihenfolge und lassen sich per `↑`/`↓` umsortieren oder per `ODER` erweitern.

* **Aufgaben:**
  1. **Windows-20-ms-`PreciseTimer`-Eliminierung, Scroll-Debouncer, Dialog-Cleanup & PageCache-Offload (`import_wizard.py`, `jagged_repair_dialog.py`, `workers.py`, `table_model.py`, `main_window.py`):**
     * In `ImportWizardDialog._rebuild_column_dropdowns()` und `JaggedRepairDialog` die Massen-`QComboBox`-Erzeugung (z. B. gemeinsame kleine Hilfs-Subklasse mit lazy `showPopup()`-Breite ohne `adjustComboBoxSize()`-20-ms-Timer-Flut — auch direkt im neuen `StandardFilterDialog` wiederverwendbar!) so umbauen, dass bei **40–200 Spalten** **0** `registerTimer`-/`precise timer`-Warnungen entstehen, während `column_type_combo_for(col_idx)` und Popup-Breite (`>= 220 px`) 100 % erhalten bleiben.
     * Standard-`debounce_ms` in `DebouncedPageFetcher` und `VirtualCsvTableModel` von `15` ms auf **`21` ms** mit explizitem `Qt.TimerType.CoarseTimer` anheben (explizites `debounce_ms=0` für synchrone Unit-Tests unverändert sofort-dispatchend).
     * Alle kurzlebigen modalen Dialoge in `MainWindow` (inkl. dem neuen `StandardFilterDialog`), die mit `parent=self` erzeugt werden, nach Abschluss sauber per `try ... finally: dlg.deleteLater()` freigeben (persistente Dialoge wie `self._find_dialog` bleiben unangetastet).
     * `_estimate_col_values_bytes()` (exakt dieselbe Formel, keine Datenkopien!) in `_PageFetchRunnable.run()` im Hintergrundthread vorab berechnen und an `VirtualCsvTableModel._store_page()` als optionale Parameter (`col_byte_estimates` / `row_numbers_bytes`) übergeben (Fallback auf unveränderte Berechnung für synchrone Aufrufe / Legacy-Payloads; Byte-Cap & LRU-Verhalten bitgenau identisch).
  2. **Abwärtskompatibles Mehrstufen-Filter-Modell & Rezepte (`types.py`, `recipe.py`):**
     * `FilterCondition` in `types.py` rein additiv um zwei optionale Felder erweitern: `stage: int = 0` und `combinator: Literal["and", "or"] = "and"`.
     * `recipe.py` speichert, lädt und validiert (via `Recipe.validate()` aus Phase 44!) `stage` (`_strict_int`, `>= 0`) und `combinator` (`"and"` / `"or"`) sauber; ältere Rezepte ohne diese Felder bleiben 100 % kompatibel (`stage=0`, `combinator="and"`).
  3. **Vektorisierte & Out-of-Core-sichere Stufen-Engine (`operations.py`):**
     * `apply_filters_and_sort_op()` gruppiert `filters` nach aufsteigender `stage`:
       * **Fast-Path (nur zeilenlokale Bedingungen):** Alle Stufen als eine kombinierte boolesche Polars-Expression in **einem einzigen** 65k-Batch-Pass auswerten (0 Extra-I/O).
       * **Python-Regex-Fallback mit `ODER`:** Jede Bedingung der Stufe als boolesche `pl.Series`-Maske auswerten und erst am Ende der Stufe per `&`/`|` verknüpfen (kein vorzeitiges `df.filter()`).
       * **Stufen mit `non_unique` / `is_unique`:** Pipeline an jeder Aggregations-Stufe teilen; vorgelagerte Stufen reduzieren zuerst den `UInt32`-Zeilenbestand; darauf berechnet die Stufe per Polars-Streaming (Out-of-Core-sicher über `TempStore`) die Duplikat-Maske und verknüpft sie innerhalb der Stufe sauber mit `ODER`/`UND`-Geschwisterbedingungen (z. B. `(A non_unique) | (A is_empty)`). `base_row_idx` und Sortierung bleiben 100 % intakt.
  4. **Standardfilter-Dialog, LibreOffice-Toolbar-Symbol & „Daten“-Menüpunkt (`standard_filter_dialog.py`, `main_window.py`, `table_view.py`, `de.json`, `en.json`):**
     * Neuer `StandardFilterDialog(QDialog)` mit Live-Pipeline-Vorschau, Stufen-Karten (`Stufe 1`, `Stufe 2`, …), Spalten-/Operator-Auswahl (alle `FilterOperator`s inkl. `non_unique`, `is_unique`, `regex`, `between`, …), dynamischen Wertfeldern, `case_sensitive`-Checkbox (Default `False`!), Regex-Live-Validierung, `UND`/`ODER`-Auswahl innerhalb einer Stufe sowie `↑`/`↓`/Entfernen-Buttons für Bedingungen und Stufen (`+ Bedingung`, `+ Neue Stufe (danach)`, `Alle Filter zurücksetzen`, `Abbrechen`, `Anwenden`).
     * Schlankes, theme-kompatibles Vektor-Icon via `QPainterPath`: stilisiertes LibreOffice-Calc-Filtertrichter-Symbol mit Regelbalken (Normal/Disabled, Hell/Dunkel-Theme).
     * Neue `QAction` `action_standard_filter` (*„Standardfilter…“* / *„Standard Filter…“*) im Menü **„Daten“** (`data_menu`, oberhalb *„Alle Filter zurücksetzen“*) sowie als eigener Symbol-Button in der **Toolbar**.
     * In `MainWindow.open_autofilter_dialog()` neue Spalten-Autofilter auf die nächste freie `stage` setzen; alle neuen Texte 1:1 synchron in `de.json` und `en.json`.

* **Akzeptanzkriterien:**
  1. **Timer-Hygiene & UI-Responsiveness:** `ImportWizardDialog` (40+ Spalten), `JaggedRepairDialog` (30+ Spalten) und `StandardFilterDialog` erzeugen über `qInstallMessageHandler` **0** `registerTimer`-/`precise timer`-Warnungen; `DebouncedPageFetcher` nutzt `debounce_ms >= 21` + `CoarseTimer` (0 WinMM-Slots); kurzlebige Dialoge werden per `deleteLater()` freigegeben; `_estimate_col_values_bytes()` läuft im `_PageFetchRunnable` statt auf dem GUI-Thread bei bitgenau identischen Cache-Bytes/LRU.
  2. **Standardfilter UI & Semantik:** Menü **„Daten“** und Toolbar zeigen *„Standardfilter…“* mit LibreOffice-ähnlichem Filtertrichter-Icon; `Stufe 1: (B = "DE") ➜ Stufe 2: (A non_unique ODER A is_empty)` vs. umgekehrte Reihenfolge liefern exakt die erwarteten Zeilensätze; `UND`/`ODER` funktionieren mit Python-Regex-Fallbacks, `EditOverlay`, `case_sensitive` (Default `False`), `base_row_idx` & Sortierung.
  3. **Performance & Rezepte:** Reine zeilenlokale Mehrstufen-Filter laufen weiter in einem 65k-Batch-Pass; `non_unique`/`is_unique`-Stufen laufen Out-of-Core-sicher im `"eco"`-Modus; alte & neue `.csvrecipe.json`-Rezepte (inkl. `Recipe.validate()` & CLI) unterstützen `stage`/`combinator` abwärtskompatibel.
  4. `de.json`/`en.json` 1:1 synchron; `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei; `uv run ruff check .`, `uv run mypy` und `uv run pytest` komplett grün.

* **Ziel-Tests (während Entwicklung):**
  * `tests/test_phase46_ui_hygiene_and_standard_filter.py` *(neu anlegen: `qInstallMessageHandler` 0 `registerTimer`-Warnungen für 40-Spalten-`ImportWizardDialog`, 30-Spalten-`JaggedRepairDialog` & `StandardFilterDialog`, `DebouncedPageFetcher` `CoarseTimer` & `debounce_ms >= 21`, Dialog-`deleteLater()`-Cleanup in `MainWindow`, `_PageFetchRunnable`-Byte-Vorabberechnung inkl. Legacy-Fallback, `OR`/`AND` innerhalb einer Stufe inkl. Python-Regex-Fallback, mehrstufige Pipeline `[B=="DE"] -> [A non_unique OR A is_empty]` vs. umgekehrte Stufenreihenfolge, `case_sensitive` Default `False` vs. `True`, Eco-/OOC-Modus, Rezept-Roundtrip & `Recipe.validate()`-Abwärtskompatibilität, `StandardFilterDialog`-UI inkl. `↑`/`↓` & Live-Vorschau, `MainWindow`-Menüpunkt unter „Daten“ + Toolbar-Button mit nicht-leerem `QIcon`)*
  * `tests/test_import_wizard_column_dropdowns.py`
  * `tests/test_jagged_repair.py`
  * `tests/test_phase34c_viewport_optimizations.py`
  * `tests/test_phase40e_ui_and_responsiveness.py`
  * `tests/test_ui_table_and_clipboard.py`
  * `tests/test_phase45_unique_filters.py`
  * `tests/test_filter_sort_mass_ops.py`
  * `tests/test_phase27_regex_filter.py`
  * `tests/test_phase42_filtered_row_numbers.py`
  * `tests/test_recipe_and_codegen.py`
  * `tests/test_i18n.py`
* **Abschluss-Check (am Ende von Phase 46):** `uv run ruff check .`, `uv run mypy`, volle Suite `uv run pytest`, danach Status von Phase 46 auf `abgeschlossen` setzen.

---

### Phase 47 (Reaktive Zellformel-Neuberechnung, Zyklen-Erkennung & `F9`-Recalc mit Zero-Overhead bei formelfreien Tabellen, ~1–1,5 Tage)

> **Status:** `abgeschlossen`
> **Relevante Dateien:** `src/csv_editor/engine/_formula_recalc.py` *(neu: schlankes internes Modul für Abhängigkeitsanalyse, topologische Auswertung & Zyklen-Erkennung auf `cur_formulas`)*, `src/csv_editor/engine/calc_parser.py` *(gezielt AST-Referenzextraktion & Fehlercode für Zyklen)*, `src/csv_editor/engine/_editing.py` *(gezielt `set_cells_op`, `materialize_and_set_cells_op`, `clear_cells_op`, `paste_tsv_op`)*, `src/csv_editor/engine/csv_engine.py` *(optionale Fassaden-Methode `recalculate_formulas(...)` für `F9`, Integration in Edit-Commits)*, `src/csv_editor/ui/main_window.py` *(gezielt `F9`-Shortcut & Menüeintrag „Formeln neu berechnen“ im Daten-/Bearbeiten-Menü)*, `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json` *(1:1 neue Keys für `F9`-Recalc & Zyklen-Fehlerdetail)*. *(Andere Dateien nur bei konkretem Bedarf lesen; bestehende öffentliche Signaturen in `types.py`/`csv_engine.py` nicht brechen; `engine/` bleibt 100 % `PySide6`-frei!)*

* **Architektur-Leitplanken:**
  * **Zero-Overhead bei 10M-Zeilen-Tabellen ohne Zellformeln:** Wenn `cur_formulas` leer ist (99 % normaler CSV-Bearbeitungen), kostet der Hook exakt einen O(1)-Boolean-Check (`0 ns` Overhead, kein Scannen, kein Abhängigkeitsgraph).
  * **Spaltenformeln (`add_computed_column`) bleiben Wert-Export:** Nur explizit in `cur_formulas` gespeicherte Zellformeln werden reaktiv neu berechnet (kein 10M-Knoten-Live-Graph!).
  * **Schutzgrenze für Auto-Fill-Großmengen:** Übersteigt die Anzahl betroffener abhängiger Zellformeln eine konfigurierbare Synchron-Grenze (z. B. `AUTO_RECALC_CELL_LIMIT = 2_000`), blockiert ein normaler Zell-Edit nicht die UI; stattdessen kann der Nutzer (oder ein Hintergrund-Worker) die vollständige Neuberechnung gezielt über `F9` / `recalculate_formulas()` anstoßen.

* **Aufgaben:**
  1. **Abhängigkeits-Extraktion & topologischer Recalc (`_formula_recalc.py`, `calc_parser.py`):**
     * Aus dem geparsten Calc-AST jeder Formel in `cur_formulas` alle referenzierten Zellen (`CellRef`), Bereiche (`RangeRef`) und Spalten extrahieren.
     * Betroffene Formeln nach Zell-/Spalten-Änderungen transitiv ermitteln (`A1` geändert → `B1 = =A1*2` → `C1 = =B1+10`) und in topologischer Reihenfolge gegen das aktualisierte `EditOverlay` neu auswerten.
     * Direkte (`A1 = =A1+1`) und indirekte Zyklen (`A1 = =B1`, `B1 = =A1`) sauber erkennen und mit Calc-Fehler (`#REF!` / `#CIRC!` bzw. lokalisierter Diagnose in `formula_errors`) statt Endlosschleife beantworten.
  2. **Integration in Edit-Operationen & Undo/Redo (`_editing.py`, `csv_engine.py`):**
     * Nach `set_cells_op()`, `materialize_and_set_cells_op()`, `clear_cells_op()` und `paste_tsv_op()` bei nicht-leerem `cur_formulas` automatisch betroffene abhängige Zellformeln im selben atomaren Snapshot-/Undo-Schritt aktualisieren (ein `Undo` stellt Ausgangszelle **und** vorherige Formel-Ergebnisse atomar wieder her!).
     * Neue öffentliche Fassaden-Methode `CsvEngine.recalculate_formulas(cancel=..., progress=...)` für manuelle Voll-Neuberechnung aller Zellformeln (inkl. `TODAY()`/`NOW()` oder nach Überschreiten der Auto-Recalc-Grenze).
  3. **UI-Anbindung `F9` & i18n (`main_window.py`, `de.json`, `en.json`):**
     * Aktion „Formeln neu berechnen“ (`F9`) im Menü ergänzen; läuft bei Bedarf asynchron im Hintergrund-Worker mit `CancelToken` und aktualisiert Viewport + Statusbar-Meldung.
     * Alle neuen sichtbaren Strings 1:1 in `de.json` und `en.json` pflegen.
  4. **Umfassende Tests inkl. unabhängiger LibreOffice-Referenzwerte (`tests/test_phase47_formula_recalc.py`):**
     * Einfache Kette (`A1 → B1 → C1`), Bereichsformel (`=SUMME(A1:A5)` nach Änderung an `A3`), direkter & indirekter Zyklus, `Undo`/`Redo` nach Recalc, Sortieren/Filtern + Änderung einer referenzierten Zelle + Recalc, `F9`-Voll-Recalc, Zero-Overhead-Prüfung ohne Zellformeln sowie unabhängige LibreOffice-Calc-Referenzfälle (`=RUNDEN(1,25;1)`, `=SUMME(1;2;3)`, gemischte DE/EN-Syntax).

* **Akzeptanzkriterien:**
  1. Ändern von `A1` von `10` auf `20` aktualisiert `B1` (`=A1*2`) auf `40` und `C1` (`=B1+5`) auf `45` im selben atomaren Undo-Schritt; ein `Undo` stellt `A1=10, B1=20, C1=25` exakt wieder her.
  2. Direkte und indirekte Zyklen führen niemals zu Rekursionsabbruch/Freeze, sondern liefern deterministisch einen Calc-Fehler mit Diagnose.
  3. Bei Tabellen ohne Zellformeln (`cur_formulas == {}`) entsteht messbar kein Overhead im Edit-Pfad.
  4. `recalculate_formulas()` (`F9`) berechnet alle aktiven Zellformeln korrekt neu (inkl. gefilterter/sortierter Ansichten) und unterstützt `CancelToken` & `Undo`.
  5. `engine/` `PySide6`-frei, `de.json`/`en.json` 1:1 synchron; `uv run ruff check .`, `uv run mypy` und `uv run pytest` komplett grün.

* **Ziel-Tests (während Entwicklung):**
  * `tests/test_phase47_formula_recalc.py` *(neu anlegen)*
  * `tests/test_formulas_and_python.py`
  * `tests/test_phase34e_calc_functions.py`
  * `tests/test_engine_editoops_undo.py`
  * `tests/test_i18n.py`
* **Abschluss-Check (am Ende von Phase 47):** `uv run ruff check .`, `uv run mypy`, volle Suite `uv run pytest`, danach Status von Phase 47 auf `abgeschlossen` setzen.

---

### Phase 48 (Gezieltes Wartbarkeits- & Entschlackungs-Refactoring: Monolith-Zerlegung, Duplikat-Abbau, Recalc-Härtung & CI bei 100 % stabilen Verträgen, ~2,5–3,5 Tage)

> **Status:** `abgeschlossen` *(Teilpakete: 48a `abgeschlossen` · 48b `abgeschlossen` · 48c `abgeschlossen` · 48d `abgeschlossen` · 48e `abgeschlossen`)*
> **Relevante Dateien:**
> * **48a (`_editing.py` & Duplikat-Bereinigung):** `src/csv_editor/engine/_editing.py`, `src/csv_editor/engine/_cell_shift.py` *(neu)*, `src/csv_editor/engine/_polars_bootstrap.py`, `src/csv_editor/engine/temp_store.py` *(nur Mount-/Tmpfs- & `mkdir_private`-Helfer)*, `src/csv_editor/engine/importers/__init__.py`, `src/csv_editor/engine/importers/json_importer.py`, `src/csv_editor/engine/importers/xml_importer.py`, `src/csv_editor/ui/dialogs/_widgets.py` *(oder `_presets.py`)*, `src/csv_editor/ui/dialogs/export_dialog.py`, `src/csv_editor/ui/dialogs/import_wizard.py`, `src/csv_editor/ui/dialogs/text_to_cols.py`, `src/csv_editor/ui/dialogs/settings_dialog.py`.
> * **48b (`formulas.py`-Entkopplung):** `src/csv_editor/engine/formulas.py` *(bleibt stabile Fassade mit Re-Exports)*, `src/csv_editor/engine/_calc_compiler.py` *(neu)*, `src/csv_editor/engine/_expression_ops.py` *(neu)*.
> * **48c (`operations.py`-Domänen-Split):** `src/csv_editor/engine/operations.py` *(bleibt stabile Fassade mit Re-Exports)*, `src/csv_editor/engine/_ops_filter_sort.py` *(neu)*, `src/csv_editor/engine/_ops_find_replace.py` *(neu)*, `src/csv_editor/engine/_ops_stats_mass.py` *(neu)*.
> * **48d (`main_window.py`-Menü/Action-Entlastung):** `src/csv_editor/ui/main_window.py` *(gezielt `_build_actions_and_menus` & Icon-Builder)*, `src/csv_editor/ui/_main_window_actions.py` *(neu)*.
> * **48e (Formel-Recalc-Härtung & Push/PR-CI):** `src/csv_editor/engine/_formula_recalc.py`, `src/csv_editor/engine/csv_engine.py` *(gezielt Filter-/Recalc-Übergang)*, `tests/test_phase47_formula_recalc.py`, `.github/workflows/ci.yml` *(neu)*.
> *(Pflicht-Caller-Check vor jeder Auslagerung; KEINE bestehenden öffentlichen Klassen-, Funktions- oder Modulpfade umbenennen/entfernen; keine neuen Cross-Module-Imports privater `_...`-Funktionen; `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei!)*

* **Architektur-Leitplanken & explizite Nicht-Ziele:**
  * **Performance-Kerne nicht antasten:** `TempStore`-Spilling/Budgeting, Eco/Auto/Turbo-Strategien, Arrow-65k-Batch-Verarbeitung, `_out_of_core.py`, atomarer Export (`exporter.py`), Fast-Import vs. Fehlertoleranz-Fallback (`importer.py`) sowie `EditOverlay` bleiben in ihrer Logik unangetastet.
  * **Keine Über-Modularisierung auf Vorrat:** `_autofill.py`, `importer.py`, `exporter.py`, `table_view.py` und `jagged_repair.py` werden nicht präventiv zerlegt; kein schwergewichtiges `controllers/`-Framework für `MainWindow`.
  * **100 % Verhaltens- & Vertrags-Parität:** Alle bestehenden Import-Pfade (`csv_editor.engine.formulas`, `csv_editor.engine.operations`, `csv_editor.engine._editing`, `MainWindow`-Attribute/-Slots) bleiben durch saubere Re-Exports bzw. Fassaden-Methoden kompatibel.

* **Aufgaben (schrittweise in 5 kompakten Teilpaketen umsetzbar):**
  1. **48a – `_editing.py` aufräumen & echte Code-Duplikate kürzen:**
     * `delete_cells_shift_op` (951 Zeilen) in `src/csv_editor/engine/_cell_shift.py` auslagern und intern sauber nach Strategien gliedern (kleines Overlay, Identity-Streaming, gefiltertes Streaming, vertikal vs. horizontal) — Algorithmen **nicht** künstlich zu einem Einheits-Pfad verschmelzen; `delete_cells_shift_op` in `_editing.py` re-exportieren.
     * Doppelte Zell-/Formel-Update-Schleife aus `set_cells_op` und `materialize_and_set_cells_op` in einen gemeinsamen internen Batch-Helper zusammenführen (ohne pro-Zelle-Overhead).
     * Doppelte Phantom-Materialisierungs- & Cleanup-Struktur in `materialize_and_fill_selection_op` und `materialize_and_fill_selection_blocks_op` über gemeinsamen internen Helper vereinfachen.
     * Echte modulübergreifende Duplikate abbauen:
       * `temp_store.py`: duplizierte Linux-Mount-/Tmpfs- & `0o700`-Mkdir-Logik über öffentliche Stdlib-Helfer aus `_polars_bootstrap.py` (`is_tmpfs_path_stdlib`, `mkdir_private`) wiederverwenden (ohne `_polars_bootstrap.py` mit Heavy-Imports zu belasten).
       * `ui/dialogs/`: identische Presets (`get_delimiter_presets()`, `get_import_date_target_formats()`) zentral in `ui/dialogs/_widgets.py` (oder `_presets.py`) bündeln und in `export_dialog.py`, `import_wizard.py`, `text_to_cols.py` und `settings_dialog.py` nutzen.
       * `engine/importers/`: identisches `unique_headers()` zwischen `json_importer.py` und `xml_importer.py` in `importers/__init__.py` (oder `importers/_common.py`) zusammenführen.
  2. **48b – `formulas.py` (4.633 Zeilen) entkoppeln:**
     * `FormulaCompiler` (1.587 Zeilen) in `src/csv_editor/engine/_calc_compiler.py` auslagern und die 1.241-Zeilen-Methode `_compile` intern in klare Funktionsgruppen-Methoden/Dispatch-Helfer (Arithmetik/Logik, Text, Datum, Aggregat/Lookup) strukturieren.
     * Berechnete Spalten (Python-/Polars-Expressions: `_build_polars_expr_from_text`, `_analyze_python_expr_columns`, `_eval_python_batch`, `eval_batch_polars_series`, `preview_expression_op`, `apply_expression_column_op`) in `src/csv_editor/engine/_expression_ops.py` auslagern.
     * `formulas.py` re-exportiert alle bisher dort verfügbaren Symbole unverändert (Null Bruch in den 20+ Formel-Testdateien).
  3. **48c – `operations.py` (4.128 Zeilen) nach Domänen trennen:**
     * Filter/Sort (`_build_filter_expr`, `_evaluate_staged_filters_to_row_ids`, `apply_filters_and_sort_op`, `distinct_column_sample_op`) nach `_ops_filter_sort.py` auslagern.
     * Suchen & Ersetzen (`find_next_op`, `replace_all_op`, `replace_in_selection_op`) nach `_ops_find_replace.py` auslagern.
     * Auswahl-Statistiken & Massen-Operationen (`compute_selection_stats_op`, `delete_every_nth_row_op`, `deduplicate_op`, `transform_text_op`, `split_text_to_columns_op`) nach `_ops_stats_mass.py` auslagern.
     * `operations.py` bleibt dünne Fassade mit stabilen Re-Exports aller öffentlichen `*_op`-Funktionen.
  4. **48d – `main_window.py` gezielt entlasten (fassaden-schonend):**
     * Den 351-Zeilen-Block `_build_actions_and_menus()` sowie die lokalen `QPainterPath`-Icon-Builder-Funktionen in `src/csv_editor/ui/_main_window_actions.py` auslagern.
     * Sämtliche `QAction`-Attribute (`self.action_...`), Menüs und Slots auf `MainWindow` bleiben 1:1 unter identischen Namen erhalten (Null Bruch in den 37 `main_window`-Testdateien).
  5. **48e – Formel-Recalc-Härtung, Tarjan-Edge-Case-Tests & Push/PR-CI:**
     * **Ausgefilterte Formeln nach Filter-Entfernen (`_formula_recalc.py`, `csv_engine.py`):** Während eines aktiven Filters bleiben versteckte Formeln weiterhin bewusst unangetastet (visuelle Koordinaten!). Wurde während aktivem Filter editiert (`cur_formulas` nicht leer), sorgt ein leichtgewichtiges Stale-Tracking beim Entfernen/Ändern von Filtern dafür, dass wieder sichtbare abhängige Formeln automatisch (mit `AUTO_RECALC_CELL_LIMIT`-Schutz) bzw. per `F9` vollständig aktuell sind (Zero-Overhead bei `cur_formulas == {}`).
     * **`updated_cells`-RAM-Cap (`_formula_recalc.py`):** Bei großen Recalcs (z. B. `F9` über viele tausend Formeln) `RecalcResult.updated_cells` oberhalb eines UI-Caps (z. B. `2_000`) nicht weiter unbegrenzt akkumulieren (UI invalidiert bei großem Recalc ohnehin den `PageCache`).
     * **Zusätzliche Tarjan-/Graph- & Skalierungstests (`tests/test_phase47_formula_recalc.py`):**
       * Filter an → referenzierte Zelle ändern → Filter aus → wieder sichtbare Formel aktuell (inkl. `F9` & `Undo`).
       * Mehrere unabhängige Zyklen gleichzeitig (inkl. Erzeugung in einem Bulk-Edit) sowie Spalten-/Bereichs-Zyklus (`A1 = =SUM(B1:B3)` & `B2 = =A1+1`).
       * Lange Abhängigkeitskette (`>= 1_000` Knoten) ohne `RecursionError` + kompakter `F9`-Skalierungstest (`10_000` Formeln) mit begrenztem `updated_cells`.
     * **CI-Workflow (`.github/workflows/ci.yml`):** Schlanker GitHub-Actions-Workflow bei `push` auf `main` und `pull_request` (`uv run ruff check .`, `uv run mypy`, `uv run pytest -q`).

* **Akzeptanzkriterien:**
  1. Keine öffentliche Signatur, kein Datenmodell (`types.py`) und kein bestehender Importpfad wurde gebrochen; alle Re-Exports funktionieren 1:1.
  2. `_editing.py` enthält keine 950-Zeilen-Funktion und keine kopierte Zell-/Formel-Update-Schleife mehr; `delete_cells_shift_op` ist klar nach Strategien gegliedert.
  3. `formulas.py` und `operations.py` sind schlanke, gut navigierbare Fassaden; `FormulaCompiler._compile` ist in überschaubare Teilfunktionen zerlegt.
  4. Die benannten Duplikate in `temp_store.py`/`_polars_bootstrap.py`, `ui/dialogs/` und `importers/` sind ohne Verhaltensänderung konsolidiert; `_polars_bootstrap.py` bleibt 100 % stdlib-only.
  5. Ausgefilterte Formeln zeigen nach Edit + Filter-Entfernen keinen veralteten Cache-Wert mehr; `updated_cells` wächst bei großen `F9`-Läufen nicht unbegrenzt; alle neuen Tarjan-/Ketten-/Filter-Tests sowie `.github/workflows/ci.yml` sind sauber integriert.
  6. Keine neuen Cross-Module-Imports privater `_...`-Funktionen; `engine/` bleibt `PySide6`-frei, `ui/` bleibt `pyarrow`-frei; keine i18n-Regression.
  7. `uv run ruff check .`, `uv run mypy` und die gesamte `uv run pytest`-Suite laufen komplett grün.

* **Ziel-Tests (während Entwicklung):**
  * **48a:** `tests/test_engine_editoops_undo.py`, `tests/test_phase47_formula_recalc.py`, `tests/test_temp_store_and_ooc.py`, `tests/test_phase43_lifecycle_and_ooc_hardening.py`, `tests/test_phase36_json_import.py`, `tests/test_phase37_xml_importer.py`, `tests/test_import_wizard_column_dropdowns.py`, `tests/test_phase26_user_config_and_settings.py`
  * **48b:** `tests/test_formulas_and_python.py`, `tests/test_phase30_calc_formulas.py`, `tests/test_phase34e_calc_functions.py`, `tests/test_phase47_formula_recalc.py`
  * **48c:** `tests/test_filter_sort_mass_ops.py`, `tests/test_phase27_regex_filter.py`, `tests/test_phase45_unique_filters.py`, `tests/test_phase46_ui_hygiene_and_standard_filter.py`, `tests/test_phase24_replace_selection_and_toolbar.py`
  * **48d:** `tests/test_ui_table_and_clipboard.py`, `tests/test_phase46_ui_hygiene_and_standard_filter.py`, `tests/test_i18n.py`
  * **48e:** `tests/test_phase47_formula_recalc.py`, `tests/test_formulas_and_python.py`, `tests/test_filter_sort_mass_ops.py`
* **Abschluss-Check (am Ende von Phase 48):** `uv run ruff check .`, `uv run mypy`, volle Suite `uv run pytest`, danach Status von Phase 48 (und aller Teilpakete 48a–48e) auf `abgeschlossen` setzen.

---

### Phase 49 (Calc-ähnliche, fixierte & editierbare Header-Zeile, Header-Promote/-Demote, Autofilter direkt über der Tabelle & „Text in Spalten“ mit Quotechar-Dropdown, ~2,5–3 Tage)

> **Status:** `abgeschlossen` *(Teilpakete: 49a `abgeschlossen` · 49b `abgeschlossen`)*
> **Relevante Dateien:**
> * **49a (Editierbare Header-Zeile, Header-Promote/-Demote & Autofilter über der Tabelle):** `src/csv_editor/engine/csv_engine.py` *(gezielt `rename_column` sowie neue atomare Methoden `rename_columns(...)`, `promote_row_to_header(...)` und `demote_header_to_row(...)`)*, `src/csv_editor/engine/_columns.py` *(gezielt `rename_column_op` / Batch-Rename sowie Promote-/Demote-Header-Operationen auf `TableSnapshot.columns` + `RowIndex`/Overlay)*, `src/csv_editor/engine/recipe.py` *(Rezept-Schritte für `promote_row_to_header` & `demote_header_to_row` inkl. `Recipe.validate()`)*, `src/csv_editor/ui/table_model.py` *(gezielt `headerData`, Spaltennamen-Zugriff, Filter-/Sort-Indikatoren)*, `src/csv_editor/ui/table_view.py` *(gezielt `_FilterableHeaderView`, `_FrozenOverlayTableView`, neue fixierte & editierbare Header-Zeile direkt über den Daten inkl. Autofilter-Buttons, Kontextmenü für Promote/Demote/Header löschen, Tastaturnavigation, Auswahl & TSV-Copy/Paste)*, `src/csv_editor/ui/formula_bar.py` *(Anzeige & Bearbeiten des Header-Zelltexts beim Fokus auf einer Header-Zelle)*, `src/csv_editor/ui/main_window.py` & `src/csv_editor/ui/_main_window_actions.py` *(Menüeinträge/Toolbar-Toggle „Autofilter“ (`Ctrl+Shift+L`), „Zeile als Kopfzeile verwenden“, „Kopfzeile als 1. Datenzeile einfügen“, Anbindung an Header-Edit/Undo)*, `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`.
> * **49b („Text in Spalten“ mit Quotechar-Dropdown `"`, `'`, `Keine`):** `src/csv_editor/engine/_ops_stats_mass.py` *(gezielt `split_text_to_columns_op` & zellenbasierter Quote-Splitter-Helfer)*, `src/csv_editor/engine/csv_engine.py` *(gezielt `split_text_to_columns` – rein additiver optionaler Parameter `quote_char: str = ""`)*, `src/csv_editor/engine/recipe.py` *(Serialisierung, Deserialisierung & `Recipe.validate()` für optionales `quote_char` in `split_text_to_columns`-Schritten)*, `src/csv_editor/ui/dialogs/_widgets.py` *(Wiederverwendung/Bereitstellung der Quote-Dropdown-Optionen `"`, `'`, `Keine`)*, `src/csv_editor/ui/dialogs/text_to_cols.py` *(neues Quotechar-Dropdown + synchronisierte 20-Zeilen-Live-Vorschau)*, `src/csv_editor/ui/main_window.py` *(gezielt `open_text_to_columns_dialog` zur Übergabe von `quote_char`)*, `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`.
> *(Bestehende öffentliche Verträge in `types.py`/`csv_engine.py` stabil bzw. nur additiv erweitern; `engine/` bleibt `PySide6`-frei, `ui/` bleibt `pyarrow`-frei; strikt O(1) ohne Voll-Scans auf 10M Zeilen!)*

* **Architektur- & UX-Konzept:**
  * **LibreOffice-Calc-Feeling ohne die Calc-Gefahren (49a):** Die horizontale Qt-Spaltenleiste (`QHeaderView`) zeigt schlanke Spaltenbuchstaben (`A`, `B`, `C`, …), während direkt darunter eine **fixierte, editierbare Header-Zeile** als oberste Tabellenzeile über den Daten sitzt (feste Höhe `22 px`, synchronisiert beim horizontalen Scrollen sowie mit gefrorenen Spalten im `_FrozenOverlayTableView`).
  * **Autofilter direkt über der eigenen Tabelle setzen (49a):** Autofilter lassen sich direkt über der eigenen Tabelle (an der fixierten Header-Zeile, inkl. Toggle per *Daten → Autofilter* / `Ctrl+Shift+L`) setzen und bedienen. Die klickbaren `▾`-Dropdown-Buttons (inkl. aktivem Filter-, Regex- und Sortier-Indikator) sitzen direkt in den Header-Zellen über den Datenspalten und bleiben beim Scrollen durch Millionen Zeilen stets sichtbar angepinnt.
  * **Niemals weggefiltert, niemals wegsortiert (49a):** Die Header-Zeile ist architektonisch an die Spalten-Metadaten (`ColumnRef.name` im `TableSnapshot`) gekoppelt und **kein** Eintrag im Daten-`RowIndex`. Dadurch kann sie durch keinen Filter ausgeblendet und durch kein Sortieren in die Datenzeilen verschoben werden; beim Speichern/Exportieren (`has_header=True`) wird sie immer deterministisch als CSV-Kopfzeile geschrieben.
  * **Nachträgliches Header-Deklarieren & -Löschen (49a, O(1) / RowIndex-basiert):** Wenn erst nach dem Öffnen auffällt, dass die ersten `K` Zeilen Vorspann sind und erst Zeile `K+1` der echte Header ist (oder umgekehrt Zeile 1 versehentlich als Header gelesen wurde), lassen sich Header-Zeilen ohne Neu-Import und ohne Spalten-Neuschreiben direkt im Editor umwandeln bzw. löschen – 100 % Undo-fähig und rezeptfähig.
  * **Abgrenzung zu Datenzeilen & Formel-Koordinaten (49a):** Vor der Implementierung explizit konsistent festlegen, wie die fixierte Header-Zeile im vertikalen Zeilenkopf markiert wird (z. B. eigenes Header-Zeilen-Band oberhalb der Datenzeilen `1..N`, sodass bestehende Zellformel-Koordinaten, `Ctrl+G`, `rowCount()` und Filter-Zeilennummern 100 % eindeutig bleiben, während Pfeiltasten `↑`/`↓`, Selektion und `Ctrl+C`/`Ctrl+V` nahtlos zwischen Header-Zeile und Datenzeilen übergehen).
  * **Strikt zellenbasiertes „Text in Spalten“ mit Quotechar (49b, Anti-LibreOffice-Prinzip):** Auch bei aktiviertem `quote_char` (`"` oder `'`) werden Zeilenumbrüche (`\n`, `\r\n`, `\r`) innerhalb einer Zelle **niemals** als Datensatz-/Zeilentrenner interpretiert – eine Zelle bleibt immer exakt eine Zeile. Bei `quote_char == ""` (*Keine*, Default) läuft unverändert der reine Polars-Rust-Pfad (`s.str.splitn`); bei gesetztem `quote_char` können Zeilen ohne Quote-Zeichen im 65k-Batch weiter über den schnellen Polars-Pfad laufen, während nur Zellen mit Quotes den zellenlokalen Quote-Splitter durchlaufen (`trim_whitespace` unverändert).

* **Aufgaben:**
  1. **49a – Atomares Multi-Header-Umbenennen & Header-Promote/-Demote (`_columns.py`, `csv_engine.py`, `recipe.py`):**
     * Bestehendes `rename_column()` beibehalten und um eine schlanke, atomare Batch-Methode `rename_columns(renames: Mapping[str, str])` ergänzen, damit Copy/Paste (`Ctrl+V`) oder `Entf` über mehrere Header-Zellen in **einem einzigen Undo-Schritt** (`0 Bytes` Disk-I/O!) landet.
     * **`promote_row_to_header(visual_row: int, *, delete_above: bool = False)`:** Liest genau diese eine Zeile, übernimmt deren Werte als neue Spaltennamen (`ColumnRef.name`, leere/doppelte Namen sauber aufgelöst), und entfernt die gewählte Zeile (sowie bei `delete_above=True` auch alle Datenzeilen `0 .. visual_row - 1`) in einem atomaren Undo-Schritt rein über `RowIndex`-Update (`0` Spalten-Neuschreiben!).
     * **`demote_header_to_row()`:** Fügt die aktuellen Spaltennamen als neue erste synthetische Datenzeile (`INSERTED_ROW_BIT`) ein und setzt die Spaltennamen auf generische Namen (`Spalte_1..N`) – ebenfalls in einem atomaren Undo-Schritt ohne Disk-I/O.
     * **Header-Zeile löschen:** Löschen der Header-Zeile (über Zeilenkopf-Kontextmenü / Aktion) übernimmt atomar die nächste Datenzeile (Zeile 0) als neue Kopfzeile und entfernt diese aus den Daten (entspricht `promote_row_to_header(0, delete_above=False)`).
     * Rezept-Unterstützung (`promote_row_to_header` & `demote_header_to_row`) in `recipe.py` inkl. `Recipe.validate()`.
  2. **49a – Fixierte, editierbare Header-Zeile & Autofilter direkt über der Tabelle (`table_view.py`, `table_model.py`, `formula_bar.py`, `main_window.py`, `_main_window_actions.py`, `de.json`, `en.json`):**
     * Horizontale Qt-Leiste auf klare Calc-Spaltenbuchstaben (`A`, `B`, `C`, …) umstellen (inkl. Spaltenauswahl & Spaltenbreiten-Resize).
     * Direkt unterhalb der Buchstabenleiste ein vertikal fixiertes Header-Zeilen-Band (`22 px` Höhe, O(1)-Geometrie, horizontal synchronisiert inkl. `_FrozenOverlayTableView` für gefrorene Spalten) rendern, das die Spaltennamen (`ColumnRef.name`) wie reguläre Tabellenzellen anzeigt und inline bearbeitbar macht (Tippen, `F2`, Doppelklick, `FormulaBar`, `↑`/`↓`/`Tab`/`←`/`→`-Navigation, RFC-4180-TSV Copy/Paste auf Header-Zellen & kombiniert über Header + Daten, `read_only`-Schutz & eindeutiges Verhalten bei `has_header=False`).
     * Neue `QAction` (`action_toggle_autofilter`, Shortcut `Ctrl+Shift+L`) im Menü **„Daten“** (und optional Toolbar) zum Aktivieren/Deaktivieren der Autofilter-Buttons (`▾`) direkt in der fixierten Header-Zeile; Klick auf `▾` öffnet den `AutoFilterDialog` (ohne Zell-Editor auszulösen!) und hebt aktive Filter, Regex-Filter und Sortierpfeile klar hervor.
     * Zeilen-Kontextmenü & Menü **„Daten“** um *„Als Kopfzeile verwenden (Zeilen darüber löschen)“*, *„Nur diese Zeile als Kopfzeile verwenden“*, *„Kopfzeile als 1. Datenzeile einfügen“* sowie *„Kopfzeile löschen (nächste Zeile übernehmen)“* ergänzen.
  3. **49b – „Text in Spalten“ mit Quotechar-Dropdown (`_ops_stats_mass.py`, `csv_engine.py`, `recipe.py`, `_widgets.py`, `text_to_cols.py`, `main_window.py`, `de.json`, `en.json`):**
     * Kleinen, deterministischen zellenlokalen Splitter-Helfer implementieren, der genau einen String nach `delimiter` unter Berücksichtigung von `quote_char` (`"` oder `'`), verdoppelten Escaped-Quotes (`""` → `"`) und `max_splits` aufteilt – ohne `\n`/`\r` jemals als Zeilenende zu werten (auch bei ungeschlossenen Quotes fehlertolerant ohne Absturz!).
     * `split_text_to_columns_op()` und `CsvEngine.split_text_to_columns()` additiv um `quote_char: str = ""` (erlaubt: `""`, `'"'`, `"'"`) erweitern; sowohl für physische 65k-Batches als auch für synthetische eingefügte Zeilen (`INSERTED_ROW_BIT`) konsistent anwenden (`trim_whitespace` unverändert).
     * Optionales `quote_char` in `split_text_to_columns`-Rezeptschritten speichern, laden und in `Recipe.validate()` prüfen (abwärtskompatibel mit Default `""`).
     * In `TextToColumnsDialog` ein Dropdown **„Anführungszeichen / Textbegrenzer“** (`"`, `'`, `Keine` / `""`, analog `get_export_quote_options()`) hinzufügen; Live-Vorschau nutzt exakt denselben Splitting-Helfer wie die Engine (100 % Parität zwischen Vorschau und Ergebnis).
     * Alle neuen sichtbaren Strings aus 49a und 49b 1:1 synchron in `de.json` und `en.json` pflegen.

* **Akzeptanzkriterien:**
  1. **Editierbare Header-Zeile (49a):** Die Header-Zeile ist direkt in der Tabelle (Klick + Tippen, `F2`, Doppelklick, `FormulaBar`, `Ctrl+C`/`Ctrl+V`) editierbar; Änderungen aktualisieren `ColumnRef.name` atomar und sind per `Ctrl+Z` / `Ctrl+Y` (inkl. Multi-Spalten-Paste als 1 Undo-Schritt) rückgängig machbar.
  2. **Filter- & Sortier-Schutz + Autofilter über der Tabelle (49a):** Aktive Autofilter und Standardfilter blenden die Header-Zeile **niemals** aus; Sortieren bewegt sie **niemals** in die Datenzeilen. Autofilter-Buttons (`▾`) sitzen direkt in der fixierten Header-Zeile, lassen sich per *Daten → Autofilter* / `Ctrl+Shift+L` umschalten, öffnen per Klick den `AutoFilterDialog` (ohne versehentliches Umbenennen) und zeigen aktive Filter-/Regex-/Sortier-Zustände korrekt an.
  3. **Header-Promote/-Demote & Löschen (49a):** *„Zeile als Kopfzeile verwenden“* (mit und ohne Löschen der Zeilen darüber, z. B. erste 5 Zeilen löschen & Zeile 6 als Header), *„Kopfzeile löschen“* und *„Kopfzeile als 1. Datenzeile einfügen“* funktionieren atomar mit vollständigem `Undo`/`Redo`, sauberer Duplikat-/Leerzellen-Behandlung und Rezept-Roundtrip.
  4. **Performance & Freeze-Sync (49a):** Beim vertikalen Scrollen durch große Tabellen sowie bei gefrorenen Spalten (`_FrozenOverlayTableView`) bleibt die Header-Zeile oben angepinnt und spaltenbündig; `data()` und Rendering bleiben strikt O(1) ohne Voll-Scans.
  5. **„Text in Spalten“ mit Quotechar (49b):** `"Meier, Hans",Berlin` mit `,` und Quotechar `"` ergibt exakt 2 Spalten (`Meier, Hans` | `Berlin`), mit `Keine` unverändert 3 Spalten. Eingebettete Newlines (`"A,B\nC,D",E` und unquoted `A,B\nC,D`) bleiben strikt auf derselben Zeile (`physical_row_count` unverändert). Escaped Quotes (`"24"" Monitor"`), ungeschlossene Quotes, `'`, `max_splits`, `trim_whitespace`, eingefügte Zeilen, Rezepte (`Recipe.validate()` & CLI) sowie 1:1-Parität zwischen Vorschau und Engine funktionieren fehlerfrei.
  6. `engine/` bleibt `PySide6`-frei, `ui/` bleibt `pyarrow`-frei, `de.json`/`en.json` 1:1 synchron; `uv run ruff check .`, `uv run mypy` und `uv run pytest` komplett grün.

* **Ziel-Tests (während Entwicklung):**
  * **49a:** `tests/test_phase49_editable_header_and_autofilter.py` *(neu anlegen: Inline-Header-Edit + `F2` + `FormulaBar`, Multi-Header-Paste + atomares Undo/Redo, Header bleibt bei Autofilter/Standardfilter/Sort unverändert oben, Autofilter-Toggle `Ctrl+Shift+L` & Klick auf `▾` öffnet Dialog statt Editor, Navigation `↑`/`↓` zwischen Header & Datenzeilen, Synchronisation mit gefrorenen Spalten, `promote_row_to_header` mit/ohne `delete_above=True`, `demote_header_to_row`, Header löschen, Rezept-Roundtrip, Export schreibt geänderte Header-Namen)*, `tests/test_ui_table_and_clipboard.py`, `tests/test_filter_sort_mass_ops.py`, `tests/test_phase42_filtered_row_numbers.py`, `tests/test_phase46_ui_hygiene_and_standard_filter.py`
  * **49b:** `tests/test_phase49b_text_to_cols_quotes.py` *(neu anlegen: Quotechar `"`, `'`, `""`, Escaped Quotes `""`, ungeschlossene Quotes, eingebettete `\n`/`\r\n` ohne Zeilenverschiebung, `max_splits`, `trim_whitespace`, eingefügte Zeilen, Eco-Batch-Grenze, Rezept-Roundtrip & `Recipe.validate()`, `TextToColumnsDialog`-Dropdown & Vorschau-Parität)*, `tests/test_filter_sort_mass_ops.py`
  * **Gemeinsam:** `tests/test_recipe_and_codegen.py`, `tests/test_i18n.py`
* **Abschluss-Check (am Ende von Phase 49):** `uv run ruff check .`, `uv run mypy`, volle Suite `uv run pytest`, danach Status von Phase 49 (und Teilpaketen 49a–49b) auf `abgeschlossen` setzen.

---

### Phase 50 (Beta-Release-Härtung: Datensicherheit, Datenintegrität, Sandbox-Security & Release-Readiness, ~2–3 Tage)

> **Status:** `abgeschlossen` *(Teilpakete: 50a `abgeschlossen` · 50b `abgeschlossen` · 50c `abgeschlossen` · 50d `abgeschlossen` · 50e `abgeschlossen` · 50f `abgeschlossen`)*
> **Relevante Dateien:**
> * **50a (Import-/Export-, Datums- & Encoding-Datensicherheit):** `src/csv_editor/engine/dates.py`, `src/csv_editor/engine/_formula_dates.py`, `src/csv_editor/engine/importer.py`, `src/csv_editor/engine/exporter.py`, `src/csv_editor/engine/mojibake.py`, `src/csv_editor/ui/dialogs/mojibake_repair.py`, `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`, `pyproject.toml` *(Dev-Extra `hypothesis` + `uv.lock`)*.
> * **50b (Storage-, Bootstrap-, Lock-, Sandbox- & Importer-Sicherheit):** `src/csv_editor/engine/_polars_bootstrap.py`, `src/csv_editor/engine/_expression_ops.py`, `src/csv_editor/engine/csv_engine.py`, `src/csv_editor/engine/exporter.py`, `src/csv_editor/engine/temp_store.py`, `src/csv_editor/engine/file_lock.py`, `src/csv_editor/engine/importers/spreadsheet.py`, `src/csv_editor/engine/importers/json_importer.py`.
> * **50c (Formel-Recalc-, Auto-Fill- & Zell-Shift-Integrität):** `src/csv_editor/engine/_autofill.py`, `src/csv_editor/engine/_lifecycle.py`, `src/csv_editor/engine/_formula_recalc.py`, `src/csv_editor/engine/csv_engine.py`, `src/csv_editor/engine/_cell_shift.py`.
> * **50d (UI- & Phase-49-Header-Datensicherheit):** `src/csv_editor/ui/main_window.py`, `src/csv_editor/ui/table_view.py`, `src/csv_editor/ui/formula_bar.py`, `src/csv_editor/ui/_header_row_bar.py`, `src/csv_editor/engine/_columns.py`, `src/csv_editor/engine/_editing.py`.
> * **50e (Beta-Release-Readiness, CLI-Schutz & Versionierung):** `pyproject.toml`, `src/csv_editor/__init__.py`, `src/csv_editor/main.py`, `.github/workflows/release.yml`, `packaging/windows/build_windows.ps1`, `packaging/linux/build_linux.sh`, `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`.
> * **50f (Beta-Scope-Fokussierung: macOS-Release raus, Formel-Ersthinweis + Recalc-Button, Python-Code standardmäßig aus):** `.github/workflows/release.yml`, `tests/test_release_workflows.py`, `src/csv_editor/engine/user_config.py`, `src/csv_editor/ui/main_window.py`, `src/csv_editor/ui/_main_window_actions.py`, `src/csv_editor/ui/formula_bar.py`, `src/csv_editor/ui/dialogs/settings_dialog.py`, `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`.
> *(Keine bestehenden öffentlichen Signaturen in `types.py`/`csv_engine.py` brechen; `engine/` bleibt `PySide6`-frei, `ui/` bleibt `pyarrow`-frei; strikt 65k-Batch- & Out-of-Core-konform; keine neuen Cross-Module-Imports privater `_...`-Funktionen!)*

* **Architektur-Leitplanken:**
  * **Null stille Datenkorruption & Null stiller Datenverlust:** Jede Konvertierung, jeder Fast-Import, jeder Export, jede Header-/Zellbearbeitung und jeder Crash-/Cleanup-Pfad muss Daten verlustfrei erhalten oder deterministisch abbrechen bzw. sauber auf den fehlertoleranten Pfad zurückfallen.
  * **Defense-in-Depth für Ausdrücke & Dateisystem:** Die AST-/Polars-Expression-Sandbox schützt bereits bei der Live-Vorschau im Dialog (auch unabhängig vom Rezept-Opt-in); Temp-/Bootstrap-Cleanup darf niemals fremde System-Verzeichnisse (`%TEMP%`, `/var/tmp`) löschen.
  * **Reproduzierbare Regressionstests:** Jeder geschlossene Bug aus dem Beta-Sanity-Check erhält einen gezielten automatisierten Test, sodass er vor künftigen Releases niemals still zurückkehrt.

* **Aufgaben (schrittweise in 6 kompakten Teilpaketen):**
  1. **50a – Import-/Export-, Datums- & Encoding-Datensicherheit:**
     * **2-stellige Jahreszahlen (`dates.py`, `_formula_dates.py`):** `%Y`- und `%y`-Formate sauber trennen (z. B. Regex-/Längen-Bedingung für 4-stellige vs. 2-stellige Jahre), damit `"01.02.24"` / `"31.12.99"` nicht mehr still als Jahr `0024` / `0099` geparst werden (betrifft Datumskonvertierung, Import-Wizard, chronologische Sortierung und Calc-Datumsformeln).
     * **Calc-Skalar-Datums-Parser (`_formula_dates.py`):** Timezone-Offset-Regex (`[+-]\d{2}:?\d{2}$`) nur nach einer vorangehenden Uhrzeit (`HH:MM`) anwenden, damit `DD-MM-YYYY`-Daten wie `"15-01-2500"` nicht um +1 Tag auf `2500-01-16` verschoben werden und `"31-12-9999"` keinen `OverflowError` wirft.
     * **PyArrow-Fast-Import Multiline-Schutz (`importer.py`):** Bei gesetztem `quote_char` im PyArrow-Fast-Import-Pfad `newlines_in_values=True` erzwingen (nicht auf die 64-KB-Stichprobe `has_quoted_newline` vertrauen), damit mehrzeilige gequotete Felder nach Byte 65.536 über 2-MiB-Blockgrenzen nicht still in falsche Zeilen zerstückelt werden.
     * **Polars-Fast-Import Boolean-Casing-Schutz (`importer.py`):** In `_try_polars_fast_import` (`all_as_text=False`) als `pl.Boolean` inferierte Spalten nicht per `cast(pl.String)` in Kleinbuchstaben (`"TRUE"` → `"true"`) verfälschen, sondern über `schema_overrides={col: pl.String}` originalgetreu als Text laden (oder sauber auf Gang 2 zurückfallen).
     * **Gang-2 Whitespace-Spalten (`importer.py`):** `_infer_column_type` so korrigieren, dass reine Whitespace-Spalten (`"   "`, `"\t"`) als `pa.string()` statt `pa.int64()` inferiert werden (kein stilles Löschen zu `NULL`).
     * **`quote_char=None`-Export (`exporter.py`):** `quotechar=None` explizit an `csv.writer(..., quoting=csv.QUOTE_NONE, escapechar=None)` übergeben, damit literale `"` (z. B. `24" Monitor`) fehlerfrei exportiert werden statt mit `csv.Error` und falscher Fehlermeldung abzubrechen.
     * **Formula-Injection-Schutz (`exporter.py`):** Bei `sanitize_formulas=True` typisierte numerische Spalten (`Int64`/`Float64`, inkl. negativer Zahlen wie `-42`) nicht mit führendem `'` korrumpieren; für Textwerte zusätzlich `"\n"` in `_FORMULA_TRIGGER_PREFIXES` aufnehmen und führende Whitespace vor Formel-Triggern (`" =1+1"`, `"\t=..."`, `"\n=..."`) zuverlässig entschärfen.
     * **`> 2^53`-Integer-Schutz beim Overlay-Scatter (`exporter.py`):** In `_apply_sparse_overlay_to_series` vor `Float64`-Scatter prüfen, ob ein `int`-Edit `abs(v) > 2**53` hat (analog `overlay.py`), und auf `pl.String` ausweichen statt `9007199254740993` still auf `9007199254740992.0` zu runden.
     * **Mojibake-Heuristik & Sprach-Presets (`mojibake.py`, `mojibake_repair.py`, `de.json`, `en.json`):** `_is_improvement` unter `only_suspicious=True` strikt am gewählten `target_chars`-Set ausrichten, sodass gültige CP1252-Typografie wie `'Ä–'`, `'Ä…'`, `'Ä†'` beim Deutsch-Preset nicht mehr in Ziel-fremde Zeichen (`'Ė'`, `'ą'`, `'Ć'`) korrumpiert wird. Parallel `CHARSET_PRESETS` & das Sprach-Dropdown im `MojibakeRepairDialog` über `de`/`fr`/`es` hinaus um weitere gängige europäische Sprachen erweitern (**Türkisch**, **Dänisch/Norwegisch**, **Schwedisch/Finnisch**, **Polnisch**, **Tschechisch/Slowakisch**, **Portugiesisch**, **Italienisch**, **Niederländisch** + Benutzerdefiniert, 1:1 in `de.json`/`en.json`), sodass Nutzer gezielt die erwarteten Sonderzeichen ihrer Datei vorgeben können.
     * **`hypothesis`-Differential- & Roundtrip-Tests (`pyproject.toml`, `uv.lock`, `tests/test_phase50_differential_properties.py`):** `hypothesis` in `[project.optional-dependencies].dev` ergänzen (`uv lock` + `uv lock --check`) und deterministische Property-/Differential-Tests für (a) Import-Parität Gang 1 vs. Gang 2, (b) CSV-Export → Re-Import Roundtrip (inkl. `quote_char=None`, `sanitize_formulas`, `> 2^53`-Ints, `"`/`\n`/`\t`), sowie (c) Datums- & Mojibake-Invarianten anlegen.
  2. **50b – Storage-, Bootstrap-, Lock-, Sandbox- & Importer-Sicherheit:**
     * **Kein `rmtree` auf `%TEMP%` / `/var/tmp` (`_polars_bootstrap.py`):** `_BOOTSTRAP_SPILL_DIR` und `atexit.register(_cleanup_bootstrap_spill_dir)` ausschließlich dann setzen, wenn ein dediziertes per-PID-Unterverzeichnis erfolgreich angelegt wurde — niemals für `base_root`!
     * **Polars-Expression-Sandbox schließen (`_expression_ops.py`):** `deserialize`, `serialize`, `meta`, `show_graph`, `rolling_map`, `map_batches`, `map_groups` (sowie weitere gefährliche/I/O-Methoden) in `_BLOCKED_ATTR_NAMES` blockieren bzw. auf strikte Allowlist umstellen, sodass weder `pickle`-RCE (`pl.lit(1).deserialize(...)`) noch beliebiger Datei-Lese-/Schreibzugriff (`pl.lit(1).meta.serialize(...)`) in Dialog-Live-Vorschau, Engine oder Rezepten möglich ist.
     * **TempStore-GC-Schutz für Bucketed-Spill-Export & `release_unreferenced`-Race (`csv_engine.py`, `exporter.py`, `temp_store.py`):** `export_csv` / `_export_bucketed_spill_passes` über `_staging_op()` bzw. `temp_store.pin_paths(...)` absichern, damit `export_bkt_*.arrow` zwischen Pass 1 und Pass 2 nicht von einem nebenläufigen GC gelöscht werden; in `TempStore.release_unreferenced()` nach dem Wiedererwerb von `_lock` erneut gegen `_active_writers`, `_protected_paths`, `_spilling_paths` und `_in_memory_files` prüfen.
     * **Cooperative File-Lock härten (`file_lock.py`):** `refresh_heartbeat()` gegen Takeover-TOCTOU absichern (z. B. Takeover-Guard / Post-Write-Token-Verifikation, kein stilles Überschreiben eines legitim übernommenen Locks nach Standby); in `_is_lock_stale()` `os.lstat()` statt `lock_path.stat()` verwenden (kein Symlink-Follow).
     * **Spreadsheet- & JSON-Importer härten (`importers/spreadsheet.py`, `importers/json_importer.py`):** Auf Retry-Pfaden (`_LeadingColShiftError`, `_JsonIntegerOverflowError`) `unparsable_overrides_out.clear()` aufrufen; in `spreadsheet.py` ZIP-Sicherheitschecks auch bei ZIP-Preamble (nicht nur `magic.startswith(b"PK\x03\x04")`), über **alle** Worksheet-XMLs (nicht nur `xl/worksheets/sheet*.xml`) sowie für `.ods` `table:number-rows-repeated` / `table:number-columns-repeated` durchsetzen.
  3. **50c – Formel-Recalc-, Auto-Fill- & Zell-Shift-Integrität:**
     * **Großes `auto_fill` (> 10.000 Zeilen) (`_autofill.py`):** Im Sidecar-Pfad nicht `new_formulas.pop(cid, None)` auf die gesamte Spalte anwenden, sondern gezielt nur die Einträge innerhalb von `target_rows` aktualisieren/löschen (Quellformel und unbeteiligte Formeln außerhalb der Auswahl bleiben erhalten); anschließend abhängige Zellformeln neu berechnen.
     * **Filter-/Sortier-Reihenfolge & reaktive Formel-Aktualität (`_lifecycle.py`, `csv_engine.py`, `_formula_recalc.py`):** In `execute_apply_filters_and_sort` veraltete Formeln (`run_stale_recalc_on_filter_change`) **vor** `apply_filters_and_sort_op` auswerten, damit Filter/Sort nicht auf veralteten Formel-Caches arbeiten. Für Bulk-/Struktur-Operationen (`replace_all`, `transform_text`, `convert_column_type`, `convert_date_format`, `mojibake_repair`, `auto_fill`, `delete_cells_shift`, `insert_rows`, `delete_visual_rows`, `delete_columns`, `insert_column`, `reorder_columns`, `promote_row_to_header`, `demote_header_to_row`) konsistentes Recalc bzw. Stale-Tracking (mit Recalc vor Export / bei Filterwechsel) sicherstellen.
     * **Zell-Shift-Schutz (`_cell_shift.py`):** Horizontaler `delete_cells_shift` darf nur auf den explizit übergebenen `col_ids` arbeiten und keine ausgeblendeten Zwischenspalten im Intervall `left_idx..right_idx` mitlöschen/verschieben; vertikaler Identity-Streaming-Shift prüft auf `> 2^53`-Integers vor `Float64`-Promotion.
  4. **50d – UI- & Phase-49-Header-Datensicherheit:**
     * **Weg-2-Reparatur `is_dirty`-Status (`main_window.py`):** Reparierte Dokumente (`load_csv_repaired_config` mit `repaired_modified=True`) über ein explizites Dirty-Flag/Sentinel zuverlässig als ungespeichert markieren, ohne dass `_on_snapshot_changed` es sofort überschreibt → Schließen oder Dateiwechsel fragt verlässlich nach Speichern.
     * **`Ctrl+S` (`save_current_file`) & `closeEvent` (`main_window.py`):** Alle Felder aus `_active_export_template` (insbesondere `sanitize_formulas` und `strict_encoding`) beim Speichern übernehmen; sowohl `save_current_file` als auch `closeEvent` committen vorab jeden aktiven Zell-, Header- oder Formula-Bar-Editor.
     * **32-KB-`QLineEdit`-Abschneidung beseitigen (`formula_bar.py`, `table_view.py`, `_header_row_bar.py`):** `setMaxLength(...)` auf ein sicheres hohes Limit (z. B. `2_000_000` Zeichen) erhöhen bzw. überlange Zellen gegen stilles Abschneiden schützen.
     * **Phase-49 Header-Fokus, Cut/Copy, Promote/Demote, Undo & Paste (`table_view.py`, `main_window.py`, `_columns.py`, `_editing.py`):**
       * In `_selected_ranges()` bei aktivem Header-Fokus (`is_header_focused()`) keinen `currentIndex()`-Fallback zurückgeben und in `_handle_header_key_press` Daten-Shortcuts (`Ctrl+-`, `Ctrl++`, `Ctrl+D`, `Ctrl+R`) abfangen → `Ctrl+X`/`Ctrl+C`/Shortcuts auf Header-Zellen berühren niemals fremde Datenzellen.
       * `demote_header_to_row`: setzt `_has_header_mode = False` und `_active_export_template.include_header = False` (kein gefälschtes `Spalte_1;Spalte_2` bei `Ctrl+S`) und fügt die demotete Kopfzeile auch bei aktivem Sort oder Filter deterministisch an **Basis-Zeile `0`** ein (nicht ans Ende oder mitten in die Datei).
       * `perform_undo`: synchronisiert `_has_header_mode` und `include_header` nach Undo von Header-Rename/Promote/Demote konsistent zurück.
       * `rename_column_interactive` (Kontextmenü): setzt `_has_header_mode = True`, aktualisiert Header-Bars und emittiert `header_renamed`, damit neue Spaltennamen bei headerlosen CSVs beim `Ctrl+S` erhalten bleiben.
       * `paste_tsv` im Header-Fokus: `\x00` (NUL-Bytes) vor `csv.reader` bereinigen (kein Absturz bei NUL im Clipboard) und mehrzeiligen Header+Daten-Paste möglichst atomar (1 Undo-Schritt) ausführen.
  5. **50e – Beta-Release-Readiness, CLI-Schutz & Versionierung:**
     * **Einheitliche Beta-Versionierung (`pyproject.toml`, `__init__.py`, `release.yml`, `packaging/*`):** Version für das Beta-Release (z. B. `0.1.0b1` / abgeleitet aus Tag `v0.1.0-beta.1`) konsistent zwischen `pyproject.toml`, `csv_editor.__version__`, `--version`, About-Dialog und Windows-/Linux-Release-Archiven synchronisieren (`uv lock` + `uv lock --check` falls nötig).
     * **Headless-CLI-Schutz (`main.py`, `de.json`, `en.json`):** In `csv-editor run` explizit ablehnen, wenn `--output` auf dieselbe Nicht-CSV-Quelldatei wie `--input` zeigt (z. B. `.xlsx`, `.ods`, `.json`, `.xml`), und vor dem Schreiben auf fremde aktive Document-Locks am Zielpfad prüfen (mit lokalisierten Fehlermeldungen in `de.json`/`en.json`).
  6. **50f – Beta-Scope-Fokussierung (macOS raus, Formel-Ersthinweis + Recalc-Button, Python-Code standardmäßig aus):**
     * **macOS-Release rausnehmen (`.github/workflows/release.yml`, `tests/test_release_workflows.py`):** Den `macos:`-Job aus `release.yml` (und aus `publish-release.needs`) entfernen, sodass Beta-Releases zuverlässig und schnell nur für **Windows + Linux** gebaut und veröffentlicht werden; `tests/test_release_workflows.py` entsprechend aktualisieren.
     * **Einmaliges Formel-Ersthinweis-Popup (`user_config.py`, `main_window.py`, `de.json`, `en.json`):** Persistentes Flag `formula_manual_recalc_notice_shown: bool = False` in `UserConfig` aufnehmen. Wenn der Nutzer zum allerersten Mal eine Zellformel (`=...` in Zelle oder Formelleiste) eingibt, ein klares Info-Popup anzeigen: *„ArpoGrid führt kein automatisches Formel-Update durch. Berechne Formeln mit F9 oder über den Button ‚Formeln neu berechnen‘ neu.“* (einmalig pro Installation; 1:1 in `de.json`/`en.json`; sauber in Headless-Tests kontrollierbar, sodass keine bestehenden Tests hängen bleiben).
     * **Sichtbarer UI-Button „Formeln neu berechnen“ (`_main_window_actions.py`, `main_window.py`, `formula_bar.py`):** Die Aktion `action_recalculate_formulas` (`F9`) als gut erreichbaren Button **„Formeln neu berechnen“** direkt in der UI (Toolbar und/oder rechts in der Formelleiste `FormulaBar`, mit Tooltip inkl. `F9`) platzieren.
     * **Python-/Polars-Code standardmäßig deaktiviert (`user_config.py`, `_main_window_actions.py`, `main_window.py`, `de.json`, `en.json`):** Persistentes Flag `enable_python_code_expressions: bool = False` (Standard `False`!). Der Zugriff auf Python-/Polars-Code-Spalten (`PythonCalcDialog` / entsprechende Toolbar-/Menü-Aktionen) ist standardmäßig ausgeblendet/deaktiviert und wird nur über einen expliziten, abhakbaren Menüpunkt (z. B. *„Python-/Polars-Code aktivieren (Experimentell)“*) freigeschaltet. *(Langfristige Architektur-Notiz: Komplettes Entfernen nach der Beta prüfen, da Nutzer mit Python-Kenntnissen für Skripting meist direkt Polars einsetzen.)*

* **Akzeptanzkriterien:**
  1. **50a:** `"01.02.24"` → `2024-02-01` (nicht `0024`), `"15-01-2500"` → `2500-01-15`, `"31-12-9999"` ohne `OverflowError`; > 2-MiB-CP1252-CSV mit mehrzeiligen gequoteten Feldern nach 64 KB liefert exakte Zeilenzahl; `"TRUE"`/`"FALSE"`/`"True"` behalten ihr Casing; reine Whitespace-Spalten bleiben `String`; `quote_char=None`-Export mit `24" Monitor` funktioniert; `sanitize_formulas=True` lässt `-42` numerisch und entschärft `"\n=CMD()"` sowie `" =1+1"`; `9007199254740993` wird im Export nicht gerundet; `'Ä–'`/`'Ä…'`/`'Ä†'` bleiben bei Mojibake-Repair (Deutsch) unbeschädigt und das Sprach-Dropdown bietet die erweiterten europäischen Presets (z. B. Türkisch, Dänisch/Norwegisch, Polnisch, …); die `hypothesis`-Differential- & Roundtrip-Tests laufen deterministisch grün.
  2. **50b:** `_polars_bootstrap.py` löscht im `OSError`-Fallback niemals `base_root`; `pl.lit(1).deserialize(...)` und `pl.lit(1).meta.serialize(...)` werden von der Sandbox blockiert; Bucketed-Spill-Exporte überleben nebenläufigen TempStore-GC; `refresh_heartbeat()` überschreibt keinen fremden Lock nach Übernahme und `_is_lock_stale()` folgt keinen Symlinks; Spreadsheet-/JSON-Retries hinterlassen keine veralteten Overrides und ZIP-Preamble / alternative Worksheet-XMLs / `.ods`-Repeat-Bombs werden geblockt.
  3. **50c:** `auto_fill` (> 10.000 Zeilen) erhält Formeln außerhalb von `target_rows` und aktualisiert Abhängigkeiten; Filter/Sort werten keine veralteten Formel-Caches aus; horizontaler `delete_cells_shift` lässt ausgeblendete Zwischenspalten unberührt und vertikaler Shift rundet keine `> 2^53`-Integers.
  4. **50d:** Weg-2-repariertes Dokument ist sofort `is_dirty == True`; `Ctrl+S` erhält `sanitize_formulas` & `strict_encoding` und committet offene Editoren (ebenso `closeEvent`); Zellen > 32 KB werden beim Editieren nicht abgeschnitten; `Ctrl+X`/`Ctrl+C`/Shortcuts im Header-Fokus lassen Datenzellen unangetastet; `demote_header_to_row` (inkl. unter aktivem Sort/Filter), `Undo`, `rename_column_interactive` und Header-Paste mit `\x00` arbeiten verlust- und absturzfrei.
  5. **50e:** `--version`, About-Dialog, `pyproject.toml` und Windows-/Linux-Release-Archive tragen konsistent die Beta-Version; `csv-editor run` verweigert das Überschreiben von Nicht-CSV-Inputs und respektiert fremde Document-Locks; `de.json`/`en.json` 1:1 synchron.
  6. **50f:** `release.yml` baut und veröffentlicht gezielt Windows + Linux ohne `macos:`-Job; bei der allerersten Formeleingabe erscheint genau einmal das Hinweis-Popup zu manuellem Recalc (`F9` / Button) und wird persistent in `UserConfig` gemerkt; der Button **„Formeln neu berechnen“** ist direkt in der UI sichtbar und löst `recalculate_formulas()` aus; Python-/Polars-Code-Funktionen sind im Auslieferungszustand (`enable_python_code_expressions=False`) ausgeblendet/deaktiviert und erst nach expliziter Aktivierung über den Menüpunkt nutzbar.
  7. `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei; `uv lock --check`, `uv run --extra dev ruff check .`, `uv run --extra dev mypy` und die gesamte `uv run --extra dev pytest`-Suite laufen komplett grün.

* **Ziel-Tests (während Entwicklung):**
  * **50a:** `tests/test_phase50a_data_integrity.py` *(neu anlegen: 2-stellige Jahre, `DD-MM-YYYY` > 2400/9999, > 2-MiB-CP1252-Multiline-Import, Boolean-String-Casing, Whitespace-Spalten, `quote_char=None` mit `"`, `sanitize_formulas` mit negativen Zahlen + `\n=` + ` =`, `> 2^53`-Overlay-Export, Mojibake-Typografie & neue Sprach-Presets)*, `tests/test_phase50_differential_properties.py` *(neu anlegen: `hypothesis`-Differential- & Roundtrip-Tests für Gang 1 vs. Gang 2 Import, Export → Re-Import Roundtrip, Datums- & Mojibake-Invarianten)*, `tests/test_sniffer_and_importer.py`, `tests/test_exporter_and_recipes.py`, `tests/test_phase21_date_conversion.py`, `tests/test_phase22_mojibake.py`, `tests/test_i18n.py`
  * **50b:** `tests/test_phase50b_security_and_storage.py` *(neu anlegen: `_polars_bootstrap`-Fallback löscht nie `base_root`, Polars-Sandbox blockiert `deserialize`/`meta`/`serialize`/`show_graph`/`rolling_map`, Bucketed-Export-GC-Pinning & `release_unreferenced`-Race, `file_lock`-Heartbeat-TOCTOU & Symlink-`lstat`, Spreadsheet/JSON-Retry-Overrides & ZIP-Preamble/Custom-Sheet/ODS-Repeat-Bomb)*, `tests/test_temp_store_and_ooc.py`, `tests/test_file_lock.py`, `tests/test_formulas_and_python.py`, `tests/test_phase35_spreadsheet_importer.py`, `tests/test_phase36_json_import.py`
  * **50c:** `tests/test_phase50c_formulas_and_shift.py` *(neu anlegen: > 10k `auto_fill` erhält externe Spaltenformeln + Recalc, Filter/Sort nach Stale-Formula-Edit, Bulk-/Struktur-Ops + Recalc/Export, horizontaler `delete_cells_shift` mit ausgeblendeter Zwischenspalte, vertikaler Shift mit `> 2^53`-Integer)*, `tests/test_phase47_formula_recalc.py`, `tests/test_engine_editoops_undo.py`
  * **50d:** `tests/test_phase50d_ui_and_header_safety.py` *(neu anlegen: Weg-2-Repair `is_dirty`, `save_current_file` übernimmt `sanitize_formulas`/`strict_encoding` & committet offene Editoren, > 32-KB-Zelle im Editor/FormulaBar, Header-Fokus `Ctrl+X`/`Ctrl+C`/`Ctrl+-` lässt Daten unberührt, `demote_header_to_row` mit `Ctrl+S` + unter aktivem Sort/Filter, `Undo` nach Header-Rename, `rename_column_interactive` auf headerloser CSV, Header-Paste mit `\x00`)*, `tests/test_phase49_editable_header_and_autofilter.py`, `tests/test_jagged_repair.py`, `tests/test_ui_table_and_clipboard.py`
  * **50e:** `tests/test_release_workflows.py`, `tests/test_recipe_and_codegen.py`, `tests/test_i18n.py`
  * **50f:** `tests/test_phase50f_beta_scope_and_ui.py` *(neu anlegen: `UserConfig`-Defaults & Roundtrip für `formula_manual_recalc_notice_shown` & `enable_python_code_expressions`, einmaliges Ersthinweis-Popup bei erster Formeleingabe + kein zweites Popup danach, UI-Button „Formeln neu berechnen“ sichtbar & funktional, Python-Code-Aktionen standardmäßig versteckt/deaktiviert und per Menü-Toggle ein-/ausblendbar)*, `tests/test_release_workflows.py`, `tests/test_phase26_user_config_and_settings.py`, `tests/test_phase47_formula_recalc.py`, `tests/test_i18n.py`
* **Abschluss-Check (am Ende von Phase 50):** `uv lock --check`, `uv run --extra dev ruff check .`, `uv run --extra dev mypy`, volle Suite `uv run --extra dev pytest`, danach Status von Phase 50 (und Teilpaketen 50a–50f) auf `abgeschlossen` setzen.

---

### Phase 51 (Release-Blocker, Bugfixes & UX-Revamp für Version 1.0: Header-Navigation, Header-Direkteingabe, Windows SmartScreen & CSV-Repair-UI)

> **Status:** `abgeschlossen` *(Teilpakete: 51a `abgeschlossen` · 51b `abgeschlossen` · 51c `verschoben` · 51d `abgeschlossen`)*
> **Relevante Dateien:**
> * **51a (`Tab`-Navigation im Header):** `src/csv_editor/ui/_header_row_bar.py`, `src/csv_editor/ui/table_view.py`.
> * **51b (Direkteingabe im Header ohne vorheriges Schreiben im Körper):** `src/csv_editor/ui/_header_row_bar.py`, `src/csv_editor/ui/table_view.py`, `src/csv_editor/ui/formula_bar.py`.
> * **51c (Windows SmartScreen – großes Problem / Release-Blocker):** `packaging/windows/build_windows.ps1`, `packaging/windows/ArpoGrid.spec`, `.github/workflows/release-windows.yml`, `.github/workflows/release.yml`.
> * **51d (UI-Revamp für CSV-Repair):** `src/csv_editor/ui/dialogs/jagged_repair_dialog.py`, `src/csv_editor/engine/jagged_repair.py`, `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`.

* **Festgehaltene Punkte / Aufgaben:**
  1. **51a – `Tab` im Header springt falsch:**
     * *Problem:* Beim Drücken von `Tab` in einer Header-Zelle springt der Fokus fälschlicherweise in die nächste Zeile im Tabellenkörper statt zur nächsten Header-Zelle rechts (bzw. bei `Shift+Tab` links).
     * *Ziel:* `Tab` innerhalb der Header-Zeile bewegt den Fokus (und committet ggf. den aktiven Header-Editor) zuverlässig zur nächsten Header-Zelle in derselben Header-Zeile; `Shift+Tab` zur vorherigen Header-Zelle.
  2. **51b – Erst nach Schreiben im Körper kann in den Header geschrieben werden:**
     * *Problem:* Aktuell lässt sich der Header nicht direkt als erste Aktion bearbeiten – man muss zuerst in eine Zelle im Tabellenkörper schreiben, bevor Eingaben im Header angenommen werden.
     * *Ziel:* Header-Zellen müssen sofort nach dem Öffnen/Erstellen einer Datei (ohne vorherigen Edit im Tabellenkörper) direkt per Klick + Tippen, `F2`, Doppelklick und über die `FormulaBar` editierbar sein.
  3. **51c – Windows SmartScreen (verschoben – wird nicht in Phase 51 gelöst):**
     * *Problem:* Windows Defender SmartScreen blockiert/warnt beim Start der ausgelieferten Windows-Binary („Der Computer wurde durch Windows geschützt“).
     * *Hinweis / Lösungsansatz für Release v1.0:* SmartScreen lässt sich nicht per App-Code ausschalten, sondern erfordert eine saubere Signierung & Reputation im Release-Prozess (z. B. Code-Signing-Zertifikat / Azure Trusted Signing in `build_windows.ps1` / `release-windows.yml` / `release.yml`, inkl. Zeitstempelserver, ggf. Einreichung bei Microsoft Security Intelligence gegen False Positives).
  4. **51d – UI-Revamp für CSV-Repair (`JaggedRepairDialog`):**
     * *Ziel:* Das Interface für die CSV-Reparatur übersichtlicher und verständlicher neu gestalten.
     * *Kerngedanke:* Für den Nutzer soll klar ersichtlich werden, welche Daten typischerweise in den **nicht betroffenen** (wahrscheinlich korrekten) Zeilen stehen – z. B. durch einen eigenen, **scrollbaren Bereich mit Beispielzeilen** aus den unauffälligen Zeilen (und ggf. kompakte Zusammenfassung der typischen Spalteninhalte), damit man defekte Zeilen direkt dagegen vergleichen kann.

* **Akzeptanzkriterien:**
  1. **51a:** `Tab` in Header-Zelle A springt zu Header-Zelle B (nicht in den Tabellenkörper); `Shift+Tab` springt zurück; laufende Header-Edits werden dabei sauber übernommen.
  2. **51b:** Direkt nach dem Öffnen/Anlegen einer Tabelle ohne vorherige Eingabe im Körper können Header-Zellen unmittelbar editiert werden.
  3. **51c:** Vor dem öffentlichen Release der ersten Version ist eine Lösung für die Windows-SmartScreen-Warnung umgesetzt und an der erzeugten Release-Binary verifiziert (z. B. signierte `.exe` / Installer).
  4. **51d:** Der überarbeitete CSV-Repair-Dialog zeigt eine klar erkennbare, scrollbare Vorschau von Beispielzeilen aus den nicht betroffenen / wahrscheinlich korrekten Zeilen, damit Nutzer Muster und Spalteninhalte direkt abgleichen können; i18n-Strings 1:1 in `de.json` und `en.json`.

* **Ziel-Tests (während Entwicklung):**
  * `tests/test_phase49_editable_header_and_autofilter.py` *(zu erweitern um `Tab`/`Shift+Tab` im Header sowie direktes Header-Editieren ohne vorherigen Body-Edit)*
  * `tests/test_phase50d_ui_and_header_safety.py`
  * `tests/test_jagged_repair.py` *(zu erweitern um die scrollbare Referenzvorschau nicht betroffener Zeilen im überarbeiteten Dialog)*
  * `tests/test_i18n.py`
  * `tests/test_release_workflows.py` *(falls Signier-Schritt in Release-Workflow ergänzt wird)*

---

### Phase 52 (Post-Audit-Bugfix-Paket: Importer-Sicherheit, Export/Recipe-Verträge, Zahlen-/Datums-Präzision, Formeln, OOC/Storage & UI-Stabilität)

> **Status:** `abgeschlossen` *(Teilpakete: 52a `abgeschlossen` · 52b `abgeschlossen` · 52c `abgeschlossen` · 52d `abgeschlossen` · 52e `abgeschlossen` · 52f `abgeschlossen` · 52g `abgeschlossen`)*
> **Relevante Dateien:**
> * **52a (Sicherheit & Importer-Härtung):** `src/csv_editor/engine/importers/xml_importer.py`, `src/csv_editor/engine/importers/spreadsheet.py`, `src/csv_editor/engine/importers/json_importer.py`, `src/csv_editor/engine/importers/__init__.py`.
> * **52b (Export-, `UserConfig`- & Recipe-Verträge):** `src/csv_editor/engine/user_config.py`, `src/csv_editor/engine/exporter.py`, `src/csv_editor/engine/recipe.py`, `src/csv_editor/engine/_columns.py`, `src/csv_editor/engine/_editing.py`, `src/csv_editor/engine/dates.py`.
> * **52c (Zahlen-/Datums-Präzision, Import/Sniffing & Sidecar-Hygiene):** `src/csv_editor/engine/numbers.py`, `src/csv_editor/engine/importer.py`, `src/csv_editor/engine/sniffer.py`, `src/csv_editor/engine/dates.py`, `src/csv_editor/engine/jagged_repair.py`, `src/csv_editor/engine/mojibake.py`.
> * **52d (Formeln, Compiler, Python-/Polars-Ausdrücke & Recalc):** `src/csv_editor/engine/_expression_ops.py`, `src/csv_editor/engine/_formula_dates.py`, `src/csv_editor/engine/_calc_compiler.py`, `src/csv_editor/engine/_formula_agg.py`, `src/csv_editor/engine/formulas.py`, `src/csv_editor/engine/_formula_recalc.py`, `src/csv_editor/engine/calc_parser.py`.
> * **52e (Autofill, Cell-Shift, Filter/Replace/Stats, OOC, Storage & Locks):** `src/csv_editor/engine/_autofill.py`, `src/csv_editor/engine/_cell_shift.py`, `src/csv_editor/engine/_ops_filter_sort.py`, `src/csv_editor/engine/_ops_find_replace.py`, `src/csv_editor/engine/_ops_stats_mass.py`, `src/csv_editor/engine/_out_of_core.py`, `src/csv_editor/engine/_lifecycle.py`, `src/csv_editor/engine/csv_engine.py`, `src/csv_editor/engine/temp_store.py`, `src/csv_editor/engine/_polars_bootstrap.py`, `src/csv_editor/engine/file_lock.py`.
> * **52f (UI-Kern, Dialoge, Threading/Locks, HTML-Sicherheit & Infra/Packaging):** `src/csv_editor/ui/table_model.py`, `src/csv_editor/ui/table_view.py`, `src/csv_editor/ui/main_window.py`, `src/csv_editor/ui/workers.py`, `src/csv_editor/ui/dialogs/autofilter.py`, `src/csv_editor/ui/dialogs/python_calc.py`, `src/csv_editor/ui/dialogs/jagged_repair_dialog.py`, `src/csv_editor/ui/dialogs/mojibake_repair.py`, `src/csv_editor/ui/dialogs/settings_dialog.py`, `src/csv_editor/ui/dialogs/export_dialog.py`, `src/csv_editor/ui/dialogs/import_wizard.py`, `src/csv_editor/ui/dialogs/sort_dialog.py`, `src/csv_editor/ui/dialogs/standard_filter_dialog.py`, `src/csv_editor/ui/dialogs/find_replace.py`, `src/csv_editor/ui/dialogs/column_type_dialog.py`, `src/csv_editor/ui/dialogs/date_format_dialog.py`, `src/csv_editor/ui/dialogs/mass_ops.py`, `src/csv_editor/ui/dialogs/recipe_panel.py`, `src/csv_editor/crash_log.py`, `run.ps1`, `packaging/macos/build_dmg.sh`, `packaging/macos/ArpoGrid.spec`, `pyproject.toml`, `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`.
> * **52g (CSV-Repair-Dialog Layout, Weg-2-Safety, Anker-UX & Rohtext-Inspektor):** `src/csv_editor/ui/dialogs/jagged_repair_dialog.py`, `src/csv_editor/engine/jagged_repair.py`, `src/csv_editor/engine/dates.py`, `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`.

* **Aufgaben:**
  1. **52a – Sicherheit & Importer-Härtung:**
     * *Hoch – `xml_importer.py` (`_create_safe_xml_parser`, L129–147):* Auf CPython liefert `ET.XMLParser()` die C-Implementierung (`_elementtree.XMLParser`) ohne `.parser`-Attribut, sodass sämtliche DTD/Entity/XXE-Handler stillschweigend nie registriert werden. Auf echte Expat-/pure-Python-Parser-Erstellung (`xml.parsers.expat.ParserCreate()` oder `pyexpat`-gebundenen Parser) umstellen, sodass `<!DOCTYPE ...>` und `<!ENTITY ...>` deterministisch geblockt werden.
     * *Hoch – `spreadsheet.py` (L152–352):* (a) `_validate_ooxml_worksheet_safety()` darf bei vorhandenem `<dimension>` im ersten 64-KB-Block nicht ungeprüft abbrechen (echte `<c r="...">`-Spans prüfen); (b) `_validate_ods_content_xml_safety()` darf `<!ENTITY` nicht nur als rohe 64-KB-ASCII-Bytes prüfen (UTF-16/Padding-Bypass) und muss `ET.iterparse()` gegen DTDs absichern; (c) ZIP-Größen-/Ratio-Limits gegen tatsächlich dekomprimierte Bytes statt allein gegen `info.file_size` absichern.
     * *Mittel/Niedrig – `json_importer.py` & `importers/__init__.py`:* `_json_decode_tls.counter` in `_iter_ndjson()` nicht über `yield`-Grenzen hinweg aktiv halten; `\x00` in JSON durch `U+FFFD` ersetzen (statt still zu löschen); NDJSON-Preview/Sniffer an Import angleichen (einzeilige Dict-Arrays `[{...}]`, mehr als 10 kaputte Startzeilen); `unparsable_overlay_limit` in `import_to_ipc()` auch an Nicht-CSV-Importer weiterreichen.
  2. **52b – Export-, `UserConfig`- & Recipe-Verträge:**
     * *Hoch – `user_config.py` (L171–181) ↔ `exporter.py` (L1141–1151, L1686–1693) & `recipe.py` (L601–608):* Header-Writer bei leerem `quote_char=""` wie den Data-Writer absichern (sonst `TypeError`); `delimiter`/`quote_char` strikt validieren (`len == 1`, `delimiter != quote_char`, nicht `\r`/`\n`), damit weder der Polars-Fast-Path kaputte CSVs schreibt noch der Python-Fallback nach dem Import crasht.
     * *Hoch – `_columns.py` (`serialize_export_config`, L1079–1087):* `sanitize_formulas` und `strict_encoding` mitserialisieren, damit gespeicherte Rezepte den Formel-Injektionsschutz und strenge Encoding-Prüfung nicht stillschweigend deaktivieren.
     * *Hoch – `_editing.py` (`paste_tsv_block_op`, L792–801):* Regression aus Phase 50 (`bbde9d6`) beheben: bei `header_renames` `params={"old_name": old_name, "new_name": target_name}` statt `"col_id"` schreiben.
     * *Mittel – `recipe.py` & `_columns.py`:* `"cols": None` in `_validate_recipe_step()` für `deduplicate`/`drop_column`/`reorder_columns`/`trim` ablehnen (oder in `_apply_step()` sauber behandeln); `mojibake_repair` mit `"cols": []` auf `raw_cols is not None` prüfen (nicht alle Spalten reparieren); `auto_mdy`/`auto_ymd` in `dates.build_parse_datetime_expr()` sauber unterstützen statt still als DMY-first zu parsen; negative Zeilenindizes in `auto_fill` und unhashable Elemente in `in_set`/`not_in_set` in `validate()` ablehnen; `build_filter_sort_recipe_steps()` gegen `None` in `in_set`/`not_in_set` (`sorted()`) absichern; Unicode-Ziffern bei `k.isdigit()` in `_validate_import_config()` abfangen; `read_columns_for_physical_ids()` (`exporter.py:850`) um `first_id >= 0` ergänzen.
  3. **52c – Zahlen-/Datums-Präzision, Import/Sniffing & Sidecar-Hygiene:**
     * *Hoch – `numbers.py` (L175–239, L373–406) & `jagged_repair.py` (L1783–1812):* `parse_number_scalar()`, `parse_int_scalar()`, `build_parse_float_expr()` und `_build_parse_int_from_float_expr()` dürfen Ganzzahlen `> 2^53` mit Tausendertrennzeichen oder Dezimal-`.0`/`,0` nicht über `float()` runden (`oversize_int`-Guard auch auf separierte Zahlen anwenden). `_common_shifted_arrow_type()` in `jagged_repair.py` muss wie `_cell_shift.py` auf `Int64`-Präzisionsverlust `> 2^53` prüfen (statt still zu runden oder per `pc.cast` mit `ArrowInvalid` abzubrechen).
     * *Mittel – `importer.py` & `sniffer.py`:* Spaltenweise Dezimaltrennzeichen-Erkennung (`detect_column_decimal_separator()`) im Import (Gang 1 & Gang 2) und Preview berücksichtigen; BOM-loses reines ASCII-UTF-16/32 vor dem UTF-8-Decode über `\x00`-Heuristik erkennen; `_trim_incomplete_last_line()` bei `is_truncated=True` um trailing `\r` bereinigen; Parität zwischen Polars-Fast-Path, PyArrow und Gang 2 (unquoted leere Zellen bei `all_as_text=True`, UTF-8-BOM-Stripping in Gang 2, `if first_row_polars is None: return None` bei > 4-MiB-Header, konsistentes `None` vs. `""` bei dynamischen Batch-1+-Überhangspalten).
     * *Mittel/Niedrig – `dates.py`, `spreadsheet.py`, `jagged_repair.py`, `mojibake.py`, `numbers.py`:* `Q`-Token-Grenzen in `translate_calc_date_pattern()` / `date_pattern_to_regex()`; `resolve_column_date_mode()` für gemischte ISO+US/EU-Spalten absichern; `build_date_series_fn()` um `MM-DD-YYYY` ergänzen; Spreadsheet-`_make_date_formatter()` für deutsche Monatsnamen/`Q`-Token korrigieren; bei Abbruch/Fehler mitten in Multi-Column-Ops (`mojibake.py`, `dates.py`, `numbers.py`) bereits erzeugte Sidecars per `try/except BaseException` aufräumen; Jagged-Repair-Randfälle (Cutoff bei `max_solver_steps = 50_000` als mehrdeutig markieren, `preview_jagged_repair` mit `expected_col_count=None` nicht mit stale Cache-Breite mischen, `"decimal"`-Anchor mit Tausendertrennzeichen).
  4. **52d – Formeln, Compiler, Python-/Polars-Ausdrücke & Recalc:**
     * *Hoch – `_expression_ops.py` (L806–858):* `cond_agg_lookups` sequenziell an `df` anhängen (`df = df.with_columns([v_s, e_s])` pro Iteration) und im Legacy-Auto-Resolve-Pfad topologisch ordnen, damit verschachtelte `COUNTIF`/`SUMIF`/`AVERAGEIF` nicht mit `ColumnNotFoundError` crashen.
     * *Hoch – `_formula_dates.py` (L218, L246, L314) & `_calc_compiler.py` (L1404–1406):* Alle `.floor().cast(pl.Int32)`- und `DATE()`-`.cast(pl.Int64)`-Aufrufe erst nach `is_finite()`/Bounds-Guard (bzw. mit `strict=False`) ausführen, damit `"inf"`, `"nan"`, `"999999999999"` oder `1e20` keinen `InvalidOperationError` auslösen.
     * *Hoch – `_calc_compiler.py` (L1473) & `formulas.py` (L736–747):* Overflow in `_aggregate_range()` sauber als `#NUM!`-Fehlerzustand behandeln statt `float("#NUM!")` mit `ValueError` crashen zu lassen.
     * *Mittel – `_calc_compiler.py`, `_formula_agg.py`, `_expression_ops.py`:* Horizontales `SUM`/`AVG` und konstantes `SUMIF` auf `is_finite()`/`#NUM!` prüfen; Boolean-Null-Vergleiche (`=D1<>TRUE`) und `COUNTIF`/`SUMIF`/`AVERAGEIF` für `"TRUE"`/`"WAHR"`/`"FALSE"`/`"FALSCH"` zwischen Hash-Lookup und konstantem/skalarem Pfad angleichen; Python-Modus-`eval()` für Python-3.11-Comprehensions reparieren (gemeinsamer Scope statt getrennter `safe_globals`/`local_ns` bzw. konsistentes Closure-Binding) und `val`-Binding bei neuer Spalte (`overwrite_col_id=None`) auf `columns[0]` korrigieren; DoS-Limits für Backtracking-`re`, `**`, `math.factorial`, f-String-Padding, `repeat_by`/`str.pad_start` prüfen bzw. absichern und Batch-Reset-Semantik von `pl.cum_sum`/`shift` klar abfangen.
     * *Niedrig – `formulas.py`, `_calc_compiler.py`, `_formula_recalc.py`, `calc_parser.py`, `_formula_agg.py`:* `Decimal.quantize` bei `ROUND(1e30; 0)` (`#NUM!`), `1.0 + 1e-15`-Bias bei `ROUND(1.004999999999999; 2)`, `changed_cells > AUTO_RECALC_CELL_LIMIT` (`2001..N`), führendes Whitespace in `shift_calc_formula()`, sowie totes unbatched `.collect()` in `build_hash_lookup_conditional_agg()` entfernen oder out-of-core umstellen.
  5. **52e – Autofill, Cell-Shift, Filter/Replace/Stats, OOC, Storage & Locks:**
     * *Hoch – `_autofill.py` (L383–391, L822–971, L2044):* `col_map` und `FormulaCompiler` in `fill_selection_on_snapshot()` nach jedem Sidecar-Write aktualisieren; `stream_fill_column_to_sidecar()` gegen stillen `Int64→Float64`-Präzisionsverlust (`> 2^53`) absichern; `fill_right_columns_op()` `src_col_ref` aktualisieren, wenn `src_col_id` Teil von `dst_col_ids` ist, und abhängige Formeln neu berechnen.
     * *Hoch – `_ops_filter_sort.py` (L117–208) & `_ops_find_replace.py` (L622, L1021):* `Boolean`-zu-String-Casing (`"True"`/`"False"` vs. `"true"`/`"false"`) zwischen Filter-Sampling, `_build_filter_expr()`, `find_next_op()`, `replace_all_op()`, `replace_in_selection_op()`, `transform_text_op()` und `split_text_to_columns_op()` vereinheitlichen.
     * *Hoch – `_out_of_core.py` (L817–825):* `run_merge`-Sortierung darf `run_sort_exprs` nicht vor dem ersten nicht-leeren Datum-Sample einfrieren (Samples vollständig sammeln bzw. Typen sauber nachpflegen).
     * *Hoch – `_ops_stats_mass.py` (L97–121):* `_polars_accumulate_series()` an `try_parse_float()` angleichen (US-Tausender `"1,234.56"` / `"1,234,567"` unterstützen, fehlerhafte DE-Strings `"12.34,56"` / `"1.2.3,4"` ablehnen).
     * *Mittel – `_lifecycle.py`, `csv_engine.py`, `temp_store.py`, `_polars_bootstrap.py`:* `formula_errors`-Cache gegen Dokument-Reset-/Undo-Kollision absichern (Dokument-Generation prüfen statt nur `ver in formulas_by_ver`, `formula_errors` bei `final_cols is None` nicht in-place auf Undo-Snapshots mutieren); `_gc_temp_store()` / `release_unreferenced()` nicht unter `CsvEngine._lock` ausführen; verschachteltes `staging_op_context()` nach Transfer an `parent_scope` nicht zurückrollen; `_session_dir`-Leak in `TempStore.close_all()` bei Spill-Timeout beheben; `cleanup_stale_sessions()` auch auf verwaiste `arpogrid_polars_ooc_<dead_pid>_*`-Ordner aus `_polars_bootstrap.py` ausweiten; `release_unreferenced()` beim Dokumentwechsel/Verwerfen (`Ctrl+N` / Öffnen) auch nicht mehr benötigte Polars-Spill-Dateien im Unterordner `_polars_ooc/` bereinigen; `_match_mount_fstype()` in `_polars_bootstrap.py` auf `>=` umstellen (überlagertes `tmpfs`); `export_csv()` `_recipe_export_config`-Write mit Generation-Guard; `POLARS_OOC_MEMORY_BUDGET_MB`-Floor an enge `"eco"`-Budgets anpassen; `remove_file()`/`next_path()`-Containment konsistent machen.
     * *Mittel/Niedrig – `_cell_shift.py`, `_autofill.py`, `_ops_filter_sort.py`, `_ops_find_replace.py`, `_ops_stats_mass.py`, `_out_of_core.py`, `file_lock.py`:* `delete_cells_shift_op()` Streaming-Pfade auf `drop_formulas_for_edits()` umstellen und `slice.step` beachten; `> 2^53`-Präzision in numerischen Filtern und verbreitertem `Int64`-Sort erhalten; stale Formeln in `fill_selection_on_snapshot` (`> 10k`) entfernen; negative/gesteppte Slices in `_normalize_selection_blocks()` via `.indices()`; No-Op-Replacements in `replace_all_op()` überspringen & Inserted-Rows koerzieren; Spaltennamenskollision in `split_text_to_columns_op()` abfangen und negatives `max_splits` ablehnen; überlappende Slices in `compute_selection_stats_op()` deduplizieren; Unicode-Ziffern in `_expand_polars_replacement()`; `pl.Null`-Batch in `_KeyIpcSpillWriter` nicht zu `pl.String` verbreitern; Sidecar-String-Writer einheitlich auf `pa.large_string()`; `file_lock.py` auf Windows mit `os.O_BINARY`, JSON-`"token": null`-Guard und `_token`-Zuweisung erst nach erfolgreichem `O_CREAT | O_EXCL`.
  6. **52f – UI-Kern, Dialoge, Threading/Locks, HTML-Sicherheit & Infra/Packaging:**
     * *Hoch – `table_model.py` (L528–549, L1280–1292):* `_apply_materialized_edit()` darf ungeladene horizontale Spalten einer breiten Tabelle nicht mit `[None] * target_len` befüllen; `_store_page()`-Trim-Schleife darf keine sichtbaren Spalten bei `_desired_col_ids() is None` auswerfen (sonst Endlos-Schleife Evict → Re-Fetch).
     * *Hoch – `table_view.py` (L1519–1538, L2365–2382, L3036–3056, L3170–3194, L4024–4035):* `Shift+Down` im Header muss `_header_sel_range` konsistent beim Verlassen räumen (sonst leckt `Ctrl+C` Header / `Ctrl+X` leert Header); unzusammenhängende Mehrfachauswahlen in Copy/Cut/Fill-Down nicht auf Bounding-Box zusammenziehen; Doppelklick auf Fill-Handle darf bei leerer Nachbarzelle darunter (oder `> 100k` Zeilen) nicht blind bis EOF füllen.
     * *Hoch – `main_window.py` (L1060–1085, L1515–1524, L1734–1743):* `staged_lock` bei abgebrochenem/überholtem Import und beim Fensterschließen zuverlässig freigeben (auch wenn `_is_stale_callback()` greift).
     * *Hoch – `autofilter.py` (L440–462), `python_calc.py` (L183–298), `jagged_repair_dialog.py` (L662–708):* `AutoFilterDialog` darf bei `has_more=True` und `not self._inclusion_mode` niemals `not_in_set` zu `in_set` kippen; `PythonCalcDialog` muss `apply_btn` bei Änderungen sofort deaktivieren und beim Schließen den Preview-Worker sauber abbrechen; `JaggedRepairDialog` muss Alive-Guards in Signal-Closures setzen und das Pool-Teardown ohne Main-Thread-Block absichern.
     * *Mittel/Niedrig – `workers.py`, `table_model.py`, `table_view.py`, `main_window.py` & Dialoge:* `_in_flight`-Race bei Upgrade Partial→Full-Fetch und 3-Seiten-Viewport-Eviction in `DebouncedPageFetcher`; `_page_col_bytes`/`_cached_bytes`-Drift bei Edits/Materialisierung; asynchrone Phantom-Edits (`> 50k`) vor `Ctrl+S`/Schließen absichern; `_commit_active_editors()` in `_confirm_discard_before_restart()`; FormulaBar-Fehlerhinweis nur für aktive Zelle aktualisieren & bei Phantom-Zelle leeren; synchrone Main-Thread-I/O-Calls (`fetch_page`, `_lock_manager.acquire()`) entschärfen/auslagern; `setModel()`-Signal-Doppelverbindungen vermeiden; einzeiligen Header-Paste auf Überlauf erweitern & `fill_down_selection` auf reale Zeilen clampen; `in_flight`-Requeue in `_apply_materialized_edit()`; `unfreeze_columns()` beim Öffnen einer zweiten Datei; `on_cancelled`/`on_failed` bei `apply_memory_mode("eco")`; Unescaped `AutoText`/HTML in Labels/Tooltips/`QMessageBox`/`ProgressDialog` konsequent über `safe_tooltip()` / `safe_plain_dialog_text()` absichern; `MojibakeRepairDialog.selected_col_ids()` bei leerer Checkbox-Auswahl nicht auf `preview_col_combo` zurückfallen; `SettingsDialog` (`_is_text_encoding()`, `quote_char != delimiter`, `last_open_dir`), `ExportDialog` (Encoding-Check, kein „Überschreiben" auf Verzeichnissen), `ImportWizardDialog` (`accept()`-Validierung, benutzerdefinierter JSON-Pfad, `deleteLater()` auf `JaggedRepairDialog`), `AutoFilterDialog` (weitere Bedingungen derselben Spalte & `case_sensitive`), `SortDialog`/`StandardFilterDialog` (veraltete `col_id` nicht still auf Spalte 0, `StandardFilterDialog`-Set-Werte mit `;`), `DateFormatDialog` (`"None"`-Zählung & leeres Zielformat), `DeduplicateDialog`/`TextTransformDialog` (0-Spalten-Guard), `RecipePanelDialog` (`.csvrecipe.json`-Suffix), Debounce-Timer in `done()`/`closeEvent()` stoppen; tote hartcodierte DE-Konstanten in `autofilter.py` entfernen & `sort_dialog.py`-Typannotation (`Callable`) korrigieren.
     * *Infra & Packaging:* `run.ps1` Argument-Quoting für Pfade mit Leerzeichen in PowerShell 5.1 (`-NoConsole`); `crash_log.py` Rotation bei aktivem `_FAULT_LOG_HANDLE` (Windows `WinError 32` / POSIX `crash.log.1`); `packaging/macos/build_dmg.sh` & `ArpoGrid.spec` (`ARPOGRID_RELEASE_VERSION` stempeln + Entitlements für `codesign --options runtime` prüfen); optional `mypy`-Abdeckung über `ui/`/`main.py` prüfen.
  7. **52g – CSV-Repair-Dialog Layout, Weg-2-Safety, Anker-UX & Rohtext-Inspektor:**
     * *UI-Layout & Datumsformat-Konvention (`jagged_repair_dialog.py`, `dates.py`, `jagged_repair.py`, `de.json`, `en.json`):*
       * Hauptinhalt des Repair-Dialogs in eine vertikale `QScrollArea` (`setWidgetResizable(True)`) packen und die unteren Buttons (**„Repariert importieren“ / „Abbrechen“**) fest außerhalb der `QScrollArea` am unteren Fensterrand verankern (sowie Initial-/Mindesthöhe an die verfügbare Bildschirmhöhe anpassen), damit die Import-Buttons auch auf kleineren Displays / Windows-Skalierung (125–150 %) immer sichtbar und erreichbar bleiben.
       * Obere Workflow-Hinweisbox (`hint_label`: *„1. Inspect typical unaffected rows...“*) und das Info-Banner *„50 sample rows...“* (`clean_samples_info_label`) entfernen.
       * **Verbindliche UI-Konvention für Datums-/Zeitformate:** In der gesamten UI **immer** lesbares Beispiel + Formatnotation anzeigen (z. B. `1999-12-31 13:37:00 (JJJJ-MM-TT HH:MM:SS)` bzw. EN `YYYY-MM-DD HH:MM:SS`), **niemals** technische Standard-Codes wie `ISO-8601` oder `ISO` als UI-Label. Bestehende Ausreißer in `de.json`/`en.json` bereinigen (insbesondere `engine.jagged.date_presets.iso8601` und `engine.dates.source_modes.ymd`); der interne Alias `"ISO-8601"` in `date_pattern_to_regex()` bleibt abwärtskompatibel für bestehende Configs/Rezepte erhalten.
     * *„Unaffected Rows“-Auswahl härten & klar benennen (`jagged_repair.py`, `jagged_repair_dialog.py`, `de.json`, `en.json`):*
       * In `load_raw_csv_preview_cache()` (`jagged_repair.py:1442–1452`) auch Zeilen verwerfen, auf die eine überlange Zeile (`len(next_row) > expected_n`) folgt oder die unmittelbar auf eine strukturell fehlerhafte Zeile (`len(prev_row) != expected_n`) folgen; bei gesetzten Anker-Regeln Sample-Zeilen gegen aktive Anker prüfen.
       * Gruppen-Beschriftung ehrlich formulieren (z. B. *„Referenz: Zeilen mit regulärer Spaltenzahl (voraussichtlich unauffällig)“*).
     * *Paket A – Solver-Safety (False-Positive-Lücken schließen, `jagged_repair.py`, `jagged_repair_dialog.py`):*
       * **Guard für `has_any_anchor == False`:** In `_is_standalone_next_record` / `_try_lookahead_merge` verhindern, dass ohne gesetzte Ankerspalte bereits bei `k = 1` intakte `M == N`-Folgezeilen still als **Grün** geschluckt werden (`ambiguous`/Abbruch + klare UI-Warnung).
       * **Ein-Anker-Schutz in `_try_newlines_first_merge`:** Wenn nur **ein** Prefix-Anker gesetzt ist (sodass `_looks_like_full_row_with_bad_prefix_anchor` mangels weiterem starkem Anker nie greift), eine `M == N`-Folgezeile mit fehlerhaftem Prefix-Wert (z. B. ID-Tippfehler `102a;Müller;Neukunde` oder wiederholter Header) nicht still als **Grün** in die Vorgängerzeile schlucken, sondern konservativ als `ambiguous`/Abbruch behandeln.
     * *Paket B – Anker-UX für Nicht-Regex-Nutzer (`jagged_repair.py`, `jagged_repair_dialog.py`, `de.json`, `en.json`):*
       * **Neue Anker-Art `starts_with` („Beginnt mit“ / „Starts with“):** Strikt **literaler** Präfix-Vergleich ohne Regex-Auswertung (Fast-Path `str.startswith(...)`, Regex-Erzeugung zwingend über `re.escape(...)`; **nur** `regex` interpretiert Regex-Syntax). Mehrfach-Präfixe klar und dokumentiert unterstützen (z. B. `INV-, RE-`), inklusive expliziter Unit-Tests mit Regex-Metazeichen (`\D`, `.*`, `[a-z]`, `(foo)`).
       * **Sicherer Datums-Autorecognizer (nur beim manuellen Wählen von `Datum / Zeit`):** Erst wenn der Nutzer auf einer Spalte explizit `Datum / Zeit` auswählt, prüft der Recognizer gängige Standardformate (ohne kompaktes `20261223`) gegen alle nicht-leeren `M == N`-Werte dieser Spalte im bereits geladenen 25k-`RawCsvPreviewCache` mit **100 %-Match** und wählt das passende Preset im Stufe-2-Dropdown automatisch vor. Bei echten Mehrdeutigkeiten (`TT/MM/JJJJ` vs. `MM/TT/JJJJ` oder 2-stelligen Jahren ohne beweisenden Wert `> 12` bzw. `> 31`) **nicht** still raten, sondern einen klaren Prüf-Hinweis anzeigen. Dabei prüfen, ob `date_pattern_to_regex()` einstellige Tage/Monate (`5.1.2026`) bzw. optionale Sekundenbruchteile sinnvoll abdecken sollte.
     * *Paket C – UI-Klarheit & Discoverability (`jagged_repair_dialog.py`, `de.json`, `en.json`):*
       * **`allow_empty`-Erklärung & Stichproben-Hinweis:** Default `allow_empty=False` und `strict_empty=False` auf `M == N` bleiben unverändert; Label/Tooltip ehrlich schärfen (*„Leer bei Reparatur/Split erlauben“* + Hinweis, dass Start-Anker vor Freitext nie leer matchen). Über `ColumnSampleSummary` (`non_empty_count < total_sample_rows`) einen Hinweis an der Regelzeile anzeigen, wenn ein Anker auf einer Spalte gesetzt wird, die in der Stichprobe bereits leere Zellen enthält.
       * **Kontext-Hinweise:** Wenn `auto` nach einer `clean`-Zeile (letzte Spalte = Freitext, Prefix-Anker gesetzt) `unresolved`-Folgezeilen findet, einen kurzen Hinweis im Dialog anzeigen, der auf `newlines_first` in den erweiterten Optionen verweist (inkl. direktem Aufklappen). Bei `unresolved` wegen `M < N` im Grund/Tooltip kurz vermerken, dass nicht reparierte kurze Zeilen beim Import rechts leer ergänzt werden.
     * *Paket D – Rohtext-Inspektor („Rohtext ansehen…“, 5-GB-tauglich, `jagged_repair.py`, `jagged_repair_dialog.py`, `de.json`, `en.json`):*
       * Sekundärer Button in `preview_bar` (oder Doppelklick auf Problemzeile) öffnet leichtgewichtiges Monospace-Popup mit sichtbaren echten Quotes, Delimitern, Zeilenenden (`\r\n`/`\n`/`\r`), Tabs (`\t`) und `\x00`.
       * **Zwingende 5-GB-Architektur:** Beim Laden von `RawCsvPreviewCache` den Byte-Offset des Cache-Fensters (bzw. eine kleine Offset-Zuordnung für Zeilen im Fenster) mitführen, damit `source_line` nicht durch mehrzeilige gequotete Zellen gegen physische Textzeilen verrutscht und kein 4,5-GB-Re-Scan entsteht; Auslesen per `O(1)` `seek()`, hartes **64-KB-Byte-Cap** (auch innerhalb einzelner überlanger Zeilen, kein unbegrenztes `readline()`), `errors="replace"`, asynchron im `QThreadPool` mit `CancelToken`.
     * *Paket E – Problemzeilen nach dem Import auffindbar machen (Brücke Weg 2 → Weg 1, `jagged_repair.py`, `jagged_repair_dialog.py`, `de.json`, `en.json`):*
       * **Maschinenlesbarer Fehlercode:** Stabiles, sprachunabhängiges Literal/Code-Feld (z. B. `clean`, `repaired_delimiter`, `repaired_newline`, `repaired_combined`, `ambiguous_split`, `anchor_failed`, `no_freetext`, `no_valid_split`, `too_short_unmatched`) auf `JaggedPreviewItem` und im Streaming-Ergebnis für robuste Filter, CLI (`csv-editor run`) und Tests.
       * **Optionale Hilfsspalten beim reparierten Import (`include_repair_status_cols: bool = False` in `JaggedRepairConfig`, Opt-in-Checkbox im Repair-Dialog – prominent angeboten, wenn `ambiguous + unresolved > 0`):** Fügt im selben 1-Pass-Stream (`O(1)` Zusatz-RAM) die Spalten `_source_line` und `_repair_status` (bzw. kollisionssichere Namen bei Namenskonflikt) **zwingend vorne (Spalte 0 & 1, NIEMALS hinten)** ein, damit Überhang-Felder bei ungelösten `M > N`-Zeilen niemals in die Statusspalten rutschen. So lassen sich gelbe/rote Zeilen im Grid sofort filtern und gezielt mit Weg 1A/1B (inkl. „Nächste ungefilterte Zeile verbinden“) nacharbeiten; beim Aktivieren kurzer UI-Hinweis, die Hilfsspalten vor dem finalen Export wieder zu entfernen.
     * *Bewusste Nicht-Ziele (NICHT umsetzen):* Kein automatisches (grünes oder gelbes) Mergen von `M == N + M == N` im `auto`-Modus; kein Wechsel auf `allow_empty=True` als globaler Default; keine Erhöhung des `max_lookahead`-Defaults (`5` bleibt; `0..50` konfigurierbar); keine Advanced-Option „Trailing-Empty-Spalten auffüllen“; kein globaler „Alle Anker automatisch vorschlagen“-Button; kein heuristisches Scoring (CleverCSV-Stil) zum automatischen Umstufen von Gelb auf Grün; keine naive Nach-`csv.reader`-Quote-Reparatur (ungeschlossene Quotes ggf. erst nach realen Häufigkeitsmessungen als eigene Streaming-Rewind-Phase im Backlog prüfen).

* **Akzeptanzkriterien:**
  1. **52a:** `import_xml_to_ipc()` lehnt `<!DOCTYPE>` und `<!ENTITY>` unter CPython ab; manipulierte `.xlsx`-`<dimension>`, UTF-16-/gepaddete `.ods`-`<!ENTITY>` und ZIP-Bomben mit gefälschtem `info.file_size` werden abgewiesen; `\x00` in JSON wird zu `U+FFFD` und `_json_decode_tls.counter` leckt nicht über `yield`.
  2. **52b:** `export_quote_char=""` crasht den Header-Export nicht; `delimiter == quote_char` und `len(delimiter) != 1` werden vor dem Schreiben abgelehnt; `serialize_export_config()` erhält `sanitize_formulas` und `strict_encoding`; `paste_tsv_block_op()` erzeugt valide `rename_column`-Steps (`old_name`); `Recipe.validate()` lehnt `"cols": None`, negative `auto_fill`-Indizes und unhashable Set-Elemente ab; `mojibake_repair` mit `"cols": []` ändert 0 Spalten.
  3. **52c:** Ganzzahlen `> 2^53` (inkl. Tausender-Trennzeichen / `.0` / `,0` sowie in `collapse_cells_and_shift_left_op()`) werden weder gerundet noch per `ArrowInvalid` abgebrochen; Spalten-Dezimaltrennzeichen wird im CSV-Import & Preview korrekt erkannt; BOM-loses ASCII-UTF-16 und abgeschnittenes `\r` im Sniffer werden korrekt behandelt; Multi-Column-Sidecar-Ops leaken bei Abbruch keine Temp-Dateien.
  4. **52d:** Verschachteltes `COUNTIF`/`SUMIF` läuft ohne `ColumnNotFoundError`; `"inf"`, `"nan"`, `"999999999999"` und `1e20` liefern `#VALUE!`/`#NUM!` statt `InvalidOperationError` in Datumsfunktionen & `DATE()`; Range-Aggregate, horizontales `SUM`/`AVG` und `SUMIF` liefern bei Overflow `#NUM!`; Python-Comprehensions und `val` bei neuer Spalte funktionieren korrekt.
  5. **52e:** Multi-Column-Autofill und `fill_right_columns_op()` verwenden immer aktuelle Sidecars und triggern Formel-Recalc; `Boolean`-Casing ist in Filter/Replace/Transform/Split konsistent; `run_merge`-Sortierung erkennt Datumsspalten auch nach leeren Start-Batches; `_polars_accumulate_series()` entspricht `try_parse_float()`; `CsvEngine._lock` wird nicht über `release_unreferenced()` gehalten; `formula_errors` wird weder über Dokument-Resets noch in Undo-Snapshots verschmutzt; `cleanup_stale_sessions()` entfernt auch verwaiste `arpogrid_polars_ooc_*`-Ordner und `release_unreferenced()` räumt unbenutzte `_polars_ooc/`-Spill-Dateien beim Verwerfen/Dokumentwechsel auf.
  6. **52f:** Phantom-Edit in breiter Tabelle nullt keine ungeladenen Spalten; überbudgetierte Einzelseiten erzeugen keinen Evict/Re-Fetch-Loop; `Shift+Down` aus dem Header, disjunkte Auswahlen und Fill-Handle-Doppelklick arbeiten verlustfrei; `AutoFilterDialog` behält `not_in_set` bei `has_more=True`; `staged_lock` wird bei Abbruch/Schließen immer freigegeben; Dialog-/Tooltip-/Progress-Strings sind HTML-escaped; `de.json`/`en.json` bleiben 1:1 synchron.
  7. **52g:** Im `JaggedRepairDialog` sind `hint_label` und `clean_samples_info_label` entfernt, der Inhalt scrollt über `QScrollArea`, und die Import-/Abbrechen-Buttons bleiben stets sichtbar; alle Datums-/Zeit-UI-Labels nutzen Beispiel + Formatnotation (keine technischen `ISO`/`ISO-8601`-UI-Labels, interner Alias bleibt abwärtskompatibel); `clean_samples` schließt Nachbarzeilen kaputter/überlanger Zeilen aus und prüft aktive Anker; ohne Anker werden keine intakten `M == N`-Folgezeilen blind grün geschluckt und in `newlines_first` wird eine `M == N`-Folgezeile bei nur 1 verletztem Prefix-Anker nicht still als grün vernichtet; `starts_with` matcht strikt literal inkl. Mehrfach-Präfixen und Regex-Metazeichen; der Datums-Autorecognizer wählt nur bei 100 %-Match auf `M == N`-Cache-Werten automatisch vor und warnt bei Mehrdeutigkeit; `allow_empty`-Tooltip/Stichproben-Hinweis sowie Kontext-Hinweise (`newlines_first` / Rechts-Auffüllen bei `M < N`) sind aktiv; der Rohtext-Inspektor liest asynchron per `O(1)` `seek()` über `RawCsvPreviewCache`-Byte-Offsets mit 64-KB-Cap und `errors="replace"`; maschinenlesbare Fehlercodes sind gesetzt und die optionalen Hilfsspalten `_source_line` / `_repair_status` werden kollisionssicher **vorne (Spalte 0 & 1)** eingefügt (auch bei ungelösten `M > N`-Überhangzeilen positionsstabil); `de.json`/`en.json` 1:1 synchron.
  8. `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei; `uv lock --check`, `uv run --extra dev ruff check .`, `uv run --extra dev mypy` und die gesamte `uv run --extra dev pytest`-Suite laufen komplett grün.

* **Ziel-Tests (während Entwicklung):**
  * **52a:** `tests/test_phase52a_importer_security.py` *(neu anlegen: CPython-XML-DTD/Entity-Block, `.xlsx`-`<dimension>`-Bypass, ODS-UTF-16-`<!ENTITY>`, echte ZIP-Dekompressions-Byte-Caps, JSON-NUL-Replacement & TLS-Isolation, `unparsable_overlay_limit` für Nicht-CSV)*, `tests/test_phase35_spreadsheet_import.py`, `tests/test_phase36_json_import.py`, `tests/test_phase37_xml_import.py`, `tests/test_phase50b_security_and_storage.py`
  * **52b:** `tests/test_phase52b_export_and_recipe_contracts.py` *(neu anlegen: `export_quote_char=""` + `include_header`, `delimiter == quote_char` / `len != 1`, `sanitize_formulas` & `strict_encoding` im Recipe-Roundtrip, Paste mit `header_renames` → `Recipe.validate()`, `"cols": None`, `mojibake_repair` mit `"cols": []`, `auto_mdy`/`auto_ymd`, negative `auto_fill`-Indizes, unhashable `in_set`, `None` in `build_filter_sort_recipe_steps`)*, `tests/test_recipe_and_codegen.py`, `tests/test_user_config.py`, `tests/test_phase44_data_export_and_recipe_integrity.py`, `tests/test_phase50a_data_integrity.py`
  * **52c:** `tests/test_phase52c_precision_and_import.py` *(neu anlegen: `> 2^53`-Integers mit Tausendertrennzeichen/`.0`, `collapse_cells_and_shift_left_op` mit `> 2^53` + `Float64`, Spalten-Dezimaltrennzeichen `1,234`, BOM-loses ASCII-UTF-16, abgeschnittenes CRLF-`\r`, Gang-1/Gang-2-Empty/BOM-Parität, `Q`-Token-Grenzen, gemischtes ISO+EU-Datum, Sidecar-Cleanup bei Abbruch)*, `tests/test_sniffer_and_importer.py`, `tests/test_dates.py`, `tests/test_mojibake.py`, `tests/test_jagged_repair.py`, `tests/test_phase50_differential_properties.py`
  * **52d:** `tests/test_phase52d_formulas_and_expressions.py` *(neu anlegen: verschachteltes `COUNTIF`/`SUMIF`, `YEAR`/`MONTH`/`DAY`/`DATE` mit `"inf"`/`"nan"`/`1e20`/`"999999999999"`, Overflow-`#NUM!` in Range-Aggregaten/horizontales `SUM`/`SUMIF`, Python-Comprehensions & `val`-Binding bei neuer Spalte, `Boolean`-Null-Vergleich & `COUNTIF("TRUE")`/`"WAHR"`, `ROUND(1e30; 0)` & `changed_cells > 2000`)*, `tests/test_formulas_and_python.py`, `tests/test_phase34e_calc_functions.py`, `tests/test_phase47_formula_recalc.py`, `tests/test_phase50c_formulas_and_shift.py`
  * **52e:** `tests/test_phase52e_ops_ooc_and_storage.py` *(neu anlegen: Multi-Column-Autofill mit Overlay-Edits, `fill_right_columns_op` inkl. `src` in `dst` & Recalc, `Boolean`-Casing in Filter/Replace/Transform/Split, `run_merge`-Datumssort nach leeren Start-Batches, `_polars_accumulate_series` US/DE-Parität, `formula_errors`-Reset-/Undo-Isolation, `staging_op_context`-Nesting, `TempStore.close_all()`-Spill-Timeout, `cleanup_stale_sessions` inkl. `arpogrid_polars_ooc_*`, `release_unreferenced` inkl. `_polars_ooc/`, überlagertes `tmpfs`, `file_lock` `O_BINARY`/JSON-`null`/`_token`, `delete_cells_shift_op` Formel-Erhalt)*, `tests/test_filter_sort_mass_ops.py`, `tests/test_phase23_autofill_series.py`, `tests/test_phase24_find_replace_selection.py`, `tests/test_phase32_ooc_and_performance.py`, `tests/test_phase40a_storage_and_io.py`, `tests/test_phase43_storage_and_lifecycle_hardening.py`
  * **52f:** `tests/test_phase52f_ui_and_dialogs.py` *(neu anlegen: Phantom-Edit in breiter Tabelle, überbudgetierte Einzelseite ohne Evict-Loop, `Shift+Down` Header-Selection-Cleanup, disjunkte Copy/Cut/Fill-Auswahl, Fill-Handle-Doppelklick bei leerer Nachbarzelle, `staged_lock`-Cleanup bei Cancel/Close, `AutoFilterDialog` `not_in_set` bei `has_more=True`, `PythonCalcDialog` Apply-Disable & Worker-Abbruch, `JaggedRepairDialog` Teardown, `DebouncedPageFetcher` `_in_flight`-Race & 3-Seiten-Viewport, `MojibakeRepairDialog` 0-Spalten-Auswahl, `SettingsDialog`/`ExportDialog`/`ImportWizardDialog`-Validierung, HTML-Escaping)*, `tests/test_ui_table_and_clipboard.py`, `tests/test_adaptive_cache.py`, `tests/test_phase40e_ui_and_responsiveness.py`, `tests/test_phase49_editable_header_and_autofilter.py`, `tests/test_phase50d_ui_and_header_safety.py`, `tests/test_phase38_macos.py`, `tests/test_i18n.py`
  * **52g:** `tests/test_jagged_repair.py` *(zu erweitern um: `QScrollArea` + stets sichtbare Import-Buttons ohne `hint_label`/`clean_samples_info_label`, Datumsformat-UI-Labels ohne `ISO`/`ISO-8601` + Abwärtskompatibilität interner `"ISO-8601"`-Alias, `clean_samples`-Ausschluss bei vorheriger kaputter / nächster überlanger Zeile + Anker-Filterung, `has_any_anchor == False`-Guard gegen blindes Schlucken von `M == N`-Folgezeilen, Ein-Anker-Schutz in `newlines_first` gegen `102a;Müller;Neukunde`, `starts_with`-Anker mit Mehrfach-Präfixen & Regex-Metazeichen `\D`/`.*`/`[a-z]`/`(foo)`, Datums-Autorecognizer mit 100 %-Match + Mehrdeutigkeits-Hinweis + Ausschluss von `20261223`, `allow_empty`-Stichproben-Hinweis & Kontext-Hinweis auf `newlines_first`, Rohtext-Inspektor mit Byte-Offset-`seek()` bei mehrzeiligen gequoteten Zellen + 64-KB-Cap + `errors="replace"` + `CancelToken`, maschinenlesbare Fehlercodes + optionale Hilfsspalten `_source_line`/`_repair_status` an Position 0/1 inkl. Kollisionsschutz & Positionsstabilität bei `M > N`-Überhang und `M < N`-Kurzschluss)*, `tests/test_dates.py`, `tests/test_i18n.py`
* **Abschluss-Check (am Ende von Phase 52):** `uv lock --check`, `uv run --extra dev ruff check .`, `uv run --extra dev mypy`, volle Suite `uv run --extra dev pytest`, danach Status von Phase 52 (und Teilpaketen 52a–52g) auf `abgeschlossen` setzen.





### Phase 53 (Speicher-Robustheit bei Riesen-Zeilen/-Zellen: Erst messen, dann entscheiden)

> **Status:** `abgeschlossen` *(Teilpakete: 53a `abgeschlossen` · 53b `abgeschlossen` · 53c `abgeschlossen` · 53d `abgeschlossen`)*
> **Hintergrund:** Das RAM-Budget (`compute_cache_budget_bytes()`) ist ein **Cache-/Write-Back-Budget des `TempStore`**, keine harte Prozess-RSS-Grenze. Ist ein einzelner 65.536-Zeilen-Batch größer als das Budget, schreibt `ManagedIpcWriter.write_batch()` ihn korrekt per `_switch_to_disk_spill()` auf die Disk, und `get_columns_batch()` cached ihn nicht (`fits_budget`). Der Batch muss aber beim Parsen, Schreiben und Lesen trotzdem **vollständig (teils mehrfach) im RAM** liegen. Die UI reicht die volle Zelle über `PageCache` → `data(DisplayRole)` an Qt durch (nur der Editor ist ab `MAX_EDITOR_TEXT_LENGTH = 2_000_000` geschützt). Das tatsächliche Verhalten (Peak-RSS-Faktor, Fehlerart, UI-Blockade) ist bisher **nicht gemessen**.
> **Relevante Dateien:**
> * **53a (Messung):** `tools/generate_torture_csv.py` (Referenz für Generator-Stil), `tools/benchmark_suite.py` (`PeakRssSampler`), `tests/test_memory_and_scale.py` (Referenz für RSS-Messung), `src/csv_editor/engine/temp_store.py` (`compute_cache_budget_bytes` L116–156, `ManagedIpcWriter.write_batch` L559–590, `_try_reserve_writer_bytes` L1260–1278, Block-Cache in `get_columns_batch` L1649–1671), `src/csv_editor/engine/importer.py` (`csv.field_size_limit` L62, `_FAST_IMPORT_FIRST_ROW_MAX_BYTES` L671, `open_raw_csv_rows` / `import_row_iterator_to_ipc` ab L2305), `src/csv_editor/ui/table_model.py` (`data()` ab L1050), `src/csv_editor/ui/table_view.py` (L201–240), `src/csv_editor/ui/_text_safety.py`, `src/csv_editor/ui/workers.py` (Fehlerweitergabe L72, L268).
> * **53b (Entscheidung):** nur `IMPLEMENTATION_PLAN.md` (Messergebnisse + gewählte Optionen eintragen).
> * **53c (Umsetzung):** siehe Relevante Dateien unter Aufgabe 3 (`53c`).
> * **53d (Post-Audit-Bugfixes):** `src/csv_editor/engine/importer.py`, `src/csv_editor/engine/sniffer.py`, `src/csv_editor/engine/_giant_cell_guards.py`, `src/csv_editor/engine/temp_store.py`, `src/csv_editor/engine/_lifecycle.py`, `src/csv_editor/engine/jagged_repair.py`, `src/csv_editor/ui/table_model.py`, `src/csv_editor/ui/table_view.py`, `src/csv_editor/ui/main_window.py`, `src/csv_editor/ui/dialogs/jagged_repair_dialog.py`, `tests/test_phase53c_giant_cell_protection.py`, `tests/test_phase53_giant_row_memory.py`.

* **Aufgaben:**
  1. **53a – Test-Datei-Generator & Charakterisierungs-Messung (keine Produktivcode-Änderung):**
     * *Generator `tools/generate_giant_cell_csv.py` (neu):* Schreibt streamend (in z. B. 1-MB-Chunks, **niemals** die Riesenzelle als einen Python-String im RAM) eine CSV mit normalen Zeilen plus konfigurierbarer Riesenzelle. Parameter: Zellgröße in MB, Position (Header-Zeile, Batch 0, Batch 1+ ab Zeile `> 65_536`), gequotet/ungequotet, mit/ohne eingebettete Zeilenumbrüche, „eine Riesenzelle“ vs. „viele mittelgroße Zellen in einer Zeile“ (breite Zeile), Gesamtzeilenzahl.
     * *Messtest `tests/test_phase53_giant_row_memory.py` (neu):* Charakterisierungstest mit `PeakRssSampler` (kontinuierlicher Peak-RSS, 25 ms), Größe per Env `GIANT_CELL_MB` (Default klein, z. B. `64`, damit die normale Suite schnell bleibt; große Läufe z. B. `512` / `2048` nur opt-in). Szenarien je Profil `"eco"` und `"auto"`:
       * Import über Gang 1 (Polars-Fast-Path) und Gang 2 (`csv.reader`-Pfad, über ein vorhandenes Routing-Merkmal erzwungen).
       * `fetch_page()` für die Seite mit der Riesenzelle sowie wiederholtes Lesen (prüfen: Block landet **nicht** im LRU-Cache, Disk-Reads steigen).
       * Sortierung auf der Riesenzellen-Spalte und CSV-Export (atomar, Inhalt byte-identisch).
       * Pro Szenario protokollieren: Peak-RSS, Peak-RSS ÷ Zellgröße (Kopie-Faktor), Laufzeit, `TempStore`-Status (gespillte Dateien, `disk_cache_bytes`), Erfolg bzw. **Fehlertyp** (`MemoryError` / `ArrowMemoryError` / `csv.Error` / Prozessabbruch).
     * *UI-Messung (pytest-qt, offscreen):* Main-Thread-Blockadezeit für `data(DisplayRole)` plus einen Repaint der Seite mit der Riesenzelle sowie für Formelleiste und `Ctrl+C`.
     * *Extremfall (nur opt-in, Env `GIANT_CELL_EXTREME=1`):* Zelle `> 2^31` Zeichen über Gang 2. Dokumentieren, wie `csv.Error: field larger than field limit` beim Nutzer ankommt (Fehlerdialog vs. Absturz). Polars-/Rust-Allokationsfehler als möglicher, nicht abfangbarer Prozessabbruch werden über einen Subprozess-Lauf (Exit-Code) erfasst.
     * *Ergebnis:* Messergebnis-Tabelle (Szenario × Profil × Zellgröße → Peak-RSS, Faktor, Fehlertyp, UI-Blockade) unter 53b in diesem Plan eintragen.
  2. **53b – Entscheidung durch den Nutzer (alle Optionen bleiben bis dahin offen):**
     * Messergebnisse eintragen und dem Nutzer die folgenden, **unabhängig voneinander wählbaren** Optionen mit gemessenem Nutzen und Aufwand vorlegen. Erst nach expliziter Auswahl wird 53c konkretisiert:
       * **Option A – Anzeige kürzen an der Engine/UI-Grenze:** `fetch_page()` liefert für überlange Strings (z. B. `> 32_768` Zeichen) nur ein Präfix plus „…“-Marker. Den Vollwert für Editor, Formelleiste und `Ctrl+C` asynchron (Worker + `CancelToken`) nachladen. Schützt Main-Thread und `PageCache`, nicht den Import-Peak.
       * **Option B – Byte-adaptive Batch-Grenze:** Ein Batch schließt vorzeitig, sobald seine Bytes einen Anteil des Budgets (z. B. ¼) überschreiten. ⚠️ Kollidiert mit dem Architektur-Gesetz der festen `65_536`-Zeilen-Blöcke (Zeilen→Batch-Arithmetik in Overlay, RowIndex, Export) und bräuchte eine ausdrückliche Regeländerung in `AGENTS.md`; höchster Aufwand und höchstes Risiko.
       * **Option C – Riesenzellen-Diagnose beim Import:** Zellen über einem Schwellwert zählen und als Import-Hinweis melden (neues optionales Feld mit Default in `ImportDiagnostics`, i18n DE/EN). Reine Transparenz, keine Datenänderung.
       * **Option D – Pre-Flight-RAM-Check:** Vor Import, Sort und Export den Peak-Bedarf aus der größten Zeile/Zelle (z. B. aus dem 53a-Kopie-Faktor) gegen `psutil.virtual_memory().available` abschätzen und mit klarer Meldung abbrechen bzw. warnen statt OOM-Killer, Swap-Thrashing oder Rust-Abort zu riskieren.
       * **Option E – Konfigurierbares Zellgrößen-Limit (nur opt-in):** Überlange Zellen beim Import ablehnen oder (mit ausdrücklicher Nutzerbestätigung) kürzen. Bedeutet bewussten Datenverlust und ist daher niemals Default.
       * **Option F – Nur dokumentieren:** Falls 53a zeigt, dass realistische Größen (z. B. bis 100 MB pro Zelle) unkritisch sind: Grenzen in README/Hilfe dokumentieren, den 53a-Test als Regressionstest behalten und keine Codeänderung vornehmen.
     * Gewählte Optionen samt Begründung hier eintragen. Nicht gewählte Optionen als „verworfen“ oder „Backlog“ markieren.

     * **Messergebnisse aus 53a (Windows 11, 16,9 GB RAM, Python 3.11.9, PySide6 6.12.0, `PeakRssSampler` 25 ms):**

       *Engine-Pipeline (Generator, Import, `fetch_page`, Export, Sort) – 64 MiB & 256 MiB Riesenzelle:*

       | Szenario | Profil | Zellgröße | Backend (Gang 1 → effektiv) | Import Peak-RSS (Delta / Faktor) | Import-Zeit | Export Peak-RSS (Delta) | Sort Peak-RSS (Delta) | TempStore-Status | Ergebnis / Fehlertyp |
       |---|---|---:|---|---|---:|---:|---:|---|---|
       | Generator (streamend, 1-MiB-Chunks) | — | 64 MiB | — | 142,8 MiB (+2,1 MiB / 0,03×) | 0,21 s | — | — | — | OK (O(1) RAM) |
       | Batch 0, Gang 1 | `eco` | 64 MiB | `pyarrow` → Fallback Gang 2 (`> 2 MiB block_size`) | 526,5 MiB (+385,7 MiB / 6,03×) | 3,04 s | 488,1 MiB (+275,9 MiB) | 520,6 MiB (+160,7 MiB) | 1 Spilled, `disk_cache` 64 MiB (`<= 128 MiB` Budget) | OK, Export byte-identisch |
       | Batch 0, Gang 1 | `auto` | 64 MiB | `polars` | 651,4 MiB (+322,6 MiB / 5,04×) | 1,49 s | 722,4 MiB (+162,9 MiB) | 658,3 MiB (+0,0 MiB) | 0 Spilled, 1 In-Memory (`0` Disk-Writes) | OK, Export byte-identisch |
       | Batch 0, Gang 2 (`encoding="ascii"`) | `eco` | 64 MiB | `None` (`csv.reader`) | 689,5 MiB (+385,2 MiB / 6,02×) | 3,31 s | 504,8 MiB (+134,9 MiB) | 446,8 MiB (+70,3 MiB) | 1 Spilled, `disk_cache` 64 MiB | OK, Export byte-identisch |
       | Batch 0, Gang 2 (`encoding="ascii"`) | `auto` | 64 MiB | `None` (`csv.reader`) | 374,4 MiB (+119,9 MiB / 1,87×) | 3,49 s | 444,4 MiB (+202,0 MiB) | 444,3 MiB (+64,0 MiB) | 0 Spilled, 1 In-Memory | OK, Export byte-identisch |
       | Oversized LRU-Bypass (`Budget 32 MiB`) | `eco` | 64 MiB | `None` (`csv.reader`) | — | — | — | — | 1 Spilled, `disk_cache_bytes=0`, `disk_reads=[1, 2, 3]` | OK (kein LRU-Caching) |
       | Batch 0, Gang 1 | `eco` | 256 MiB | `pyarrow` → Fallback Gang 2 | 918,2 MiB (+777,8 MiB / 3,04×) | 11,42 s | 1 188,6 MiB (+1 044,6 MiB) | 1 342,7 MiB (+667,0 MiB) | 1 Spilled, `disk_cache_bytes=0`, `disk_reads` 1→2→3→4, LZ4 1,06 MiB | OK, Export byte-identisch |
       | Batch 0, Gang 1 | `auto` | 256 MiB | `polars` | 1 713,9 MiB (+1 139,5 MiB / 4,45×) | 2,84 s | 1 713,9 MiB (+0,0 MiB) | 957,3 MiB (+0,0 MiB) | 0 Spilled, 1 In-Memory | OK, Export byte-identisch |
       | Batch 0, Gang 2 | `eco` | 256 MiB | `None` (`csv.reader`) | 1 712,4 MiB (+1 021,0 MiB / 3,99×) | 8,04 s | 1 210,8 MiB (+1 034,3 MiB) | 1 456,5 MiB (+758,8 MiB) | 1 Spilled, `disk_cache_bytes=0`, `disk_reads` 1→2→3→4 | OK, Export byte-identisch |
       | Batch 0, Gang 2 | `auto` | 256 MiB | `None` (`csv.reader`) | 2 222,9 MiB (+1 535,3 MiB / 6,00×) | 10,77 s | 1 213,0 MiB (+266,5 MiB) | 956,9 MiB (+0,0 MiB) | 0 Spilled, 1 In-Memory | OK, Export byte-identisch |
       | Variante: Header-Zeile | `auto` | 64 MiB | `polars` → Fallback Gang 2 (`> 4 MiB` Header) | 686,7 MiB (+374,1 MiB / 5,85×) | 4,41 s | 750,7 MiB (+384,1 MiB / 6,00×) | — | 0 Spilled, 1 In-Memory | OK, Export byte-identisch |
       | Variante: Batch 1+ (Zeile `65_540`) | `auto` | 64 MiB | `polars` | 633,1 MiB (+456,0 MiB / 7,13×) | 0,90 s | 697,0 MiB (+0,0 MiB) | — | 0 Spilled, 1 In-Memory | OK, Export byte-identisch |
       | Variante: Gequotet + `\n` alle 4 KiB | `auto` | 64 MiB | `polars` | 609,6 MiB (+203,1 MiB / 3,17×) | 0,74 s | 673,5 MiB (+0,0 MiB) | — | 0 Spilled, 1 In-Memory | OK, Export byte-identisch |
       | Variante: Breite Zeile (64 Spalten × 1 MiB) | `auto` | 64 MiB | `polars` | 457,1 MiB (+61,0 MiB / 0,95×) | 1,07 s | 458,2 MiB (+0,0 MiB) | — | 0 Spilled, 5 In-Memory (Spaltengruppen) | OK, Export byte-identisch |

       *Extremfall `> 2^31` Bytes (`2_147_484_672` B = 2 048 MiB, isolierter Subprozess):*

       | Szenario | Profil | Zellgröße | Subprozess Peak-RSS (Faktor) | Laufzeit | Exit-Code | Ergebnis / Fehlertyp |
       |---|---|---:|---:|---:|---:|---|
       | Extremfall Gang 2 (`csv.reader`) | `eco` | 2 048 MiB | **8 128,1 MiB (3,97×)** | 72,6 s | `0` | `csv.Error: field larger than field limit (2147483647)` → `TaskWorker.signals.failed` (Fehlerdialog, kein Absturz); Python `_csv` allokiert jedoch bis zu 4 B/Zeichen (`Py_UCS4`, ~8 GiB) vor Abbruch! |
       | Extremfall Gang 1 (`auto`) | `auto` | 2 048 MiB | **8 073,8 MiB (3,94×)** | 57,8 s | `0` | Datei `> avail * 0.45` → `pyarrow` → Fallback Gang 2 → `csv.Error` (kein Rust-Abort auf 16-GB-Maschine; bei viel freiem RAM `avail >= ~4,6 GB` würde Polars gewählt) |

       *UI-Main-Thread-Blockade (pytest-qt, `QT_QPA_PLATFORM=offscreen`):*

       | Zellgröße | `data(DisplayRole)` | `show` / initialer Paint | `viewport().repaint()` | Formelleiste + `setCurrentIndex` | `Ctrl+C` (synchron, 1 Zelle) | Beobachtung |
       |---:|---:|---:|---:|---:|---:|---|
       | **0,1 MiB** | 0,02 ms | 174 ms | 135 ms | 205 ms | 5,8 ms | Schon 100 KiB drücken Repaint unter 8 FPS |
       | **0,5 MiB** | 0,02 ms | 744 ms | 843 ms | 1 040 ms | 25,6 ms | > 1 s Freeze pro Klick |
       | **1,0 MiB** | 0,02–0,04 ms | 1 370 ms | 1 131–1 525 ms | 2 401–2 428 ms | 46–65 ms | Deutlicher UI-Freeze (~1,5 s pro Repaint) |
       | **2,0 MiB** | 0,02 ms | 2 521 ms | 2 322 ms | 3 115 ms | 84,7 ms | ~2,3–3,1 s Freeze pro Interaktion |
       | **4,0 MiB** | 0,03 ms | 6 342 ms | 6 337 ms | 7 722 ms | 171,6 ms | ~6–8 s Freeze pro Repaint/Klick (`QLineEdit` auf `MAX_EDITOR_TEXT_LENGTH = 2_000_000` gekappt) |
       | **64,0 MiB** | ~0,03 ms | **> 186 000 ms (Freeze)** | *(~1,5 s/MiB ≈ ~100 s/Frame)* | *(+ 2M-Cap + Table-Repaint)* | *(synchron ~2,7 s)* | **Unbenutzbarer UI-Totalfreeze (> 3 min)**, weil `QStyledItemDelegate` den vollen String im Main-Thread per HarfBuzz/QTextLayout shapt & elidiert! |

     * **Ergänzende 53b-Messungen (Polars-OOM-Verhalten & PyArrow vs. Polars Durchsatz, Windows 11, 15,7 GiB RAM, isolierte Kindprozesse):**

       *Polars vs. PyArrow bei nicht geschlossenem `"` ab Zeile 100 000 & hartem Windows-Job-Object-RAM-Limit:*

       | Testfall | Datei / Szenario | OS-RAM-Cap | Exit-Code | Peak-RSS (Faktor) | Dauer | Ergebnis |
       |---|---|---:|---|---:|---:|---|
       | Raw `pl.scan_csv` | `256 MiB`, offenes `"` ab Z. 100k | kein Cap | `0` | **3 305 MiB (12,9×)** | 2,56 s | `ComputeError` nach 3,3-GiB-Spike |
       | `_try_polars_fast_import` (`polars`) | `256 MiB`, offenes `"` ab Z. 100k | kein Cap | `0` | **3 313 MiB (12,9×)** | 2,06 s | Fallback `None` → Gang 2 nach 3,3-GiB-Spike |
       | `_try_polars_fast_import` (`pyarrow`) | `256 MiB`, offenes `"` ab Z. 100k | kein Cap | `0` | **179 MiB (0,7×)** | 0,75 s | Sauberer Fallback `None` → Gang 2 (18,5× weniger RAM) |
       | Raw `pl.scan_csv` (`POLARS_OOC_MEMORY_BUDGET_MB=64`) | `512 MiB`, offenes `"` ab Z. 100k | kein Cap | `0` | **5 601 MiB (10,9×)** | 19,43 s | `ComputeError` (OOC-Budget beim CSV-Quote-Parsen ignoriert) |
       | `_try_polars_fast_import` (`polars`) | `512 MiB`, offenes `"` ab Z. 100k | kein Cap | `0` | **5 418 MiB (10,6×)** | 16,86 s | Fallback `None` → Gang 2 nach 5,4-GiB-Spike |
       | Raw `pl.scan_csv` | `512 MiB`, offenes `"` ab Z. 100k | **384 MiB** | **`0xC0000409`** | **434 MiB** | 13,10 s | **Harter, nicht abfangbarer Rust-Abort** (`memory allocation of 33554432 bytes failed`) |

       *Saubere Groß-CSVs – Polars Multi-Core vs. PyArrow C++ Streaming (8 Spalten, aufgewärmter OS-Cache):*

       | Datei (Zeilen) | Modus | `all_as_text` | Polars Zeit (MiB/s) | PyArrow Zeit (MiB/s) | Faktor | Polars Peak-RSS | PyArrow Peak-RSS |
       |---|---|---|---:|---:|---:|---:|---:|
       | `182 MiB` (3M) | `auto` | `False` | **4,87 s** (37,4) | 13,14 s (13,8) | **2,70×** | 680 MiB | 530 MiB |
       | `182 MiB` (3M) | `auto` | `True` | **7,41 s** (24,5) | 9,58 s (19,0) | **1,29×** | 711 MiB | 469 MiB |
       | `426 MiB` (7M) | `auto` | `False` | **10,45 s** (40,8) | 33,49 s (12,7) | **3,20×** | 1 297 MiB | 1 009 MiB |
       | `426 MiB` (7M) | `auto` | `True` | **13,97 s** (30,5) | 21,78 s (19,5) | **1,56×** | 1 417 MiB | 966 MiB |
       | `426 MiB` (7M) | `eco` | `False` | 9,51 s (44,8) | 24,96 s (17,1) | 2,62× | 1 002 MiB | **411 MiB** |
       | `918 MiB` (15M) | `auto` | `False` | **5,91 s** (155,4) | 45,42 s (20,2) | **7,68×** | 2 369 MiB | 1 976 MiB |
       | `918 MiB` (15M) | `auto` | `True` | **32,42 s** (28,3) | 48,04 s (19,1) | **1,48×** | 2 793 MiB | 1 903 MiB |
       | `918 MiB` (15M) | `eco` | `False` | 17,84 s (51,5) | 58,42 s (15,7) | 3,27× | 1 670 MiB | **401 MiB** |

     * **Entscheidung des Nutzers (53b – abgeschlossen):**
       * **Option A (`gewählt`):** Tabellen-Vorschau an der Engine/UI-Grenze auf `DISPLAY_TRUNCATION_CHARS = 4_096` Zeichen + `…` (ohne extra Async-Hinweis in der UI, wie LibreOffice Calc). Inline-Editor & Formelleiste bis `MAX_EDITOR_TEXT_LENGTH = 65_536` Zeichen (Vollwert asynchron nachladen; darüber Read-Only-Vorschau). `Ctrl+C` bei überlangen Zellen asynchron im Hintergrund mit verlustfreiem Vollwert.
       * **Option B (`verworfen`):** Kollidiert mit festen `65_536`-Zeilen-Blöcken, höchstes Risiko/Aufwand, löst Einzelzellen `> Budget` nicht.
       * **Option C (`gewählt`):** Diagnose-Schwelle **`OVERSIZED_CELL_DIAGNOSTIC_CHARS = 65_535` Zeichen** (LibreOffice-Calc-Grenze, deckt sich mit dem 64-KiB-Editor-Limit) + `oversized_cell_count`, `max_cell_chars`, `max_row_bytes`, `truncated_cell_count` in `ImportDiagnostics`.
       * **Option D (`gewählt`):** Profil-bewusster Schutz ohne Polars-Geschwindigkeitsverlust:
         1. **`eco`:** bleibt auf PyArrow (`block_size = 2 MiB`) + Gang-2-Streaming-Byte-Wächter; Datei bleibt immer öffenbar (ggf. mit Reparatur / Abschneiden).
         2. **`auto`/`turbo`:** behält vollen Polars-Turbo bis zur konservativen Headroom-Grenze (`max(16 MiB, headroom * 0,30)` typisiert bzw. `max(16 MiB, headroom * 0,22)` bei `all_as_text=True`, ausgerichtet am gemessenen 2,6×–3,0× Polars-Peak; darüber automatischer Wechsel auf PyArrow C++ Streaming); für große Dateien (`total_bytes > headroom / 12`) läuft vor Polars zusätzlich ein schneller 4-MiB-C-Byte-Paritäts-Vorabcheck (`bytes.count(quote_byte)` mit `< 4 MiB` RAM, 0 % Fehlalarme gegen Polars RFC-4180), der bei `odd_quote_count` oder `> 4 MiB` offenem Quote/Zeilenumbruch-freiem Block sofort auf Gang 2 umschaltet (verhindert den 10–13× Polars-Spike & `0xC0000409` Rust-Abort).
         3. **Gang-2-Streaming-Byte-Wächter:** stoppt überlange Einzeldatensätze (`pending_record_chars > headroom / 6,5`, gedeckelt `< 1,5 GiB`) per `RowMemoryLimitError` *vor* dem 8-GiB-`Py_UCS4`-Spike.
         4. **Sort & Export Pre-Flight (0 ms):** prüft `max_batch_bytes` aus `TempStore` gegen `headroom` (`3,5×` Sort / `4,5×` Export) und meldet sauber `InsufficientMemoryError`.
       * **Option E (`gewählt`):** Standard-Import bleibt 100 % verlustfrei (`CsvImportConfig.max_cell_chars = None`). Bei Zellen `> 65_535` Zeichen (oder Abbruch durch `RowMemoryLimitError` / `csv.Error`) zeigt die UI eine lokalisierte Warnung mit Wahl: **Unverändert behalten** / **Reparatur öffnen** / **Auf Limit abschneiden** (`CsvEngine.truncate_oversized_cells()` mit Undo bzw. Re-Import mit `max_cell_chars`).
       * **Option F (`verworfen`):** Nutzer wünscht aktive technische Schutzmaßnahmen.
  3. **53c – Umsetzung der gewählten Optionen A, C, D, E:**
     * **Relevante Dateien (53c):** `src/csv_editor/engine/types.py`, `src/csv_editor/engine/_giant_cell_guards.py` *(neu)*, `src/csv_editor/engine/temp_store.py`, `src/csv_editor/engine/importer.py`, `src/csv_editor/engine/_arrow_utils.py`, `src/csv_editor/engine/_lifecycle.py`, `src/csv_editor/engine/csv_engine.py`, `src/csv_editor/ui/_text_safety.py`, `src/csv_editor/ui/workers.py`, `src/csv_editor/ui/table_model.py`, `src/csv_editor/ui/table_view.py`, `src/csv_editor/ui/formula_bar.py`, `src/csv_editor/ui/main_window.py`, `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`, `tests/test_phase53_giant_row_memory.py`, `tests/test_phase53c_giant_cell_protection.py` *(neu)*.
     * **Aufgaben (53c):**
       1. *Engine-Verträge & Guard-Modul:* Konstanten `DISPLAY_TRUNCATION_CHARS = 4_096`, `OVERSIZED_CELL_DIAGNOSTIC_CHARS = 65_535`, Fehlerklassen `RowMemoryLimitError` & `InsufficientMemoryError`, neue optionale Felder in `CsvImportConfig` (`max_cell_chars: int | None = None`) und `ImportDiagnostics` (`oversized_cell_count`, `max_cell_chars`, `max_row_bytes`, `truncated_cell_count`) sowie fokussiertes Modul `src/csv_editor/engine/_giant_cell_guards.py` (C-Byte-Paritäts-Vorabcheck, Gang-2-Limit, Sort/Export-Pre-Flight, SIMD-Batch-Statistik & vektorisierte Bulk-Kürzung).
       2. *`TempStore` + `importer.py` + `_lifecycle.py` + `csv_engine.py`:* `max_batch_bytes`-Tracking in `TempStore`, C-Byte-Paritäts-Vorabcheck vor Polars (`total_bytes > headroom / 12`), Gang-2-Streaming-Byte-Wächter, `ImportDiagnostics`-Erfassung & `max_cell_chars`-Opt-in in Gang 1 + Gang 2, Sort/Export-Pre-Flight, `CsvEngine.get_cell_value()`, `CsvEngine.truncate_oversized_cells()` (mit Undo) sowie optionaler Parameter `max_display_chars` + `truncated_out` in `fetch_page*`.
       3. *UI (Option A + E) & i18n:* `MAX_EDITOR_TEXT_LENGTH = 65_536`, gekürzte `4_096`-Zeichen-Anzeige + `…` im `PageCache`/`_PageFetchRunnable` (ohne Extra-Async-Hinweis), asynchrones Vollwert-Nachladen für Formelleiste, Inline-Editor und `Ctrl+C`, Warndialog nach Import bei `oversized_cell_count > 0` bzw. Fehler-Recovery bei `RowMemoryLimitError` / `csv.Error` (*Unverändert behalten* / *Reparatur öffnen* / *Auf Limit abschneiden*), 1:1 synchronisierte Keys in `de.json` und `en.json`.
  4. **53d – Post-Diff-Audit-Bugfix-Paket (`Status: abgeschlossen`):**
     * **Relevante Dateien (53d):** `src/csv_editor/engine/importer.py`, `src/csv_editor/engine/sniffer.py`, `src/csv_editor/engine/_giant_cell_guards.py`, `src/csv_editor/engine/temp_store.py`, `src/csv_editor/engine/_lifecycle.py`, `src/csv_editor/engine/jagged_repair.py`, `src/csv_editor/ui/table_model.py`, `src/csv_editor/ui/table_view.py`, `src/csv_editor/ui/main_window.py`, `src/csv_editor/ui/dialogs/jagged_repair_dialog.py`, `tests/test_phase53c_giant_cell_protection.py`, `tests/test_phase53_giant_row_memory.py`.
     * **Aufgaben (53d):**
       1. *Critical – Stiller Datenverlust bei `"="`-Textzellen `> 4.096` Zeichen:* In `VirtualCsvTableModel` eine explizite `has_formula_at(row, col)`-Prüfung (gegen `_known_formulas` / `_page_formulas`) ergänzen und in `MainWindow._on_current_cell_changed` sowie `_SpreadsheetItemDelegate.setEditorData` statt `not text.startswith("=")` verwenden, damit normale lange Textzellen mit führendem `"="` (z. B. `"==== BEGIN ..."`) stets asynchron vollständig geladen werden statt editierbar auf der `4.096`-Zeichen-`…`-Vorschau zu öffnen.
       2. *High – Recovery-Pfad „Mit Abschneiden neu importieren…“ wirksam machen:* Bei gesetztem `CsvImportConfig.max_cell_chars` bereits im Gang-2-Streaming-Reader (auf Stream-/Feld-Ebene vor `csv.reader`/Puffer-Überlauf) jedes Feld nach `max_cell_chars` Zeichen verwerfen/abschneiden, damit Re-Import nach `RowMemoryLimitError` oder `csv.Error: field larger than field limit` nicht erneut an derselben Stelle abbricht.
       3. *High – Crash-Schutz bei Recovery → „Reparatur öffnen…“:* In `jagged_repair.read_csv_preview_headers()` (bzw. beim Öffnen von `JaggedRepairDialog`) `RowMemoryLimitError` und `csv.Error` abfangen und per bounded Fallback (z. B. `quote_char=None` + Zeilenlängen-Cap) öffnen, statt auf dem Main-Thread abzustürzen, wenn der Fehler in der Header-Zeile oder Zeile 1 liegt.
       4. *High – Gang-2-Streaming-Byte-Wächter vervollständigen:*
          * In `_iter_sanitized_lines()` `text_stream.readline(remaining + 1)` statt unbegrenztem `for line in text_stream:` verwenden, damit eine einzelne `\n`-freie Riesen-Zeile **vor** voller RAM-Allokation abgebrochen wird.
          * Im `if _gang2_needs_explicit_eol(...)`-Zweig von `open_raw_csv_rows()` das `record_char_limit` analog durchsetzen (für `\r`-CSVs und strikte `\n`/`\r\n`-Dateien).
       5. *High – UI-Race-Conditions & Shutdown beim asynchronen `CellValueFetchRunnable`:*
          * In `MainWindow._on_formula_bar_full_value_loaded` den invertierten Guard `if cur.isValid() and ...` zu `if not cur.isValid() or ...` korrigieren und zusätzlich `self._table_view.is_header_focused()` abweisen.
          * In `_on_header_cell_changed()` und im `else`-Zweig von `_sync_formula_bar_from_current_cell()` `self._cancel_formula_bar_fetch()` aufrufen.
          * Snapshot-/Generation-Prüfung (`snapshot` / `overlay_version` / `_ui_doc_generation`) in `_on_formula_bar_full_value_loaded` und `_on_editor_full_value_loaded` (plus Read-Only-Prüfung im Delegate) ergänzen.
          * In `MainWindow._shutdown_background_work()` sowohl `self._cancel_formula_bar_fetch()` als auch `self._table_view._delegate._cancel_editor_fetch()` aufrufen.
       6. *Medium – Export-/Multi-Sort-Pre-Flight & Recalc-Cache-Kürzung:*
          * In `TempStore` eine Summen-Abfrage (`sum_max_batch_bytes_for_paths`) über eindeutige IPC-Dateien ergänzen und im Export- sowie Multi-Column-Sort-Pre-Flight statt `max()` nutzen, damit breite Tabellen mit vielen Spaltengruppen/Overhangs nicht unterschätzt werden.
          * In `VirtualCsvTableModel._apply_recalc_updates_to_cache()` dieselbe `DISPLAY_TRUNCATION_CHARS`-Kürzung + `_page_truncated`-Pflege anwenden (gemeinsamer Helper mit `setData()` / `_commit_phantom_edit()`).
       7. *Medium – UTF-8-Zeichenstatistik, `truncate_oversized_cells()` & Dialog-Kaskade:*
          * Duplizierte Statistik-/Truncation-Blöcke in `importer.py` über `_giant_cell_guards` konsolidieren; `max_cell_chars` sauber in Unicode-Zeichen (nicht Bytes) und ohne Multibyte-Unterschätzung bestimmen; Overhang-Spalten bei `max_row_bytes` mit der Basiszeile zusammenführen.
          * In `truncate_oversized_cells()` abhängige Zellformeln invalidieren/recalculieren, gelöschte physische Zeilen (`base_row_ids_path`) nicht in `total_truncated` mitzählen und Spalten nicht unnötig neu schreiben, wenn alle übergroßen Base-Zellen bereits im Overlay durch kurze Werte überschrieben sind.
          * `_show_oversized_cells_warning()` zurückgeben lassen, ob eine Folgeaktion (*Reparatur* / *Abschneiden*) gestartet wurde, und `_show_jagged_rows_warning()` in diesem Fall überspringen.
       8. *Low – UX, Fehler-Feedback & Test-Härtung:*
          * Async-`Ctrl+C`-Auslöser in `table_view.py` nicht dauerhaft an `last_import_diagnostics.max_cell_chars` binden (veraltet nach `truncate_oversized_cells()` und löst unnötig Progress-Dialog bei 1-Zellen-Kopie aus).
          * `CellValueFetchSignals.failed` in `MainWindow` und `_SpreadsheetItemDelegate` loggen/melden; Direkt-Tippen (`AnyKeyPressed`) auf gekürzten Zellen bis `MAX_EDITOR_TEXT_LENGTH` sauber behandeln.
          * `test_giant_cell_pipeline_matrix` in `tests/test_phase53_giant_row_memory.py` an die dynamische `prescan_utf8_quote_safety`-Schwelle anpassen, damit der Test bei `GIANT_CELL_MB >= 256` bzw. knappem freiem RAM nicht fälschlich fehlschlägt.
       9. *OOM-Schutz – Konservative Polars-Headroom-Schwelle (`auto`/`turbo` → PyArrow):* `_choose_fast_import_backend()` in `importer.py` von `max(128 MiB, avail * 0.45)` auf `compute_polars_max_file_bytes()` (`max(16 MiB, headroom * 0.30)` typisiert bzw. `max(16 MiB, headroom * 0.22)` für `all_as_text=True`) schärfen, damit der gemessene ~2,6×–3,0× Polars-Peak bei knapperem RAM sicher auf PyArrow C++ Streaming ausweicht statt in einen Rust-OOM-Abort zu laufen.

* **Akzeptanzkriterien:**
  1. **53a:** Der Generator erzeugt Riesenzellen streamend, ohne selbst RAM in Zellgröße zu belegen. `tests/test_phase53_giant_row_memory.py` läuft mit Default-Größe grün in der normalen Suite (Charakterisierung: kein Crash, Export byte-identisch, Riesen-Block nicht im LRU-Cache). Opt-in-Läufe liefern eine vollständige Messergebnis-Tabelle inklusive Fehlertypen und UI-Blockadezeiten. Keine Änderung an Produktivcode unter `src/`.
  2. **53b:** Messergebnisse und Nutzerentscheidung sind in diesem Plan dokumentiert, jede Option A–F hat den Status „gewählt“, „verworfen“ oder „Backlog“.
  3. **53c:**
     * *Option A:* UI-Repaint auf einer 64-MiB-Riesenzelle blockiert den Main-Thread `< 100 ms` (statt `> 186 s` Freeze); `PageCache` hält nur das `4_096`-Zeichen-Präfix + `…` (ohne Extra-Async-Hinweis); Formelleiste & Inline-Editor laden Vollwerte bis `65_536` Zeichen asynchron nach (darüber Read-Only-Vorschau ohne Datenverlust); `Ctrl+C` kopiert den vollen, ungekürzten Wert asynchron.
     * *Option C:* `ImportDiagnostics` liefert `oversized_cell_count` (`> 65_535` Zeichen), `max_cell_chars`, `max_row_bytes` und `truncated_cell_count` konsistent in Gang 1 und Gang 2.
     * *Option D:* Der C-Byte-Paritäts-Vorabcheck fängt große defekte UTF-8-Dateien (`total_bytes > headroom / 12`) mit ungeraden Quotes / > 4 MiB offenem Quote vor Polars ab (`< 4 MiB` RAM, 0 % Fehlalarme bei gültigen RFC-4180-CSVs); der Gang-2-Streaming-Byte-Wächter bricht vor dem 8-GiB-`Py_UCS4`-Spike mit `RowMemoryLimitError` ab; Sort & Export führen den exakten `max_batch_bytes`-Pre-Flight-Check durch.
     * *Option E:* Standard-Import ist unverändert verlustfrei (`max_cell_chars=None`); `CsvImportConfig(max_cell_chars=...)` und `CsvEngine.truncate_oversized_cells(...)` (mit Undo) kürzen zuverlässig; der GUI-Dialog bietet *Unverändert behalten*, *Reparatur öffnen* und *Auf Limit abschneiden*.
     * *Architektur & Hygiene:* `engine/` bleibt `PySide6`-frei, `ui/` bleibt `pyarrow`-frei, `de.json`/`en.json` bleiben 1:1 synchron, `ruff`, `mypy` und die volle `pytest`-Suite laufen grün.
  4. **53d:**
     * *Datenintegrität:* Eine Textzelle `> 4.096` Zeichen beginnend mit `"="` (ohne aktive Formel) lädt im Inline-Editor und in der Formelleiste asynchron den Vollwert nach und wird niemals auf `4.096` Zeichen + `…` abgeschnitten.
     * *Recovery & Guards:* *„Mit Abschneiden neu importieren…“* importiert eine Datei nach `RowMemoryLimitError` / `csv.Error` erfolgreich mit gekürzten Zellen; *„Reparatur öffnen…“* stürzt auch bei Header-/Zeile-1-Quote-Fehlern nicht ab; Gang-2-Wächter greift vor Voll-Allokation bei `\n`-freien Riesen-Zeilen und im `explicit_eol`-Pfad; Export-/Multi-Sort-Pre-Flight summiert eindeutige IPC-Dateien.
     * *UI-Stabilität & Formeln:* Kein Überschreiben von Header-Fokus, leerer Selektion oder neuem Dokument durch späte `CellValueFetchRunnable`-Callbacks; `_shutdown_background_work()` bricht laufende Cell-Fetches ab; `_apply_recalc_updates_to_cache()` kürzt riesige Formel-Ergebnisse im `PageCache`; `truncate_oversized_cells()` aktualisiert abhängige Formeln und zählt keine gelöschten Zeilen mit; keine doppelte Warning-Kaskade nach Repair/Truncate.
     * *Diagnostik & Tests:* `max_cell_chars` misst exakt Unicode-Zeichen auch bei gemischtem UTF-8/Emoji; Polars-Routing schaltet bei `> max(16 MiB, headroom * 0.30)` (typisiert) bzw. `> max(16 MiB, headroom * 0.22)` (`all_as_text=True`) automatisch auf PyArrow C++ Streaming um; neue Regressionstests für alle Critical-/High-/Medium-Findings sind grün; `ruff`, `mypy` und die volle `pytest`-Suite laufen grün.

* **Ziel-Tests (während Entwicklung):**
  * **53a:** `tests/test_phase53_giant_row_memory.py`, `tests/test_memory_and_scale.py`, `tests/test_phase32_ooc_and_performance.py`, `tests/test_phase40a_storage_and_io.py`
  * **53c:** `tests/test_phase53c_giant_cell_protection.py` *(neu)*, `tests/test_phase53_giant_row_memory.py`, `tests/test_i18n.py`, `tests/test_memory_and_scale.py`, `tests/test_phase32_ooc_and_performance.py`, `tests/test_phase40a_storage_and_io.py` (und am Ende der Gesamtphase volle Suite `pytest`).
  * **53d:** `tests/test_phase53c_giant_cell_protection.py` *(um Regressionstests für alle 53d-Punkte erweitern)*, `tests/test_phase53_giant_row_memory.py`, `tests/test_jagged_repair.py`, `tests/test_phase50d_ui_and_header_safety.py`, `tests/test_phase52f_ui_and_dialogs.py`, `tests/test_i18n.py` (und am Ende der Gesamtphase volle Suite `pytest`, da Querschnitts-Kernmodule betroffen sind).
* **Abschluss-Check (am Ende von Phase 53):** `uv run --extra dev ruff check .`, `uv run --extra dev mypy`, volle Suite `uv run --extra dev pytest`, danach Status von Phase 53 (und Teilpaketen 53a–53d) auf `abgeschlossen` setzen.

---

### Phase 54 (Chirurgische Quote-Reparatur in Weg 2: `strict=True`-Streaming-Trigger, Span-Parser & `ignore_quotes`-Opt-in)

> **Status:** `abgeschlossen`
> **Voraussetzung:** Phase `52g` abgeschlossen.
> **Relevante Dateien:**
> * `src/csv_editor/engine/_jagged_quotes.py` *(neu: isoliertes internes Modul für `strict=True`-Streaming-Trigger, Eco-RAM-Guard, gemeinsamen Cold-Path-Span-Parser & Quote-Rekonstruktion; keine Änderungen an `types.py`, `csv_engine.py`, Gang 1 oder Standard-Gang-2)*
> * `src/csv_editor/engine/jagged_repair.py` *(Integration in `_stream_solve_rows`, `_solve_delimiter_excess`, `_try_lookahead_merge`, `load_raw_csv_preview_cache`, `_run_preview_from_stream`, `preview_jagged_repair`, `import_repaired_csv_to_ipc`)*
> * `src/csv_editor/engine/sniffer.py` *(Explicit-EOL-Parität: optionales `yield_raw` für `iter_csv_rows_explicit_eol`)*
> * `src/csv_editor/ui/dialogs/jagged_repair_dialog.py` *(Hinweis bei `unclosed_quote_detected`/`suspicious_multiline_count`, Opt-in-Option `ignore_quotes` inkl. Cache-Invalidierung)*
> * `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`
> * *Referenz-Testdatei:* `Testfiles/jagged_edge_quotes_odd_and_standards.csv` *(gitignored; Kernfälle `1–5`, `101–121`, `201–219` zusätzlich inline als Fixtures in `tests/test_jagged_repair.py` verankern)*

* **Aufgaben:**
  1. **Streaming-Trigger & O(1)-RAM-Reader (`src/csv_editor/engine/_jagged_quotes.py` & `sniffer.py`):**
     * **Einziger `csv.reader(..., strict=True)` statt Chunk-Splitting:** Äußere `while True: try: for row in r: ... except csv.Error:`-Schleife (erhält legale Multiline-Felder über beliebige Grenzen hinweg, praktisch 0 % Overhead auf sauberen Zeilen) + dünner Line-Recorder-Wrapper mit periodischem Puffer-Leeren (alle `4.096` Zeilen) und Endlosschleifen-Guard (`end_line == start_line` → `break`).
     * **Roh-Record-Verfügbarkeit für `csv.Error` UND `M != N`:** Da `strict=True` bei `"` direkt vor `\n` bzw. `,` (`209`, `215`) keine `csv.Error` wirft, extrahiert der Reader den Roh-Record sowohl im `except csv.Error:`-Pfad als auch bei `len(row) != expected_n`; auf sauberen `M == N`-Zeilen bleibt `raw_record = None` (0 Extra-Allokationen).
     * **Eco-RAM-Caps (5-GB-Schutz):** Hartes Raw-Record-Cap (`MAX_RAW_RECORD_BYTES = 256 * 1024`) für den Roh-Mitschnitt sowie Byte-Guard im Weg-2-Line-Recorder gegen ungeschlossene Quotes (`211`), damit CPython `csv.reader` im Eco-Profil nicht bis `csv.field_size_limit` (2 GB) puffert (setzt `unclosed_quote_detected = True`).
     * **Explicit-EOL-Parität:** `iter_csv_rows_explicit_eol()` in `sniffer.py` liefert im Weg-2-Pfad optional den Roh-Record mit, sodass `\r`-/Strict-EOL-Dateien denselben Cold-Path-Span-Parser nutzen.
  2. **Einheitlicher Cold-Path-Span-Parser (`parse_record_with_spans` in `_jagged_quotes.py`):**
     * Wird **nur** auf `csv.Error`- oder `M != N`-Records aufgerufen und liefert pro Feld `ParsedFieldSpan(parsed_value, raw_start, raw_end, was_quoted, end_was_quoted, quote_flag, trailing_ws)` mit `quote_flag ∈ {"OK", "TRAILING_WS", "UNESCAPED_QUOTE", "UNCLOSED_QUOTE"}`.
     * Durchläuft immer **alle** Felder des Records (nie nach dem ersten fehlerhaften Feld abbrechen → deckt Kombi-Zeilen wie `217`: `"Cat_Space" ,"Cafe "De Tuin" Amsterdam"` ab).
     * Behält bei `TRAILING_WS` (`207`: `"Mueller" ,70.00`) das nachfolgende Leerzeichen bei `trim_whitespace=False` für 100 % Gang-2-Parität.
  3. **Geschärfte Quote-Rekonstruktion (Fall 1, Fall 2 & Fall 3):**
     * **Gemeinsamer Helper `_try_strip_broken_outer_quotes(raw_slice, quote_char)`:**
       1. Hüll-Check: `raw_slice` muss mit `quote_char` beginnen **und** enden (sonst `ambiguous` → schützt `218`: `"Mueller" GmbH`).
       2. Erst genau **ein** äußeres `"..."`-Paar abstreifen (`inner = raw_slice[1:-1]`).
       3. Misch-Escaping-Check **nach** dem Strip: `f"{q}{q}" in inner` → `ambiguous` (`206`: `"Er sagte "Hallo""` bleibt Grün, `216`: `"24"" Monitor "spezial""` wird ehrlich Gelb).
       4. Backslash-Dialekt-Guard (`114`): `f"\\{q}" in inner` → `ambiguous` (legales RFC-4180 `118`: `"Pfad C:\Temp\""Test"""` landet gar nicht erst im Cold-Path, weil `strict=True` dort `OK` liefert).
       5. Inversions-/Unbalanciert-Schutz (`213`: `"Alpha" vs "Beta"`): schließendes `"` nach Buchstabe (nicht Ziffer wie `24"`) vor Whitespace gefolgt von öffnendem `"` → ehrlich `ambiguous` (Gelb) statt Falsch-Grün.
     * **Fall 1 & Fall 2 (`M == N` mit `quote_flag != "OK"`):**
       * Nur `TRAILING_WS` (`207`) → `clean` (Parität zu Gang 2).
       * Mind. ein Feld `UNESCAPED_QUOTE` (`205`, `206`, `217`) → alle fehlerhaften Felder prüfen; bei eindeutiger Reparatur + erfüllten Ankern als **`repaired`** (`error_code="repaired_unescaped_quote"`) ausgeben, bei Konflikt (`213`, `216`, `218`, `114`, `UNCLOSED_QUOTE`) ehrlich **`ambiguous`** (`error_code="ambiguous_quote"`).
     * **Fall 3 (`M != N`: Delimiter-Excess `201–204`, `214–215`, `219` & Lookahead-Merge `208–209`):**
       * `_solve_delimiter_excess` liefert die gewählte Freitext-Spanne `[start .. end]`; Nicht-Freitext-Nachbarspalten nutzen unverändert `parsed_value` (schützt `214`: `"Kategorie, legal"` & `"Hinweis mit Komma, legal gequotet"`).
       * Beim Lookahead-Merge (`208`, `209`, inkl. `excess == 0` bei `start in break_positions`!) Roh-Records mit `"\n"` verketten, Spans verschieben und am Umbruch verschmolzene Spans sauber zusammenführen (`was_quoted=left.was_quoted`, `end_was_quoted=right.end_was_quoted`).
       * **`219`-Schutz (`"Teil A","Teil B"` ohne Quote-Fehler):** Roh-Slice + äußeres Quote-Abstreifen **nur** verwenden, wenn mind. ein Feld in der Spanne `UNESCAPED_QUOTE` hat **oder** `spans[start].was_quoted` und `not spans[end].end_was_quoted` und `raw_slice.endswith(quote_char)` (`209`, `215`) – sonst reguläre `joiner`-Verknüpfung der geparsten Felder (`"Teil A,Teil B"`).
  4. **Integration in `RawCsvPreviewCache`, `_run_preview_from_stream` & `JaggedRepairDialog`:**
     * `RawCsvPreviewCache`: dünnes Sparse-Dict `raw_records[line_no] = (raw_record, had_quote_error)` **nur** für `csv.Error`- / `M != N`-Zeilen (0 Extra-Bytes für saubere Zeilen), `RawCsvStreamStats` im Cache-Scan aktivieren (`unclosed_quote_detected`, `suspicious_multiline_count`), `start_at_first_jagged` auch auf `had_quote_error` (`M == N`) anspringen lassen, `clean_samples` gegen `had_quote_error` absichern.
     * `_run_preview_from_stream`: Quote-Repair-Items (`repaired_unescaped_quote`, `ambiguous_quote`) in `is_structural` vor `anchor_items` priorisieren.
     * `JaggedRepairDialog` (Abschnitt C Stufe 1): bei `unclosed_quote_detected` oder `suspicious_multiline_count > 0` kompakten Hinweis + Opt-in-Option `ignore_quotes` (*„Anführungszeichen beim Reparieren ignorieren“*) in `JaggedRepairConfig`/Advanced Options bereitstellen; beim Umschalten zwingend `self._raw_cache = None` invalidieren (`cache_compatible` prüft `ignore_quotes`).
  * *Bewusst nicht im Scope / Backlog:* Backslash-Escaping (`114`), Änderungen an Gang 1 (Polars/PyArrow) oder Standard-Gang-2, globales `STOP_AT_CLOSING_QUOTE`, sowie Abschnitt C Stufe 2 (Streaming-Rewind für `211`/`212`).

* **Akzeptanzkriterien:**
  1. **Null Regression auf sauberen Fällen:** Alle regulären und RFC-4180-/LazyQuotes-Fälle (`1–5`, `101–113`, `115–121`, `210`, `207`) bleiben `clean` und byte-/zeichentreu unverändert (`120` behält Leerzeichen innerhalb Quotes, `121` behält `"""Hallo"""`, `118` behält `C:\Temp\"Test"`, `207` behält Gang-2-Parität).
  2. **Exakte texttreue Reparatur (`repaired`):** `201–206`, `208–209`, `214–215`, `217` werden mit exaktem Original-Quote-Text wiederhergestellt (`214` schützt legal gequotete Nachbarspalten, `217` kombiniert `TRAILING_WS` + `UNESCAPED_QUOTE`); `219` (`"Teil A","Teil B"`) wird regulär zu `Teil A,Teil B` ohne fälschlich erhaltene innere Quotes verbunden.
  3. **Ehrliches Gelb (`ambiguous`):** `213` (`"Alpha" vs "Beta"`), `216` (`"24"" Monitor "spezial""`), `218` (`"Mueller" GmbH`) und `114` (Backslash-`\"`) werden niemals still als `clean` oder falsch `repaired` markiert.
  4. **Cache-, Import- & Explicit-EOL-Parität:** `preview_jagged_repair(..., raw_cache=cache)` und `import_repaired_csv_to_ipc(...)` liefern identische Ergebnisse (auch mit `line_terminator="\r"`); `start_at_first_jagged` findet reine Fall-2-Dateien (`205`).
  5. **5-GB-/Eco-Sicherheit & UI:** `raw_records` speichert 0 Einträge für saubere Zeilen; 256-KB-Raw-Cap & Unclosed-Quote-Guard halten den RAM `O(1)`; `ignore_quotes`-Toggle invalidiert `self._raw_cache` und trennt `211`/`212`; `engine/` bleibt `PySide6`-frei, `ui/` bleibt `pyarrow`-frei, `de.json`/`en.json` 1:1 synchron; `ruff`, `mypy` und volle `pytest`-Suite laufen grün.

* **Ziel-Tests (während Entwicklung):**
  * `tests/test_jagged_repair.py` *(zu erweitern um: Inline-Testmatrix aller Fälle `1–5`, `101–121`, `201–219`, Cache-vs.-Voll-Import-Parität, Explicit-EOL-`\r`-Parität, `start_at_first_jagged` auf reiner Fall-2-Datei, `raw_records`-Sparse-Invariant & 256-KB-/Unclosed-Quote-RAM-Cap, `ignore_quotes`-Opt-in + Dialog-Cache-Invalidierung)*
  * `tests/test_sniffer_and_importer.py` *(Explicit-EOL `yield_raw`-Parität)*
  * `tests/test_i18n.py`
* **Abschluss-Check (am Ende von Phase 54):** `uv run --extra dev ruff check .`, `uv run --extra dev mypy`, volle Suite `uv run --extra dev pytest`, danach Status von Phase 54 auf `abgeschlossen` setzen.

---

### Phase 55 (Post-Diff-Audit-Bugfix-Paket: Jagged/Quote-Härtung, TempStore-Concurrency, Zahlen/Importer, Sandbox & UI-Shutdown)

> **Status:** `abgeschlossen` *(Teilpakete: 55a `abgeschlossen` · 55b `abgeschlossen` · 55c `abgeschlossen` · 55d `abgeschlossen` · 55e `abgeschlossen`)*
> **Hintergrund:** Ergebnisse des vollständigen Pre-Commit-Bug-Reviews über den Arbeitsstand nach Phase 52/54 (`68` geänderte + `8` neue Dateien; Phase 53 bleibt davon unabhängig als Mess-/Entscheidungsphase für Riesen-Zeilen/-Zellen bestehen).
> **Relevante Dateien:**
> * **55a (Jagged Repair & Quote-Modul):** `src/csv_editor/engine/_jagged_quotes.py`, `src/csv_editor/engine/jagged_repair.py`, `src/csv_editor/engine/sniffer.py`.
> * **55b (TempStore, Lifecycle, OOC & Ops):** `src/csv_editor/engine/temp_store.py`, `src/csv_editor/engine/_lifecycle.py`, `src/csv_editor/engine/_out_of_core.py`, `src/csv_editor/engine/_ops_find_replace.py`, `src/csv_editor/engine/_ops_filter_sort.py`.
> * **55c (Zahlen, Datum, Importer & Sniffer):** `src/csv_editor/engine/numbers.py`, `src/csv_editor/engine/dates.py`, `src/csv_editor/engine/importer.py`, `src/csv_editor/engine/importers/json_importer.py`, `src/csv_editor/engine/importers/spreadsheet.py`, `src/csv_editor/engine/importers/__init__.py`, `src/csv_editor/engine/sniffer.py`.
> * **55d (Expressions, Sandbox, Formeln & Autofill):** `src/csv_editor/engine/_expression_ops.py`, `src/csv_editor/engine/formulas.py`, `src/csv_editor/engine/calc_parser.py`, `src/csv_editor/engine/_autofill.py`.
> * **55e (UI, Dialoge, Shutdown & `crash_log.py`):** `src/csv_editor/ui/dialogs/standard_filter_dialog.py`, `src/csv_editor/ui/dialogs/jagged_repair_dialog.py`, `src/csv_editor/ui/dialogs/python_calc.py`, `src/csv_editor/ui/dialogs/import_wizard.py`, `src/csv_editor/ui/main_window.py`, `src/csv_editor/ui/table_view.py`, `src/csv_editor/crash_log.py`.

* **Aufgaben:**
  1. **55a – Jagged Repair & Quote-Modul:**
     * *HIGH – `_jagged_quotes.py` (L409–418):* `reconstruct_freetext_span` darf `split_broken_quote` nicht für gültige geschlossene Zitate gefolgt von Zollzeichen (`10,"Monitor",24"`) auslösen – zusätzlich `not spans[start].end_was_quoted` (bzw. tatsächlichen Quote-Fehler an `start`) prüfen.
     * *HIGH – `_jagged_quotes.py` (L695–745) & `sniffer.py` (L593–639):* Expliziter `line_terminator != "auto"`-Pfad (Normalfall nach `_detect_eol()`) braucht Unclosed-Quote-RAM-Guard (kein unbegrenztes `pending_parts`), `byte_offset`-Tracking für `RawCsvInspectorDialog` (statt `-1`) und Fortschrittsmeldungen (`progress`).
     * *HIGH – `_jagged_quotes.py` (L522–536, L800–816):* `_UnclosedQuoteGuardError`-Recovery darf nicht still alle Zeilen zwischen `256 KB` und `4 MB` inkl. auslösender Zeile verwerfen und `_source_line` driften lassen.
     * *HIGH – `_jagged_quotes.py` (L562–588):* `_iter_binary_lines_with_offsets` von per-Zeile-`buf = buf[nl_idx:]` auf Cursor-Index (`pos`) umstellen (sonst ~1 MB/s) und überlange Zeilen ohne EOL gegen unbegrenztes `buf`-Wachstum / `O(L²)`-Scans absichern.
     * *HIGH – `jagged_repair.py` (L1143–1155, L1262–1274, L1564–1595):* Quote-Fehlerkontext in `_try_lookahead_merge` und `_try_newlines_first_merge` erhalten (`nxt_raw is None` darf `err0=True` nicht löschen; `use_newlines_first` darf `err0 and raw0 is None` und `err1=True` nicht umgehen).
     * *MEDIUM – `_jagged_quotes.py` (L62–64) & `jagged_repair.py` (L1992–1994):* `_is_ascii_compatible_encoding` um EBCDIC (z. B. `cp037`/`cp500`) und stateful Encodings (`iso-2022-jp`, `utf-7`) ergänzen.
     * *MEDIUM – `jagged_repair.py` (L2132–2139):* UTF-8-Continuation-Byte-Skip (`0x80..0xBF`) in `read_raw_csv_snippet` nur für UTF-8 ausführen (sonst gehen führende `€`, `£`, `§`, `°` in CP1252/Latin-1 verloren).
     * *LOW – `_jagged_quotes.py` (L605–606) & `jagged_repair.py` (L2966–2988):* Eingebettetes isoliertes `\r` in mehrzeiligen gequoteten Feldern auf dem Auto-EOL-Pfad nicht still zu `\n` umschreiben; quadratischen `int64`-Rescan (`O(n_aff²)`) in `_common_shifted_arrow_type()` entschärfen.
  2. **55b – TempStore, Lifecycle, OOC & Ops:**
     * *HIGH – `temp_store.py` (L1546–1551, L1748–1773) & `_lifecycle.py` (L142–159):* Race zwischen `next_path()`, `create_writer()` und unlocked watermarked GC schließen (z. B. Pfad bereits bei `next_path()` im aktiven `StagingScope` pinnen oder `path_id` beim GC-Barrier berücksichtigen).
     * *HIGH – `temp_store.py` (L1910–1966):* Aktive Polars-OOC-Queries (`scan_ipc_no_mmap(...).sort(...).collect_batches(engine="streaming")`) explizit tracken, damit `_cleanup_polars_spill_dir()` keine laufenden Spill-Dateien unter aktiven Queries löscht.
     * *MEDIUM – `_out_of_core.py` (L302–351, L798–868):* Whitespace-only-Strings (`"   "`) in `_build_sort_expressions()` konsistent wie in `_update_date_samples()` als `None` behandeln (bzw. `safe=False` beim Retyping), damit `run_merge`-Sort nicht mit `ArrowInvalid` crasht.
     * *MEDIUM – `_lifecycle.py` (L300–325, L928–936):* `formula_errors`-Cache nach `(overlay_version, active_filters)` bzw. Snapshot-Identität trennen, damit Eviction/`clear_history()` keine falschen gefilterten/ungefilterten Fehler liefert.
     * *MEDIUM – `_ops_find_replace.py` (L64–87):* `_normalize_selection_blocks()` für große gesteppte Slices (z. B. `slice(0, 100_000, 2)`) ohne `O(N²)`-Expansion lösen.
     * *LOW – `temp_store.py` (L1973–1979) & `_ops_filter_sort.py` (L119–135):* `release_unreferenced()` gegen paralleles `close_all()` vor `_session_dir.iterdir()` mit `not self._closed` (und `FileNotFoundError`) absichern; Nachkomma-Schwellen `>= 2^53` in `_parse_int64_bound()` exakt über `Decimal` statt `float64` vergleichen.
  3. **55c – Zahlen, Datum, Importer & Sniffer:**
     * *HIGH – `numbers.py` (L685, L1249):* `INT64_MIN` (`-9223372036854775808`) nicht über `.abs() > MAX_SAFE_FLOAT_INT` prüfen (Polars-Overflow-Wrap), sondern `(x > MAX_SAFE_FLOAT_INT) | (x < -MAX_SAFE_FLOAT_INT)`.
     * *HIGH – `numbers.py` (L101–104):* `detect_column_decimal_separator()` darf bei einem einzelnen Ausreißer (z. B. `"0.5"` in deutscher Spalte) nicht auf `"auto"` kippen (sonst Faktor-1.000-Korruption von `"1.234"` → `1.234`).
     * *HIGH – `json_importer.py` (L244–262, L287–299):* `_starts_as_valid_standard_json()` robust gegen `yajl2_c`-Truncations mitten in Keywords (`true`/`false`/`null`), `\u00..` und Zahlen (`1e`/`12.`) machen, damit gültige `.json`-Dateien > 256 KiB nicht fälschlich als NDJSON klassifiziert werden.
     * *MEDIUM – `dates.py` (L201–214, L508–517):* In `auto_ymd` verhindern, dass 2-stellige deutsche/europäische Daten (`"31.01.24"`, `"10.12.24"`) fälschlich als `YY.MM.DD` interpretiert werden.
     * *MEDIUM – `dates.py` (L293, L316–331):* `_ISO_YMD_DATE_RE` gegen beliebige 8-stellige Zahlen (`"12345678"`) validieren und strict `dmy`/`mdy`-Locking nicht still durch gemischte ISO-Werte auf `auto_dmy`/`auto_mdy` aufweichen.
     * *MEDIUM – `numbers.py` (L288, L437):* Wissenschaftliche Notation wie `"9007199254740993e0"` nicht per `float`-Vergleich `<= MAX_SAFE_FLOAT_INT` auf `9007199254740992` abrunden.
     * *MEDIUM – `spreadsheet.py` (L570–608):* `NotImplementedError` (z. B. Deflate64 / ZIP-Methode 9) sauber in `SpreadsheetImportError` überführen und kaputte ungenutzte Media-/Metadaten-CRCs nicht hart gegen `calamine` abweisen.
     * *MEDIUM – `importer.py` (L1712–1716):* Parität für komplett leere Spalten zwischen PyArrow (`pa.null()` → `None`) und Polars/Gang 2 (`""`) herstellen.
     * *LOW – `numbers.py` (L231–243, L279, L424–429), `spreadsheet.py` (L158–162, L385), `importer.py` (L1543–1561), `sniffer.py` (L347–409), `importers/__init__.py` (L265–280):* `ValueError` bei `> 4300`-stelligen `.0`-Strings abfangen; Skalar-vs.-Polars-Mismatch für `"12.0"` (`float` vs. `Int64`) angleichen; Direct-Call-Fallback `zf.open()` ersetzen und archivweites 200:1-Ratio-Limit auf repetitive Workbooks prüfen; vorzeitiges `"auto"`-Locking auf leeren/reinen Integer-Startbatches vermeiden; Quotes mitten in ungequoteten Feldern (`24" Monitor`) in `_parse_csv_record_with_strict_flag()` flaggen; `SafeExpatXMLParser`-Referenzzyklen bei Abbruch vor `close()` brechen.
  4. **55d – Expressions, Sandbox, Formeln & Autofill:**
     * *HIGH – `_expression_ops.py` (L780–812):* Indirekten Aufruf-Bypass von `pad_start`/`pad_end`/`zfill`/`repeat` (z. B. `[f(5000) for f in [c("A").str.pad_start]][0]`) schließen.
     * *HIGH – `_expression_ops.py` (L142–145):* `_safe_perm` gegen `MAX_SAFE_FACTORIAL = 1_000` (statt `MAX_SAFE_COMB_N = 10_000`) begrenzen.
     * *MEDIUM – `_expression_ops.py` (L218–244):* ReDoS-Bypasses über `{m,m}` (z. B. `(a+){2,2}`) und `?` (z. B. `(a?a)+$`) in `_validate_safe_regex_pattern()` schließen.
     * *MEDIUM – `_expression_ops.py` (L664–691, L827):* Fehlende Polars-Stateful-Methoden (`fill_null(strategy="forward"/"backward")`, `sort`, `reverse`, `rolling_skew`, `rolling_kurtosis`, `interpolate_by`) blockieren, `pl.int_range` prüfen und Zeile 827 auf `_compile_validated_python_ast()` umstellen (Guards für `**`, `<<`, String-Multiplikation).
     * *MEDIUM – `formulas.py` (L381–390):* `1.0 + 3e-16`-Nudge in `_calc_round` entfernen bzw. mit Polars und exaktem `Decimal` abgleichen (`ROUND(1.0049999999999997, 2)` → `1.0`).
     * *LOW – `calc_parser.py` (L812) vs. `_autofill.py` (L850), `_autofill.py` (L726) & `_expression_ops.py` (L1615, L1894):* `" =A1+1"`-Erkennung in `fill_selection_on_snapshot()` angleichen; fehlendes `to_sidecar_arrow_type()` ergänzen.
  5. **55e – UI, Dialoge, Shutdown & `crash_log.py`:**
     * *HIGH – `standard_filter_dialog.py` (L99–121):* `_parse_set_values_text()` darf gequotete führende/nachgestellte Leerzeichen (`'"  foo  "'`, `'" "'`) nach `csv.reader` nicht über `.strip()` entfernen oder droppen.
     * *HIGH – `jagged_repair_dialog.py` (L749–761, L1545, L1562):* Hint-Buttons („Ignore quotes“, „Line breaks first“) asynchron über `start_async_preview()` statt synchronem `refresh_preview()` ausführen.
     * *HIGH – `main_window.py` (L610–628), `python_calc.py` (L33–43), `jagged_repair_dialog.py` (L81–88):* `_shutdown_background_work()` muss auch die globalen Preview-Pools (`_SHARED_CALC_PREVIEW_POOL`, `_SHARED_JAGGED_PREVIEW_POOL`) abwarten/leeren, bevor `self._engine.close()` läuft (und `preview_expression` kooperativ abbrechbar machen).
     * *HIGH – `main_window.py` (L2327–2339):* In `_start_export_task()` erzeugten `new_lock` in `self._staged_locks` registrieren, damit `.lock`-Dateien beim Schließen während eines Exports nicht verwaist zurückbleiben.
     * *MEDIUM – `main_window.py` (L489–515, L2048–2055):* Deferred-Phantom-Edit-Queue: Save+Close-Race entschärfen und bei Cancel/Fail nicht lautlos verwerfen.
     * *MEDIUM – `jagged_repair_dialog.py` (L780–795) & `jagged_repair.py` (L2088–2092):* Für Zeilen außerhalb des 25k-Cache-Fensters im `RawCsvInspectorDialog` einen klaren Hinweis anzeigen statt still Byte 0 (Header) zu laden.
     * *MEDIUM – `table_view.py` (L3470–3478, L4277–4289):* Header-Overflow-Paste und Multi-Block-Fill-Down atomar (ein Undo-Step / Rollback bei Abbruch) gestalten.
     * *MEDIUM – `jagged_repair_dialog.py` (L1350–1354, L1652–1670):* Bei Validierungsfehler `_preview_items`, `inspect_raw_button`, Hint-Banner und `status_cols_frame`-Styling sauber zurücksetzen.
     * *LOW – `import_wizard.py` (L284–289), `jagged_repair_dialog.py` (L753–757), `crash_log.py` (L133–139, L180–192):* `warning_label` auf `Qt.TextFormat.PlainText`; `_column_sample_summaries` beim `ignore_quotes`-Toggle leeren; Handle-Leak/stale Handle und fehlenden Lock in `rotate_crash_log()` / `enable_fault_handler()` beheben.

* **Akzeptanzkriterien:**
  1. **55a:** `10,"Monitor",24"` bleibt unverändert; expliziter EOL-Pfad hat RAM-Guard, Byte-Offsets und Progress; `_UnclosedQuoteGuardError` verliert keine Datenzeilen; `_iter_binary_lines_with_offsets` läuft linear ohne `buf = buf[nl_idx:]`; Lookahead-/`newlines_first`-Merges erhalten Quote-Fehler; EBCDIC/stateful Encodings und CP1252-`0x80..0xBF` sind sicher.
  2. **55b:** Kein GC-Race zwischen `next_path()` und `create_writer()`; `_cleanup_polars_spill_dir()` löscht keine laufenden OOC-Spill-Dateien; Whitespace-Only-Run + spätere Datumsspalte sortiert ohne `ArrowInvalid`; `formula_errors` bleibt über Filter-/Eviction-Wechsel korrekt; große gesteppte Slices hängen nicht.
  3. **55c:** `INT64_MIN` + `Float64` crasht und rundet nicht; ein einzelner Ausreißer kippt `detect_column_decimal_separator()` nicht auf `"auto"`; gültige `.json` > 256 KiB werden auch bei Keyword-/Escape-/Zahlen-Truncation korrekt erkannt; `auto_ymd` deutet `DD.MM.YY` nicht um; `9007199254740993e0` rundet nicht still; `Deflate64` wirft `SpreadsheetImportError`; leere Spalten sind zwischen PyArrow und Polars/Gang 2 konsistent.
  4. **55d:** Indirekte `pad_start`/`zfill`/`repeat`-Aufrufe und `perm(10000)` werden blockiert; `{m,m}`/`?`-ReDoS und fehlende stateful Polars-Ops werden abgewiesen; `ROUND(1.0049999999999997, 2)` liefert `1.0`.
  5. **55e:** Gequotete Leerzeichen bleiben in `StandardFilterDialog` erhalten; Hint-Buttons in `JaggedRepairDialog` laufen asynchron; Shutdown wartet auf globale Preview-Pools und gibt Save-As-Locks frei; `crash_log.py` leakt keine Handles.
  6. `engine/` `PySide6`-frei, `ui/` `pyarrow`-frei, `de.json`/`en.json` 1:1 synchron; `uv run --extra dev ruff check .`, `uv run --extra dev mypy` und volle `pytest`-Suite laufen grün.

* **Ziel-Tests (während Entwicklung):**
  * **55a:** `tests/test_jagged_repair.py`, `tests/test_sniffer_and_importer.py`
  * **55b:** `tests/test_temp_store_and_ooc.py`, `tests/test_phase32_ooc_and_performance.py`, `tests/test_phase43_storage_and_lifecycle_hardening.py`, `tests/test_phase52e_ops_ooc_and_storage.py`
  * **55c:** `tests/test_phase52c_precision_and_import.py`, `tests/test_phase52a_importer_security.py`, `tests/test_phase35_spreadsheet_import.py`, `tests/test_phase36_json_import.py`, `tests/test_dates.py`, `tests/test_sniffer_and_importer.py`
  * **55d:** `tests/test_phase52d_formulas_and_expressions.py`, `tests/test_formulas_and_python.py`, `tests/test_phase34e_calc_functions.py`
  * **55e:** `tests/test_phase52f_ui_and_dialogs.py`, `tests/test_jagged_repair.py`, `tests/test_phase40e_ui_and_responsiveness.py`, `tests/test_i18n.py`
* **Abschluss-Check (am Ende von Phase 55):** `uv run --extra dev ruff check .`, `uv run --extra dev mypy`, volle Suite `uv run --extra dev pytest`, danach Status von Phase 55 (und Teilpaketen 55a–55e) auf `abgeschlossen` setzen.

---

### Phase 56 (XLSX-/Spreadsheet-Import Review & Überarbeitung)

> **Status:** `offen` *(Wunsch-/Bug-Analyse durch Nutzer noch ausstehend)*
> **Hintergrund:** Der aktuelle XLSX-Import wirkt laut Nutzerrückmeldung sehr fehleranfällig und entspricht noch nicht dem gewünschten Verhalten. Vor der Umsetzung sollen konkrete Probleme, Beispiel-Workbooks und das gewünschte Zielverhalten gemeinsam geklärt und priorisiert werden.
> **Relevante Dateien:**
> * `src/csv_editor/engine/importers/spreadsheet.py`
> * `src/csv_editor/engine/importers/__init__.py`
> * `src/csv_editor/ui/dialogs/import_wizard.py` *(Spreadsheet-Vorschau / Sheet-Auswahl / Optionen)*
> * `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`

* **Aufgaben:**
  1. **Ist-Analyse & Problem-Sammlung:** Konkrete XLSX-Bugs und unerwünschtes Verhalten anhand realer Beispieldateien festhalten (u. a. Datums-/Zahlenformate, führende Nullen, Typinferenz, Header-Zeilen, leere Zeilen/Spalten, verbundene Zellen, Formeln vs. gecachte Werte, Sheet-Auswahl, Performance/Speicher, Sicherheits-Limits aus `spreadsheet.py`).
  2. **Soll-Konzept abstimmen:** Mit dem Nutzer festlegen, wie sich der XLSX-Import künftig verhalten soll (Defaults, Optionen im Import-Dialog, Fehlerbehandlung, Parität zum CSV-Import).
  3. **Umsetzung & Verifikation:** Vereinbarte Fixes/Verbesserungen umsetzen und durch gezielte Regressionstests absichern (inkl. Abgleich mit den offenen `spreadsheet.py`-Befunden aus **Phase 55c**).

* **Akzeptanzkriterien:**
  1. Konkrete XLSX-Probleme und das gewünschte Verhalten sind dokumentiert und vom Nutzer bestätigt.
  2. Vereinbarte Fixes/Anpassungen sind umgesetzt, ohne bestehende Sicherheits-Limits (`<!ENTITY>`/ZIP-Bomben) zu schwächen.
  3. `engine/` bleibt `PySide6`-frei, `ui/` bleibt `pyarrow`-frei, `de.json`/`en.json` bleiben 1:1 synchron; `uv run --extra dev ruff check .`, `uv run --extra dev mypy` und volle `pytest`-Suite laufen grün.

* **Ziel-Tests (während Entwicklung):**
  * `tests/test_phase35_spreadsheet_import.py`
  * `tests/test_phase52a_importer_security.py`
  * `tests/test_import_wizard_column_dropdowns.py`
  * `tests/test_i18n.py`
* **Abschluss-Check (am Ende von Phase 56):** `uv run --extra dev ruff check .`, `uv run --extra dev mypy`, volle Suite `uv run --extra dev pytest`, danach Status von Phase 56 auf `abgeschlossen` setzen.

---

### Phase 57 (Zeichenfehler- / Mojibake-Reparatur Überarbeitung)

> **Status:** `abgeschlossen` *(57a, 57b, 57c, 57d `abgeschlossen`)*
> **Hintergrund:** Das Audit und das unabhängige Gegen-Review der bestehenden Anti-Mojibake-Funktion (ursprünglich aus Phase 8) haben kritische Datenintegritäts- und Heuristik-Bugs (u. a. Zerstörung von Zahlenspalten, `is_date`-Verlust, Formelverlust bei No-Op, False Positives auf sauberen Großstadt-Namenslisten, blockierte Typografie `„“–—…’•` & Emojis, steckenbleibendes Doppel-Mojibake, Overlay-Shadow-Phantomtreffer, Main-Thread-Freeze bei Riesenzellen) sowie deutliche UX-Hürden für technisch leicht versierte Nicht-Programmierer aufgedeckt. Phase 57 überarbeitet Engine, Sampling, Heuristik, Recipe-Validierung und UI in vier sauberen Teilpaketen.
> **Relevante Dateien:**
> * `src/csv_editor/engine/mojibake.py`
> * `src/csv_editor/engine/_columns.py` *(Multi-Column-Sampling `sample_non_ascii_values_multi_op`, Recipe-Builder)*
> * `src/csv_editor/engine/_lifecycle.py` *(`mojibake_repair_payload`, `sample_non_ascii_single_col`)*
> * `src/csv_editor/engine/csv_engine.py` *(Mojibake-Fassadenmethoden, `drop_formula_cols`)*
> * `src/csv_editor/engine/recipe.py` *(`mojibake_repair`-Validierung & Replay)*
> * `src/csv_editor/engine/user_config.py` / neues explizites Shared-Helper-Modul unter `src/csv_editor/engine/` *(geteilte Text-Codec-Validierung)*
> * `src/csv_editor/ui/dialogs/mojibake_repair.py`
> * `src/csv_editor/ui/main_window.py` *(`open_mojibake_dialog`, Statusbar bei No-Op)*
> * `src/csv_editor/ui/_main_window_actions.py` *(Menü-Label unter „Daten“)*
> * `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`

* **Verbindliche Design-Entscheidungen (abgestimmt):**
  * **Wording & Abgrenzung:** Umbenennung auf **„Zeichenfehler reparieren…“** (DE) / **„Repair Character Errors…“** (EN) statt „Anti-Mojibaker“. Klare Trennung zu „Mit anderem Encoding neu öffnen“ bei `` (`U+FFFD`), das nachträglich nicht reparierbar ist.
  * **Grundannahme:** Pro gewählter Spaltenauswahl ein einheitlicher Mojibake (oder sauber); keine priorisierte wort-/teilzellenweise Mischreparatur (`StraÃŸe (für)`), wohl aber sicherer `UnicodeEncodeError`/`UnicodeDecodeError`-Fallback pro Zelle.
  * **Codepages:** Erweiterung um `cp1250`, `cp1254` und **`cp1251`** (inkl. `ru`-Kyrillisch-Preset & Skript-Kohärenz-Schutz).
  * **Default `only_suspicious`:** Bleibt `True` (volle Kompatibilität mit bestehenden Tests inkl. Hypothesis-Typografie-Invarianz), ergänzt um präzise Reparatur von Standard-Typografie, internationalen Namen und Emojis sowie klarem manuellem Umschalten im erweiterten Bereich.
  * **Scan-Budget:** Zweistufiges Early-Stop-Modell (Batch 0 immer → Early-Stop bei ausreichender Evidenz → begrenzter automatischer Nach-Scan → expliziter Button „Gesamte Tabelle durchsuchen“), damit 10M-Zeilen-Tabellen mit niedriger Kardinalität (z. B. 30 Städte) nicht ungewollt komplett von Disk gescannt werden.
  * **Spaltensuffix (`in_place=False`):** `_repariert` bleibt abwärtskompatibler Default für DE/EN-Recipe-Portabilität, ergänzt um optionales `new_col_suffix: str | None = None` in `MojibakeRepairConfig` + Recipe.

* **Aufgaben:**
  1. **57a – Datenintegrität, Engine-Bugs & Recipe-Verträge (`abgeschlossen`):**
     * *Nicht-String-Spalten schützen:* `repair_column_mojibake_op()` lässt `Int64`-, `Float64`- und `Boolean`-Spalten unverändert (kein stilles Casten zu `pl.String()`).
     * *`ColumnRef.is_date` erhalten:* Neu erzeugtes `ColumnRef` übernimmt `is_date=col.is_date`.
     * *Spaltenweiser No-Op-Check & präzises `drop_formula_cols`:* Nur dann einen neuen Sidecar schreiben, wenn mindestens 1 Zelle oder der Spaltenname geändert wurde (`col_changed > 0 or new_col_name != col.name`; bei `in_place=False` keine leere Kopie ohne Änderungen). `mojibake_repair_payload()` gibt die tatsächlich zellseitig geänderten `col_ids` zurück, sodass `csv_engine.apply_mojibake_repair()` Formeln **nur** in wirklich veränderten `in_place`-Spalten droppt (und bei Gesamt-No-Op keinen Undo-/Recipe-Schritt committet).
     * *Header-BOM & Namens-Deduplizierung:* `clean_header_name()` mehrfach/reihenfolgeunabhängig gegen kombinierte BOM-Präfixe (`ï»¿\ufeffid`) absichern; bei `in_place=True` doppelte Spaltennamen (`ï»¿id` + `id` → `id`, `id`) über `existing_names`-Deduplizierung verhindern. Gemischte Typen bei `INSERTED_ROW_BIT`-Overlay-Zeilen in Textspalten konsistent handhaben.
     * *Recipe-Verträge & Codec-Validierung:* Geteilten Text-Codec-Validator in ein explizites internes Shared-Modul unter `src/csv_editor/engine/` auslagern; in `recipe.validate()` `encode_as`/`decode_as` gegen gültige Text-Codecs und `encode_as != decode_as` prüfen sowie `passes` sinnvoll begrenzen (z. B. `1..5`). Optionales `new_col_suffix` in `MojibakeRepairConfig`, `build_mojibake_repair_recipe_step()` und `recipe.py` (mit Default `_repariert`) unterstützen.
  2. **57b – Globale Konsistenz-Heuristik, 3-Klassen-Modell & neue Codepages (`abgeschlossen`):**
     * *Globale Netto-Bilanz ohne Rosinenpicken:* `detect_mojibake_candidates()` bewertet jede Hypothese über **alle** gesampelten Nicht-ASCII-Werte (negative Bilanz bei Zerstörung sauberer Wörter schließt `mac_roman → cp850` o. Ä. auf sauberen Texten zuverlässig aus). `encode_as="utf-8"` aus den automatischen Hypothesen entfernen; kuratierter Hypothesen-Satz (alle 1-Byte → `utf-8` 1×/2×/3× inkl. `cp1252 → utf-8` 3× + realistische 1-Byte ↔ `cp1252`/`latin-1`-Paare). 2×/3×-Kandidaten nur anzeigen, wenn ein zusätzlicher Durchlauf tatsächlich mehr Zellen verbessert als `passes - 1`.
     * *3-Klassen-Zeichenmodell & Typografie/Emojis:* Unterscheidung in (1) Hauptsprache (Ranking-Bonus), (2) neutrale internationale Latin-Buchstaben, Standard-Typografie (`„“”‘’–—…•§°©®™²³½×«»`), Symbole (`№→≥≤≠✓★`) & Emojis (`🚀`) und (3) echte Mojibake-/C1-/Zeichensalat-Marker. UTF-8-Byte `0x80` (`€`) in `\xe2\x80..`-Sequenzen nicht als verlorenes Zielzeichen zählen (`„Hallo“`, `2024–2025`, `A — B`, `mehr…`, `it’s`, `• item`, `Café “Pro”` reparieren). `_is_plausible_repaired_char()` für Symbole/Emojis öffnen, fremde unpassende Skripte (NKo/Hebräisch/Syrisch wie bei `heiß“`, `Spaß…`, `groß–klein`) weiter blockieren.
     * *Multi-Pass-Reparatur:* `repair_value()` bewertet Pass 2/3 gegen Original und Vorgänger-Pass, damit 2×/3×-Mojibake (`„Hallo“`, `Çağlar`, `İstanbul`, `fÃƒÆ’Ã‚Â¼r`) nicht nach Pass 1 steckenbleibt. Bestehende Schutz-Invarianz (`Ä–`, `Ä…`, `Ä†` im Hypothesis-Test unter `only_suspicious=True`, `_char_stats`-Kompatibilität) bewahren; `Ä°stanbul` unter `de` gezielt prüfen.
     * *1-Byte↔1-Byte-Schutz & neue Codepages:* Kein positives Punkten durch bloßes Klasse-2-Kannibalisieren (`café → cafÄ`, `§ 1 → ß 1`, `120 m³ → 120 mü`, `Brand™ → BrandÖ`); leichtgewichtige Wortkontext-/Case-Anomalie-Heuristik für echte Legacy-Codepages (`M„rz`, `Gr”áe`, `M¸ller`, `Wroc³aw`). `SUPPORTED_ENCODINGS` um `cp1250`, `cp1254`, `cp1251` erweitern; Sloppy-C1-Gap-Fallback in `_encode_text()` auf die Lückenbytes von `cp1250`/`cp1254`/`cp1251` generalisieren; `ru`-Kyrillisch-Preset in `CHARSET_PRESETS` / `CHARSET_PRESET_LABELS` / `de.json` / `en.json` ergänzen + Skript-Kohärenz-Sperre (sauberes Russisch wie `день`/`Центр` darf unter `de` nie durch `cp1251 → cp1252` zerlegt werden).
  3. **57c – Deterministisches, schnelles Early-Stop-Sampling (`abgeschlossen`):**
     * *Overlay-Shadow-Bug beheben:* In `sample_non_ascii_values_multi_op()` (`_columns.py`) und `collect_non_ascii_sample_from_snapshot()` (`mojibake.py`) physische Zeilen (`pid`), die bereits im `EditOverlay` überschrieben wurden, beim IPC-Scan ausblenden (kein Phantom-Mojibake).
     * *Single- vs. Multi-Sampler & Header-Tagging:* Beide Sampler schließen Nicht-ASCII-Spaltennamen ein; Header-Samples werden für die UI sauber von Zell-Samples unterscheidbar gemacht (damit die Vorschau `clean_header_name()` exakt wie beim Apply anzeigt).
     * *Riesenzellen-Schutz & Determinismus:* Nicht-ASCII-Zellen bereits in Polars **vor** `.unique(maintain_order=True)`/`.to_list()` auf ein kurzes Fenster rund um Nicht-ASCII-Zeichen kappen (z. B. max. ~256 Zeichen), Gesamt-Textbudget ≤ `32 KB`. `build_pid_membership` bleibt bei `mask_calls == 1`.
     * *Zweistufiges Early-Stop-Budget:* Batch 0 immer für alle gewählten Textspalten scannen → sofortiger Early-Stop bei ausreichender Evidenz (`≥ 30` eindeutige Werte oder `≥ 200` Nicht-ASCII-Zeichen, Obergrenze `500` Werte / `~2.000` Nicht-ASCII-Zeichen / `32 KB`) → automatischer Nach-Scan nur bei wenig/keinen Treffern bis hartem Limit (z. B. ~`20` Batches / `~500 ms` Zeitbudget) + expliziter Deep-Scan-Parameter für „Gesamte Tabelle durchsuchen“ (mit `CancelToken`, Fortschritt und Rückmeldung `is_partial_scan`, damit die UI den Deep-Scan genau dann anbietet, wenn noch ungescannte Batches übrig sind **und** `< 30` eindeutige Nicht-ASCII-Werte **und** `< 200` Nicht-ASCII-Zeichen gefunden wurden).
  4. **57d – UI-/UX-Überarbeitung („Zeichenfehler reparieren…“) & Locales (`abgeschlossen`):**
     * *Wording & `U+FFFD`-Abgrenzung:* Menüpunkt (unter **Daten / Data**), Dialogtitel und Status-/Recipe-Texte auf konsistentes Wording („Zeichenfehler reparieren…“) und konsistente Richtungsangabe (`UTF-8 (als Windows-1252 gelesen)`) umstellen. Import-Warnung (`import_integrity_warning.decoding_errors` in `de.json`/`en.json`) korrigieren (korrektes Menü bzw. klarer Hinweis, dass ``/`U+FFFD` nur über Neu-Öffnen im Import-Assistenten behebbar ist). Im Dialog selbst einen klaren Hinweisbanner anzeigen, wenn `` in der Stichprobe auftaucht.
     * *Sofortiges Öffnen & asynchrone Analyse:* `open_mojibake_dialog()` öffnet den Dialog sofort; Sampling **und** `detect_mojibake_candidates()` laufen asynchron im Hintergrund-Worker (inkl. kleinem Debounce bei `target_chars`-Eingabe — kein Main-Thread-Freeze).
     * *Kompakte Spaltenauswahl:* **„Alle Textspalten (X von Y — Zahlen-/Datumsspalten bleiben unverändert)“** (Standard) vs. **„Bestimmte Spalte(n)“**; klare freundliche Meldung bei 0 Textspalten oder Rechtsklick auf eine Zahlenspalte.
     * *Aufgeräumter Dialog für Nicht-Programmierer:* Primär sichtbar: Spaltenbereich, Erwartete Sprache, Erkannte Vorschläge in verständlicher Sprache (echte Trefferzahl statt gecappter `25`, Konfidenz-Label statt rohem `Score: 1360.5`), Live-Vorschau (~20–30 repräsentative Beispiele aus der gesamten Probe inkl. Spaltenname/`[Spaltenname]`-Badge, echte `clean_header_name()`-Vorschau und Sichtbarmachung unsichtbarer Zeichen wie `\ufeff`/`\xa0`) sowie optionaler Button „Gesamte Tabelle durchsuchen“, falls nach dem begrenzten Scan noch ungescannte Batches übrig sind **und** `< 30` eindeutige Nicht-ASCII-Werte **und** `< 200` Nicht-ASCII-Zeichen gefunden wurden. Manuelle Encoding-Dropdowns (mit sprechenden Labels wie `Windows-Standard (CP1252)`), `Durchgänge (1–3)`, `Ziel-Sonderzeichen` sowie `only_suspicious`/`new_column` hinter einem aufklappbaren Bereich **„Manuelle Einstellungen / Erweitert“** mit verständlichen Tooltips.
     * *Saubere Interaktion & Statusbar:* Bei manueller Änderung das Listen-Highlight abwählen und manuelle Werte bei Re-Analyse nicht ungefragt überschreiben; `encode_as == decode_as` verhindern/warnen; „Reparieren“-Button bei 0 erkannten Kandidaten deaktivieren (außer bewusste manuelle Auswahl mit sichtbarer Vorschau-Änderung); bei No-Op in `main_window._on_repaired` explizite Meldung („Keine Zeichenfehler zu reparieren“) statt veralteter `new_snap.description`. Dialoggröße (`≤ 1280×720`) und Light-/Dark-Kontraste wahren.

* **Akzeptanzkriterien:**
  1. **57a:** Zahlenspalten (`Int64`, `Float64`, `Boolean`) und `ColumnRef.is_date` bleiben unverändert; No-Op erzeugt weder Sidecars noch Undo-/Recipe-Schritte noch Formelverlust; `drop_formula_cols` betrifft nur tatsächlich geänderte `in_place`-Spalten; `in_place=True` erzeugt keine doppelten Spaltennamen; `recipe.validate()` lehnt ungültige Codecs, `encode_as == decode_as` und exzessive `passes` ab; `_repariert`-Kompatibilität bleibt erhalten.
  2. **57b:** Saubere deutsche + internationale Namenslisten (`café`, `Ångström`, `André`, `René`, `§ 1`, `Škoda`, `120 m³`, `Brand™`, `İstanbul`, sauberes Russisch `день`/`Центр`) liefern **0 False Positives**; 1×/2×/3× UTF-8-Mojibake inkl. `„Hallo“`, `2024–2025`, `A — B`, `mehr…`, `it’s`, `• item`, `Çağlar`, `Brand™`, `Müller 🚀` repariert sauber; `cp1250`/`cp1254`/`cp1251` + `ru`-Preset und bestehende Typografie-Invarianz-Tests (`Ä–`, `Ä…`, `Ä†`, `heiß“`, `Spaß…`, `groß–klein`) laufen grün.
  3. **57c:** Manuell im Overlay korrigierte Zellen erzeugen kein Phantom-Mojibake; Sampling ist deterministisch (`maintain_order=True`), resistent gegen 50-KB-Riesenzellen (`≤ 32 KB`-Budget), bricht bei Low-Cardinality-Spalten nach Batch 0 sofort ab (kein 10M-Zeilen-Vollscan) und erlaubt expliziten Deep-Scan mit `CancelToken`.
  4. **57d:** Dialog öffnet sofort und bleibt bei Eingaben/Preset-Wechsel flüssig; Header-BOM-Vorschau entspricht exakt dem Apply; `U+FFFD`-Import-Warnung und Dialog-Hinweis verweisen korrekt auf Neu-Öffnen; Light-/Dark-Kontrast und `≤ 1280×720` bleiben eingehalten.
  5. `engine/` bleibt `PySide6`-frei, `ui/` bleibt `pyarrow`-frei, `de.json`/`en.json` bleiben 1:1 synchron; `uv run --extra dev ruff check .`, `uv run --extra dev mypy` und volle `pytest`-Suite laufen grün.

* **Ziel-Tests (während Entwicklung):**
  * **57a:** `tests/test_mojibake.py`, `tests/test_phase52b_export_and_recipe_contracts.py`, `tests/test_phase50c_formulas_and_shift.py`, `tests/test_phase52c_precision_and_import.py`
  * **57b:** `tests/test_mojibake.py`, `tests/test_phase50a_data_integrity.py`, `tests/test_phase50_differential_properties.py`, `tests/test_phase39_security_and_integrity.py`, `tests/test_phase40c_formulas_dates_agg_recipe.py`, `tests/test_i18n.py`
  * **57c:** `tests/test_mojibake.py`, `tests/test_phase40d_ops_and_ooc.py` *(inkl. `mask_calls == 1`)*, `tests/test_phase52c_precision_and_import.py`
  * **57d:** `tests/test_mojibake.py`, `tests/test_phase52f_ui_and_dialogs.py`, `tests/test_visual_and_e2e.py`, `tests/test_i18n.py`
  * *(Neue gezielte Regressionstests ergänzen für: Overlay-Shadow, `is_date`-Erhalt, partielles `drop_formula_cols`, No-Op-Statusbar, Header-Duplikate, `„Hallo“`/`2024–2025`/`Brand™`/Emojis, 2×/3×-Mojibake, 1-Byte-False-Positives, `cp1250`/`cp1254`/`cp1251` + `ru`-Skriptschutz, Low-Cardinality-Early-Stop, Riesenzellen-Budget, `U+FFFD`-Banner & aufklappbare manuelle UI.)*
* **Abschluss-Check (am Ende von Phase 57):** `uv run --extra dev ruff check .`, `uv run --extra dev mypy`, volle Suite `uv run --extra dev pytest`, danach Status von Phase 57 (und 57a–57d) auf `abgeschlossen` setzen.

---

### Phase 57e (Audit-Nachbesserungen Zeichenfehler-Reparatur: Weiter suchen, Limit-Hinweis & Async-Fehlerzustand)

> **Status:** `abgeschlossen`
> **Hintergrund:** Das Nach-Audit zu Phase 57 hat drei gezielte Verbesserungen aufgedeckt: (1) `deep_scan=True` brach bislang weiterhin bei `evidence_reached()` (`>= 30` Werte / `>= 200` Nicht-ASCII-Zeichen) ab, (2) das harte Stichproben-Budget (`500` Werte / `32 KB`) widersprach dem Button-Versprechen „Gesamte Tabelle durchsuchen“, und (3) bei fehlgeschlagenem asynchronem Scan/Analyse-Worker blieben vorherige Kandidaten-/Vorschau-Zustände im Speicher und ließen den „Reparieren“-Button aktiv.
> **Relevante Dateien:**
> * `src/csv_editor/engine/_non_ascii_sampling.py`
> * `src/csv_editor/ui/dialogs/mojibake_repair.py`
> * `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`
> * `tests/test_mojibake.py`

* **Aufgaben:**
  1. **`evidence_reached()` nur für Auto-Scan (`BUG-57-01`):** In `scan_non_ascii_samples()` den `evidence_reached()`-Abbruch in `if not deep_scan:` verschieben, sodass `deep_scan=True` bei wenigen sauberen Treffern nicht vorzeitig abbricht, sondern bis Tabellenende oder bis zum sicheren Stichproben-Budget (`500` Werte / `2.000` Nicht-ASCII-Zeichen / `32 KB`) weitersucht.
  2. **Einheitliches Wording „Weiter suchen“ & Stichproben-Limit-Hinweis (`BUG-57-02`):** Button-Label auf **„Weiter suchen“** (DE) / **„Search Further“** (EN) mit erklärendem Tooltip umstellen; `NonAsciiSampleResult` um `hit_sample_limit: bool = False` erweitern und bei vorzeitigem Erreichen des Budgets einen kompakten Hinweis in der Statuszeile anzeigen (`(Stichproben-Limit nach X von Y Blöcken erreicht)`).
  3. **Sauberer Async-Fehlerzustand (`BUG-57-03`):** In `MojibakeRepairDialog` beim Start eines neuen Spalten-Scans sowie in allen `_on_failed`-Handlern veraltete Samples/Kandidaten/Vorschau-Flags konsistent leeren und über ein explizites `_has_analysis_error`-Flag verhindern, dass der „Reparieren“-Button nach einem Fehler aktiv bleibt.

* **Akzeptanzkriterien:**
  1. `deep_scan=True` ignoriert `evidence_reached()`, findet späte Mojibake-Batches trotz ≥ 30 vorheriger sauberer Namen und meldet `hit_sample_limit=True`, falls das harte Budget vor Tabellenende greift.
  2. UI zeigt „Weiter suchen“ / „Search Further“ inkl. Tooltip und den kompakten Limit-Hinweis bei `hit_sample_limit=True`.
  3. Nach einem fehlgeschlagenen Scan- oder Analyse-Worker bleiben keine veralteten Kandidaten/Vorschauen zurück und der „Reparieren“-Button ist deaktiviert, bis eine neue Analyse erfolgreich abschließt.
  4. `de.json`/`en.json` bleiben 1:1 synchron; `ruff check .`, `mypy` und die volle `pytest`-Suite (inkl. Phase-53-Bugfixes) laufen grün.

* **Ziel-Tests:** `tests/test_mojibake.py`, `tests/test_i18n.py`, `tests/test_phase53c_giant_cell_protection.py` + volle `pytest`-Suite vor Push.

---

### Phase 58 (UI-Überarbeitung & UX-Feinschliff)

> **Status:** `offen` *(Konzept-/Design-Abstimmung mit Nutzer noch ausstehend)*
> **Hintergrund:** Die Benutzeroberfläche soll ganzheitlich überarbeitet werden (visuelle Konsistenz, Layout, Menüs/Toolbars, Dialoge, Lesbarkeit, Dark/Light-Theme-Harmonie und Bedienfluss), ohne die strikten Qt-Performance-Gesetze für 10M-Zeilen-Tabellen (feste Zeilenhöhe, `PageCache` `< 1 µs`, kein `ResizeToContents`, kein `pyarrow` in `ui/`) aufzuweichen.
> **Relevante Dateien:**
> * `src/csv_editor/ui/main_window.py`, `src/csv_editor/ui/_main_window_actions.py`
> * `src/csv_editor/ui/table_view.py`, `src/csv_editor/ui/table_model.py`, `src/csv_editor/ui/_header_row_bar.py`
> * `src/csv_editor/ui/formula_bar.py`, `src/csv_editor/ui/splash.py`, `src/csv_editor/ui/workers.py`
> * `src/csv_editor/ui/dialogs/` *(insbesondere `_widgets.py`, `import_wizard.py`, `export_dialog.py`, `jagged_repair_dialog.py`, `find_replace.py`, `settings_dialog.py`, `autofilter.py`, `sort_dialog.py`, `standard_filter_dialog.py`, `mass_ops.py`, `mojibake_repair.py`, `python_calc.py`, `recipe_panel.py`)*
> * `src/csv_editor/crash_log.py` *(Crash-Recovery-Sentinel & rotierendes Runtime-Errorlog)*
> * `src/csv_editor/engine/_giant_cell_guards.py` *(Obergrenze für Polars-Quote-Prescan)*
> * `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`

* **Aufgaben:**
  1. **UI-/UX-Bestandsaufnahme & Zielbild:** Gemeinsam mit dem Nutzer die Schwerpunkte festlegen (u. a. Hauptfenster-Layout, Toolbar/Menü-Struktur, Tabellen- & Header-Darstellung, Formelleiste, Statusleiste, Dialog-Ergonomie, Icons/Typografie/Abstände, Light-/Dark-Mode-Kontraste, Keyboard-Workflows).
  2. **Strukturierte Umsetzung in klaren Teilpaketen:** Vereinbarte UI-Verbesserungen modular umsetzen (geteilte Styles/Widgets in `ui/dialogs/_widgets.py` bzw. eigenem Styling-Helper, konsequente i18n-Pflege in `de.json`/`en.json`, sicheres HTML-Escaping über `_text_safety.py`).
  3. **Ganze Tabelle per Klick oben links markieren (Corner-Button wie in LibreOffice Calc / Excel):**
     * Klick auf die obere linke Eck-Schaltfläche zwischen Zeilennummern-Header und Spaltenheader (bzw. links neben `_header_row_bar.py`) ruft das bestehende `selectAll()` auf und markiert die gesamte reale CSV-Tabelle (ohne nachgelagerte Phantom-Zeilen/-Spalten) inkl. klarer visueller Hervorhebung/Hover-Zustand und Barrierefreiheits-Tooltip (`de.json`/`en.json`).
  4. **Menüpunkt „View“ / „Ansicht“ in „Settings“ / „Einstellungen“ umbenennen:**
     * Das Top-Level-Menü `menu.view` in `src/csv_editor/ui/_main_window_actions.py` (`&View` / `&Ansicht` in `en.json`/`de.json`) passend zu seinem tatsächlichen Inhalt (u. a. Speichermodus, Zahlenformat und weitere Einstellungen) in **Settings** / **Einstellungen** umbenennen (inkl. konsistenter Key-/Tooltip-/Test-Anpassung).
  5. **OOM-/Crash-Recovery-UX, Eco-Retry & Runtime-Errorlog:**
     * *Import-Crash-Sentinel (`pending_import.json`):* Vor jedem Import eine kleine Sentinel-Datei (`path`, `memory_mode`, `backend`, `timestamp`, `pid` + `flush`/`fsync`) im User-State-Ordner schreiben und bei normalem Ende (Erfolg, Abbruch, abgefangener Fehler) löschen. Erkennt `MainWindow` beim nächsten Start eine liegengebliebene Sentinel-Datei einer nicht mehr laufenden PID (z. B. nach hartem Polars-Rust-Abort `0xC0000409`, Windows-OOM oder Linux-OOM-Killer `SIGKILL`), erscheint ein kompakter Recovery-Dialog (kurzer Hinweis: *„…unerwartet beendet — vermutlich wegen einer beschädigten CSV.“*) mit den Aktionen **„Im sparsamen Eco-Modus öffnen“**, **„Struktur-Reparatur öffnen…“** und **„Ignorieren“**.
     * *Eco-Retry bei abgefangenen Speicherfehlern:* In `MainWindow._on_import_failed()` bei `MemoryError`/`ArrowMemoryError` (wenn `memory_mode != "eco"`) direkt einen Button **„Im Eco-Modus erneut versuchen“** anbieten.
     * *Prescan-Obergrenze kappen:* In `_giant_cell_guards.prescan_utf8_quote_safety()` die Aktivierungsschwelle deckeln (z. B. `min(128 MiB, max(64 MiB, headroom // 12))`), damit defekte mittelgroße Dateien (~150–250 MiB mit offenem Quote) auf 4–16-GB-Systemen den Prescan nicht überspringen.
     * *Persistentes Runtime-Errorlog & Menü-Zugang:* Ergänzend zu `crash.log` in `crash_log.py` ein rotierendes Runtime-Errorlog (`app.log` via `RotatingFileHandler`, `WARNING`/`ERROR` inkl. abgefangener Worker-/Import-/Export-Fehler) anbinden und im Menü **Hilfe** eine Aktion **„Log-Ordner öffnen“** bereitstellen.
  6. **Verifikation & Performance-Check:** Sicherstellen, dass Scroll-/Repaint-Performance auf großen Tabellen unverändert flüssig bleibt und alle UI-/Dialog-Tests grün laufen.

* **Akzeptanzkriterien:**
  1. Zielbild und priorisierte UI-Anpassungen sind dokumentiert und vom Nutzer bestätigt.
  2. Alle vereinbarten UI-Überarbeitungen sind konsistent für Light- und Dark-Mode sowie DE/EN (`de.json`/`en.json` 1:1 synchron) umgesetzt.
  3. Klick auf die obere linke Eck-Schaltfläche markiert die gesamte reale Tabelle (analog `Ctrl+A` / `selectAll()`, ohne Phantom-Zeilen/-Spalten), auch bei eingeblendeter editierbarer Header-Zeile.
  4. Eine nach hartem Prozessabbruch liegengebliebene `pending_import.json` löst beim nächsten Start zuverlässig den Eco-/Reparatur-Recovery-Dialog aus (und wird nach Abschluss bereinigt); abgefangene `MemoryError` bieten im Nicht-Eco-Modus direkten Eco-Retry; `app.log` protokolliert `WARNING`/`ERROR`-Ereignisse mit Rotation und ist über *Hilfe → Log-Ordner öffnen* erreichbar.
  5. Keine Verletzung der Architektur-Gesetze (`ui/` bleibt `pyarrow`-frei, `engine/` bleibt `PySide6`-frei, feste Zeilenhöhe `22 px`, kein `ResizeToContents`, keine blockierenden Main-Thread-Scans).
  6. `uv run --extra dev ruff check .`, `uv run --extra dev mypy` und volle `pytest`-Suite laufen grün.

* **Ziel-Tests (während Entwicklung):**
  * `tests/test_ui_table_and_clipboard.py`
  * `tests/test_phase40e_ui_and_responsiveness.py`
  * `tests/test_phase41_startup_and_packaging.py`
  * `tests/test_phase49_editable_header_and_autofilter.py`
  * `tests/test_phase50d_ui_and_header_safety.py`
  * `tests/test_phase52f_ui_and_dialogs.py`
  * `tests/test_phase53c_giant_cell_protection.py`
  * `tests/test_i18n.py`
* **Abschluss-Check (am Ende von Phase 58):** `uv run --extra dev ruff check .`, `uv run --extra dev mypy`, volle Suite `uv run --extra dev pytest`, danach Status von Phase 58 auf `abgeschlossen` setzen.

---

### Phase 59 (Formel-Überarbeitung: Spalten-Formel-Assistent, Rückbau von Zellformeln & Audit-Bugfixes)

> **Status:** `abgeschlossen` *(59a–59d `abgeschlossen`; Entscheidungstor 59d: Option **(b)** — gezielte Polars-Optimierung in `_formula_agg.py` umgesetzt, Rust-Crate bewusst verworfen)*
> **Hintergrund:** Das Formel-Audit hat sowohl kritische Engine-Bugs (insbesondere den 89-MB-AST-OOM-Absturz bei `DATE()`, Typ-Paritätsfehler und `.to_list()`-Fehler-Fallback — bereits in **59a** behoben) als auch fundamentale UX-/Komplexitätsprobleme gespeicherter Live-/F9-Zellformeln aufgedeckt (widersprüchliche Recalc-Regeln, stille Bezugsfehler nach Sortieren/Strukturänderungen, unsichtbare 10.000er-Einfriergrenze, CSV-Export-Überraschung). Da Nutzer auf großen CSVs fast ausschließlich zeilenweise Spalten-Ableitungen und ID-Abgleiche berechnen und anschließend als CSV exportieren, baut Phase 59 das Alt-System gespeicherter Zellformeln sauber zurück und ersetzt es durch einen klaren, 10M-Zeilen-festen **Formel-Assistenten (Spalten-Berechnung → immer sofort feste Werte)** mit vertrauter DE/EN-LibreOffice-Syntax.
> **Relevante Dateien:**
> * `src/csv_editor/engine/_calc_compiler.py`, `src/csv_editor/engine/_formula_dates.py`, `src/csv_editor/engine/_formula_agg.py`, `src/csv_editor/engine/numbers.py`, `src/csv_editor/engine/formulas.py`, `src/csv_editor/engine/calc_parser.py`
> * `src/csv_editor/engine/_expression_ops.py`, `src/csv_editor/engine/_lifecycle.py`, `src/csv_editor/engine/csv_engine.py`, `src/csv_editor/engine/_arrow_utils.py`
> * `src/csv_editor/engine/_autofill.py`, `src/csv_editor/engine/_editing.py`, `src/csv_editor/engine/_cell_shift.py`, `src/csv_editor/engine/_columns.py`, `src/csv_editor/engine/_ops_find_replace.py`, `src/csv_editor/engine/_giant_cell_guards.py`, `src/csv_editor/engine/jagged_repair.py`
> * `src/csv_editor/engine/_formula_recalc.py` *(wird in 59b zurückgebaut/entfernt)*
> * `src/csv_editor/engine/user_config.py`, `src/csv_editor/engine/recipe.py`
> * `src/csv_editor/ui/table_model.py`, `src/csv_editor/ui/table_view.py`, `src/csv_editor/ui/formula_bar.py`
> * `src/csv_editor/ui/main_window.py`, `src/csv_editor/ui/_main_window_actions.py`
> * `src/csv_editor/ui/dialogs/python_calc.py` *(bzw. dedizierter `formula_wizard.py`)*, `src/csv_editor/ui/dialogs/settings_dialog.py`
> * `src/csv_editor/locales/de.json`, `src/csv_editor/locales/en.json`

* **Verbindliche Design-Entscheidungen (abgestimmt):**
  * **Keine gespeicherten Zellformeln, kein `F9`:** Jede Zelle im Grid speichert ausschließlich reine Datenwerte (100 % CSV-Wahrheit). Formeln erzeugen **immer sofort feste Werte** — kein Dirty-State, kein Reference-Invalid, keine kaputten Bezüge beim Sortieren/Filtern/Spalten-Einfügen, kein Export-Schock.
  * **Rückbau statt Altlasten:** Der bisherige Zellformel-/Recalc-Unterbau (`_formula_recalc.py`, `_formulas`-Dicts, `F9`-Button, `_known_formulas`/`_page_formulas`) wird in 59b sauber zurückgebaut.
  * **Eigenes Menü „Formeln“ → Formel-Assistent:** Für **alle** Nutzer sichtbar (völlig unabhängig vom experimentellen Python-/Polars-Opt-in), mit DE/EN-LibreOffice-Formelsyntax, sprachabhängigen 1-Klick-Vorlagen (u. a. ID-Häufigkeit *„Wie oft kommt diese ID vor?“* & Existenzprüfung *„Kommt dieser Wert in Spalte X vor?“*), **Hybrid-Vorschau** (Live-Syntax-Check in < 1 ms schaltet `[Anwenden]` sofort frei; schnelle zeilenweise Formeln zeigen automatische 20-Zeilen-Vorschau mit den **tatsächlich referenzierten Eingabespalten**; teure Ganzspalten-Lookups auf großen Tabellen nutzen statt automatischem 10M-Scan einen expliziten **`[Vorschau berechnen]`**-Button) und **klartextlichen Fehlermeldungen** statt kryptischem `#VALUE!`.
  * **Immer reale (ungefilterte) Tabelle als Basis für Ganzspaltenbezüge (`$A:$A`):** `ZÄHLENWENN`, `SUMMEWENN`, `MITTELWERTWENN`, `SUMME($A:$A)` und absolute Zellbezüge (`$A$1`) beziehen sich **immer auf alle Zeilen der gesamten Tabelle** — identisch in Vorschau und Ausführung (100 % Excel-/LibreOffice-Parität). Die Checkbox *„Nur auf sichtbare Zeilen anwenden“* (`only_visible`) steuert ausschließlich, in *welche* Zeilen geschrieben wird.
  * **Freundlicher „Formel erkannt“-Hinweis bei `=...` im Grid:** Tippt ein Nutzer `=...` in eine Zelle (nicht bei Paste/Auto-Fill und nicht beim Nachbearbeiten bereits mit `=` beginnender Texte/Trenner wie `===`), fragt ein einmalig dauerhaft abschaltbarer Dialog: *„Sieht aus, als würdest du eine Formel schreiben — Formel-Assistent öffnen?“* → **`[Formel-Assistent öffnen]`** (übernimmt Eingabe) | **`[Als Text speichern]`** (speichert wörtlich `"=..."`) + `[ ] Nicht wieder anzeigen` (in Einstellungen rücksetzbar).
  * **Strikte Zeilen-Semantik & transparente Fehlerbehandlung pro Zeile:** Spalten-Formeln gelten immer für die aktuelle Zeile (plus echte O(N)-Ganzspalten-Lookups wie `$A:$A`); zeilenübergreifende relative Zell- **und** Bereichsbezüge (`=A2 - A1`, `=SUMME(A1:A5)`, `=SUMME(A$1:A1)`, `=ZÄHLENWENN(A1:A100; A1)`) werden **vor** dem Compiler mit klarer Fehlermeldung abgewiesen statt still `0` zu berechnen oder in einen O(N²)-Skalar-Fallback zu fallen. Bei Fehlern in einzelnen Zeilen (z. B. Division durch 0) wählt der Nutzer im Assistenten zwischen **„Leer lassen (Zahlentyp erhalten)“** *(Standard — verhindert Typ-Degradierung & spätes 10M-Sidecar-Widening)* und **„Fehlercode schreiben (`#DIV/0!`, …)“**; am Ende wird immer die genaue Fehleranzahl gemeldet.

* **Aufgaben:**
  1. **59a – Kritische Formel-Engine-Bugfixes, OOM-Schutz & Parität (`abgeschlossen`):**
     * *OOM-Fix — konsequentes AST-Staging & Komplexitäts-Guard im `FormulaCompiler`:* Gestufte Precompute-Stages für zusammengesetzte `pl.Expr`-Ausdrücke (`DATE(...)`, `build_parse_calc_date_expr()`, `build_parse_float_expr()`, Vergleiche/Arithmetik) plus harter AST-Größen-Guard.
     * *Skalar-/Compiler-Parität & Calc-Semantik:* `_unify_branch_kinds` bei `allow_string_coercion=False`, `=COUNTA(1/0)` → `1`, `=""=0` / `="0"=0` → `False`, einheitliche führende Leerzeichen vor `=`.
     * *Präzises Formel-Cleanup, Zero-Copy-Fehler-Merge & Import-Diagnostik:* `replace_all` / `delete_cells_shift` bereinigt; Zero-Copy-Fehler-Merge via `pl.when(err.is_not_null()).then(err).otherwise(...)` in `eval_batch_polars_series()`; toten Zweig `phys_to_base_vrow` entfernt; `ImportDiagnostics.formula_error_cell_count` in `main_window.py` angezeigt.
  2. **59b – Rückbau gespeicherter Zellformeln, strikte Zeilen-Semantik, echte O(N)-OOC-Lookups & Fehler-Policy (`abgeschlossen`):**
     * *Vollständiger Rückbau des Zellformel-/Recalc-Systems (bewusster Vertragsumbau):* `_formula_recalc.py` entfernen; `_formulas`, `_formula_errors`, `_stale_formulas_by_snap`, `_last_recalc_info`, `cleared_formula_cells_out` (in `_giant_cell_guards.py`), das veraltete `UserConfig.formula_manual_recalc_notice_shown` (in `user_config.py` & `settings_dialog.py`, beim Laden alter `config.json` fehlertolerant ignoriert) und die obsoleten Zellformel-Fassadenmethoden (`fetch_page_formulas`, `fetch_page_with_formulas`, `has_cell_formulas`, `active_formula_count`, `get_last_recalc_summary`, `get_recalc_updates_for_snapshot`, `recalculate_formulas`, `get_cell_formula`, `get_cell_formula_error`, inkl. `fetch_page_bundle`-Formelanteil) aus `CsvEngine`, `_lifecycle.py`, `_editing.py`, `_autofill.py`, `_cell_shift.py`, `_columns.py`, `_ops_find_replace.py`, `_giant_cell_guards.py`, `_arrow_utils.py`, `jagged_repair.py`, `user_config.py`, `settings_dialog.py`, `table_model.py`, `table_view.py`, `formula_bar.py`, `main_window.py`, `_main_window_actions.py` und `workers.py` sauber entfernen (`set_cells`, `fill_selection`, `auto_fill`, `fill_right_columns` behandeln `=...` fortan ausschließlich als normale Werte/Text; `tests/test_phase47_formula_recalc.py` entfernen und alle betroffenen Bestands-Tests — u. a. `test_phase59a_formula_bugfixes.py`, `test_phase52e_ops_ooc_and_storage.py`, `test_phase24_find_replace_selection.py`, `test_phase34c_viewport_optimizations.py`, `test_phase40e_ui_and_responsiveness.py`, `test_phase50f_beta_scope_and_ui.py` — auf das neue Modell umstellen). *(Bewusst erhalten bleiben `ExportConfig.sanitize_formulas` sowie `ImportDiagnostics.formula_error_cell_count` + `importers/spreadsheet.py` für XLSX/ODS-Import-Diagnostik.)*
     * *Abwärtskompatible Recipe-Behandlung (`recipe.py`):* `formula_column` / `expression_column` um optionales `error_policy: "null" | "error_code"` (Default `"null"`) erweitern; bestehende `.csvrecipe.json`-Dateien mit historischem `auto_fill.source_formulas` beim Replay eindeutig auf `apply_expression_column` abbilden (sofern ganzspaltig ab Zeile 0) oder andernfalls mit klarer Migrations-Fehlermeldung abbrechen (**niemals** still ignorieren, um stille Datenfehler in `csv-editor run` auszuschließen).
     * *Strikte Zeilen-Semantik & Skalar-Fallback-Guard (vor `try_compile`):* Dedizierte Vorab-Validierung im Spaltenmodus (`source_row=None`), deren Fehler **nicht** von `try_compile()` verschluckt werden:
       * Relative `CellRefNode`s **und** relative `RangeRefNode`s prüfen: unterschiedliche Zeilennummern (`=A2 - A1`, `=A2 + SUMME(B1:D1)`) sowie mehrzeilige relative Bereiche (`=SUMME(A1:A5)`, `=SUMME(A$1:A1)`, `=ZÄHLENWENN(A1:A100; A1)`) mit klarer lokalisierter Fehlermeldung abweisen (*„Zeilenübergreifende Bezüge (`A2` vs. `A1` / `A1:A5`) werden nicht unterstützt — Formeln gelten immer pro Zeile“*).
       * Konsistente Einzelreferenz-Auflösung (z. B. `=A5 * 1,19` bindet die aktuelle Zeile konsistent ohne Zeilen-Offset); auf großen Tabellen (`> 100.000` Zeilen) nicht-vektorisierbare O(N²)-Skalar-Fallbacks klar abweisen statt stundenlang laufen zu lassen.
     * *Konsistente ungefilterte Basis für Ganzspaltenbezüge (`$A:$A`, `$A$1`):* Sowohl `apply_expression_column_op()` (unabhängig von `only_visible`) als auch `preview_expression_op()` werten Ganzspalten-/Absolutbezüge stets gegen die **reale, ungefilterte Tabelle** aus (100 % Excel-/LibreOffice-Parität). Die Vorschau zeigt weiterhin die ersten 20 *aktuell sichtbaren* Zeilen, sodass Vorschau und Ergebnis auch bei aktivem Filter exakt übereinstimmen.
     * *Echter O(N)-OOC-Join für Ziel-5-Spaltenabgleiche (`_formula_agg.py`):* Im High-Cardinality-Spill-Pfad von `ConditionalAggLookup` das bisherige batch-weise Re-Scanning von `agg_ipc_path` (153× komplettes Disk-Read bei 10M Zeilen) beseitigen und durch einen einmaligen Streaming-/Partition-Join (echtes O(N) Disk-I/O, `CancelToken`-abbrechbar) ersetzen. ID-Häufigkeit (`=ZÄHLENWENN($A:$A; A1)`) und Existenzprüfung in einer anderen Spalte (`=ZÄHLENWENN($B:$B; A1) > 0`, `=WENN(ZÄHLENWENN($B:$B; A1) > 0; "Ja"; "Nein")`) bei niedriger & hoher Kardinalität absichern.
     * *Fehler-Policy pro Zeile, Schema-Stabilität & Fehler-Telemetrie (`_expression_ops.py` & `CsvEngine`):* Optionalen Parameter `error_policy: Literal["null", "error_code"] = "null"` in `apply_expression_column_op()` / `preview_expression_op()` / `CsvEngine.apply_expression_column()` ergänzen und `ExpressionRunStats` (`row_count`, `error_count`, `first_error_row`, `first_error_code`, `first_error_detail`, `vectorized`) über `CsvEngine.last_expression_stats` bereitstellen (Rückgabetyp `TableSnapshot` bleibt unverändert!).
       * `error_policy="null"` maskiert erst am finalen Output (`err_expr` **nach** `WENNFEHLER`/`ISTFEHLER`) fehlerhafte Einzelzeilen nativ zu `None`; bei `"error_code"` erfolgt Zero-Copy-Polars-Merge als `pl.String`.
       * Spätes 10M-Sidecar-Widening vermeiden: auch bei komplett leerem/`Null`-Batch 0 (z. B. `only_visible=True` oder alle ersten 65k Zeilen fehlerhaft) sowie bei `Int64`/`Float64`-Wechsel über Batches den Zieldatentyp stabil festlegen (statt Blind-Cast auf `Int64`/`large_string` mit spätem Voll-Rewrite).
       * `first_error_detail` im vektorisierten Pfad ohne zweiten 10M-Full-Scan bestimmen (lokale Diagnose nur ohne teure Range-Rescans bzw. aus Fehlercode + Zeilenkontext).
  3. **59c – Eigenes Menü „Formeln“, Formel-Assistent mit Hybrid-Vorschau, Klartext-Fehlern & „Formel erkannt“-Dialog (`abgeschlossen`):**
     * *Eigenes Menü „Formeln“ & verschlankte Eingabeleiste:* Neues Top-Level-Menü **„Formeln“** (mit *Formel-Assistent…* (`Strg+E`), Schnell-Einstiegen *Häufigkeit zählen…* — vorbefüllt mit der **aktuell selektierten Spalte** — und *Mit anderer Spalte abgleichen…* — mit 2-Spalten-Auswahl/Vorbelegung statt statischem `$A:$A`-Dummy — sowie optionalem Modus für Python/Polars nur bei aktiviertem Experimental-Opt-in). `FormulaBar` zur schlanken Zell-Eingabeleiste ohne `F9`-Button vereinfachen und einen prominenten **`fx Formel-Assistent…`**-Button für alle Nutzer sichtbar machen (ohne Python-/Polars-Begriffe im Standardmodus!).
     * *Formel-Assistent-UI (für Nicht-Programmierer):*
       * Calc-Modus immer als Standard und ohne Python-Opt-in nutzbar (`Polars`/`Python` erscheinen nur, wenn `enable_python_code_expressions=True`); anklickbare Spaltenliste (`A1: Spaltenname`, ohne Fokus-Klau beim Zusammenbauen); kompakte, **sprachabhängige** 1-Klick-Vorlagen (DE mit `;` & deutschen Funktionsnamen, EN mit `,` & englischen Namen, vorbefüllt mit aktueller Spalte: *Spalten verketten*, *Wochentag / Kalenderwoche*, *WENN-Bedingung*, *Wie oft kommt diese ID vor?*, *Kommt Wert in anderer Spalte vor?*).
       * **Hybrid-Vorschau statt 10M-Scan beim Tippen:**
         * Live beim Tippen (< 1 ms, 0 Daten-Reads) läuft ausschließlich der Syntax- & Regel-Check → **`[Anwenden]`** wird sofort aktiv, sobald die Formel gültig ist (kein toter grauer Button, kein Focus-Out-Zwang, kein versehentlicher Doppel-Scan).
         * Schnelle zeilenweise Formeln aktualisieren die 20-Zeilen-Vorschau automatisch nach kurzem Debounce (~250 ms).
         * Enthält die Formel Ganzspalten-Lookups/-Aggregate (`$A:$A`, `ZÄHLENWENN`/`SUMMEWENN`/`MITTELWERTWENN`, `SUMME(A:A)`) auf großen Tabellen (`> 100.000` Zeilen), startet **kein** automatischer Scan, sondern ein expliziter **`[Vorschau berechnen]`**-Button (plus `Enter` im Feld). Bei aktivem Filter erscheint ein kompakter 1-Zeilen-Hinweis, dass `$A:$A` immer über alle Zeilen der gesamten Tabelle zählt.
         * **Aussagekräftige Vorschau-Spalten:** Bei „Neue Spalte“ zeigt die 20-Zeilen-Vorschau die **tatsächlich referenzierten Eingabespalten** (z. B. bis zu 4 Spalten) + Ergebnisspalte statt immer nur Spalte A. Bei reinen Konstant-/Gesamtaggregat-Formeln (z. B. `=SUMME(C:C)`) zeigt eine kompakte Ergebnis-Karte den Gesamtwert + Hinweis, dass jede Zeile denselben Wert erhielte.
       * **Klartextliche, hilfreiche Fehlermeldungen** pro fehlerhafter Vorschauzeile (z. B. *„Division durch 0 — Tipp: `WENNFEHLER(...; 0)`“*, *„Text ‚abc‘ ist keine Zahl“*, *„Unbekannte Funktion ‚SVERWEIS‘ — für Existenzprüfungen nutze die Vorlage ‚Mit anderer Spalte abgleichen‘“*, *„Zeilenübergreifende Bezüge (`A2` vs. `A1`) werden nicht unterstützt“*) statt bloßem `#VALUE!`.
       * Auswahl **„Bei Rechenfehlern in einzelnen Zeilen“**: *Leer lassen (Standard — Zahlentyp erhalten)* vs. *Fehlercode schreiben (`#DIV/0!`, …)*; nach dem Lauf klare, gut sichtbare Rückmeldung aus `engine.last_expression_stats` (*„Spalte ‚Marge‘ berechnet — 1.243 Zeilen hatten einen Rechenfehler und wurden leer gelassen (erster Fehler in Zeile 42: Division durch 0)“*).
     * *„Formel erkannt“-Dialog im Grid:* Ausschließlich bei manueller Einzelzell-Eingabe (Inline-Editor oder `FormulaBar`), die mit `=` beginnt (NICHT bei `Ctrl+V`-Paste, Auto-Fill, bereits zuvor mit `=` beginnenden Zellen oder offensichtlichen Text-/Trennmarkern wie `===`), erscheint — sofern `UserConfig.prompt_formula_wizard_on_equals` (`True` per Default) aktiv ist — ein kompakter Dialog: *„Sieht aus, als würdest du eine Formel schreiben — Formel-Assistent öffnen?“* → **`[Formel-Assistent öffnen]`** (verwirft Zelleingabe, normalisiert ggf. Zeilenbezüge der aktuellen Zeile und öffnet den Assistenten mit vorausgefüllter Formel) | **`[Als Text speichern]`** (speichert wörtlich `"=..."`) + Checkbox **`[ ] Nicht wieder anzeigen`** (dauerhaft in `UserConfig`; Reset-Button *„Alle ausgeblendeten Hinweise zurücksetzen“* in `SettingsDialog`).
     * *i18n:* `de.json` und `en.json` 1:1 synchron pflegen und verwaiste `F9`/Recalc-Schlüssel bereinigen.
  4. **59d – 10M-Zeilen-Benchmark & Architektur-Entscheidungstor (`abgeschlossen`):**
     * *Strukturierte Messmatrix (auf Basis des korrigierten O(N)-OOC-Joins und stabilen Sidecar-Schemas aus 59b, inkl. Sidecar-Schreiben, Warm- & Cold-Cache, Median & Worst-Case):* Reproduzierbare Messungen für **100k / 1M / 5M / 10M Zeilen** (Latenz, Peak-RSS, Temp-Disk) im `eco`- und `auto`-Profil für: (1) numerische Formel (`=A1*1,19`), (2) String-Zahlen-Parsing, (3) Datumsformel (`=YEAR(...)`, `=DATE(...) = ...`), (4) Fehler-Batches (`error_policy="null"` vs. `"error_code"`, inkl. leerem Batch 0 & `Int`/`Float`-Mix), (5) Ziel-5-Abgleiche (`=ZÄHLENWENN($A:$A; A1)` & Existenz in Spalte B bei niedriger & hoher Kardinalität) und (6) Abbruch per `CancelToken`.
     * *Bewusste Folgeentscheidung mit dem Nutzer:* Auf Basis der realen Messwerte entscheiden: **(a) Alles so lassen**, **(b) weitere gezielte Polars-/Formel-Optimierungen bzw. Umfang kürzen**, oder **(c) nur bei nachweisbarem, nicht in Polars lösbarem Hotspot ein kleines Rust-Crate (`PyO3` + `arrow-rs`)** gegen den CI-/Packaging-Aufwand abwägen.

* **Akzeptanzkriterien:**
  1. **59a (`abgeschlossen`):** `=DATE(2024; 1; 1) = "2024-01-01"`, `=DATE(2024; 1; 1) + 1`, `=YEAR(DATE(2024; 1; 1))` und `=DAYS(DATE(2024; 3; 1); DATE(2024; 2; 1))` kompilieren linear ohne OOM-Risiko; Parität für `IFERROR`/`COUNTA`/`=""=0`, Zero-Copy-Fehler-Merge und `formula_error_cell_count`-Anzeige sind verifiziert.
  2. **59b (`abgeschlossen`):** Gespeicherte Zellformeln, `_formula_recalc.py` und `F9`-Recalc sind vollständig zurückgebaut; zeilenübergreifende Zell- & Bereichsbezüge (`=A2 - A1`, `=SUMME(A1:A5)`, `=ZÄHLENWENN(A1:A100; A1)`) liefern vor dem Compiler eine klare Fehlermeldung ohne Skalar-Fallback; Ganzspaltenbezüge (`$A:$A`) rechnen in Vorschau und Ausführung identisch über die reale ungefilterte Tabelle; `error_policy="null"` greift erst nach `WENNFEHLER`/`ISTFEHLER`, erhält auf 10M Zeilen den Spaltentyp ohne spätes Sidecar-Widening und liefert den exakten `error_count` ohne zweiten Full-Scan; Ziel-5-Abgleiche (`ZÄHLENWENN($A:$A; A1)` & Existenz in Spalte B) laufen auch bei hoher Kardinalität im OOC-Fall in echtem O(N) Disk-I/O und abbrechbar; historische `auto_fill.source_formulas`-Rezepte werden sauber migriert oder explizit mit Fehler abgewiesen (kein stilles Ignorieren).
  3. **59c (`abgeschlossen`):** Das eigene Menü „Formeln“ (inkl. Spalten-vorbefüllten Schnell-Einstiegen) und der `fx Formel-Assistent…`-Button sind für alle Nutzer (auch ohne Python-Opt-in) sichtbar; Live-Syntax-Check schaltet `[Anwenden]` sofort frei; Hybrid-Vorschau zeigt bei „Neue Spalte“ die referenzierten Eingabespalten (und bei Ganzspalten-Lookups auf großen Tabellen einen expliziten `[Vorschau berechnen]`-Button statt 10M-Scan beim Tippen); Konstant-Aggregate (`=SUMME(C:C)`) werden als Gesamtwert-Hinweis angezeigt; die 20-Zeilen-Vorschau zeigt Klartext-Fehlermeldungen statt bloßem `#VALUE!`; die sprachabhängigen 1-Klick-Vorlagen funktionieren; das Eintippen von `=...` im Grid zeigt den dauerhaft abschaltbaren „Formel erkannt“-Dialog (mit Reset-Button in den Einstellungen, ohne Fehltrigger bei Paste/`===`/bestehenden `=`-Texten) und speichert bei Ablehnung wörtlich `"=..."`.
  4. **59d (`abgeschlossen`):** Vollständige Messmatrix (100k / 1M / 5M / 10M Zeilen, Latenz + Peak-RSS + Temp-Disk inkl. Sidecar-Write, Warm/Cold) über `tools/benchmark_formulas_59d.py` erstellt; bewusste Folgeentscheidung **(b)** (gezielte Polars-Optimierung in `_formula_agg.py`: 12-MB-In-RAM-Join-Cap + verlustfreier ID-Fast-Path + SIMD-Vorfilter; 10M `auto` High-Cardinality-`COUNTIF` von 62 s / 2,97 GB auf 24–30 s / 2,05 GB und `eco` Peak-RSS auf 646–683 MB gesenkt; kein Rust-Crate nötig) dokumentiert und verifiziert.
  5. `engine/` bleibt `PySide6`-frei, `ui/` bleibt `pyarrow`-frei, `de.json`/`en.json` bleiben 1:1 synchron; `uv run --extra dev ruff check .`, `uv run --extra dev mypy` und volle `pytest`-Suite laufen grün.

* **Ziel-Tests (während Entwicklung):**
  * **59a (`abgeschlossen`):** `tests/test_formulas_and_python.py`, `tests/test_phase34e_calc_functions.py`, `tests/test_phase40c_formulas_dates_agg_recipe.py`, `tests/test_phase50c_formulas_and_shift.py`, `tests/test_phase52d_formulas_and_expressions.py`, `tests/test_phase55_audit_bugfixes.py`
  * **59b (`abgeschlossen`):** `tests/test_formulas_and_python.py`, `tests/test_phase34e_calc_functions.py`, `tests/test_phase40c_formulas_dates_agg_recipe.py`, `tests/test_phase50c_formulas_and_shift.py`, `tests/test_phase52d_formulas_and_expressions.py`, `tests/test_phase23_autofill_series.py`, `tests/test_recipe_and_codegen.py`, `tests/test_phase59b_formula_overhaul.py`
  * **59c (`abgeschlossen`):** `tests/test_ui_table_and_clipboard.py`, `tests/test_user_config.py`, `tests/test_phase50f_beta_scope_and_ui.py`, `tests/test_phase52f_ui_and_dialogs.py`, `tests/test_visual_and_e2e.py`, `tests/test_i18n.py`, `tests/test_phase59c_formula_wizard_ui.py`
  * **59d (`abgeschlossen`):** `tests/test_memory_and_scale.py`, `tests/test_phase31_security_and_benchmark.py`, `tests/test_phase32_ooc_and_performance.py`, `tests/test_phase59d_formula_benchmark.py`
  * *(Neue gezielte Regressionstests ergänzen für: Abweisen zeilenübergreifender Zell- & Bereichsbezüge `=A2 - A1` / `=SUMME(A1:A5)` / `=ZÄHLENWENN(A1:A100; A1)`, ungefilterte `$A:$A`-Konsistenz zwischen Vorschau und Ausführung bei aktivem Filter, echten O(N)-OOC-Join bei hoher Kardinalität, `error_policy="null"` vs. `"error_code"` inkl. `WENNFEHLER`-Vorrang / All-Null-Batch-0 / `Int`/`Float`-Stabilität / `error_count`, Hybrid-Vorschau mit referenzierten Eingabespalten & explizitem Vorschau-Button bei Ganzspalten-Lookups, Konstant-Aggregat-Hinweis, Klartext-Fehlermeldungen, „Formel erkannt“-Dialog inkl. Nicht-Trigger bei `===`/bestehendem `=`-Text & `UserConfig`-Reset.)*
* **Abschluss-Check (am Ende von Phase 59):** `uv run --extra dev ruff check .`, `uv run --extra dev mypy`, volle Suite `uv run --extra dev pytest`, danach Status von Phase 59 (und 59a–59d) auf `abgeschlossen` setzen.
