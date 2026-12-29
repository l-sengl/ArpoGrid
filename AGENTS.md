# Projekt-Regeln: High-Performance CSV-Editor (Python + PySide6 + Polars + PyArrow)

Du implementierst Komponenten eines Desktop-CSV-Editors für **1M–10M+ Zeilen (bis 5 GB Dateigröße)** unter **Windows, Linux (und künftig macOS)** mit einer hybriden **Dual-Target-Architektur**:
- **Knapper RAM / 8-GB-Rechner (`"eco"`-Profil):** Enges Block-Budget (Richtwert `128 MB`, dynamisch begrenzt am aktuell *verfügbaren* RAM abzüglich OS-Reserve) und sofortiges LZ4-Disk-Spilling; grober Ziel-Richtwert `< 750 MB` Peak-RSS (kein starres Dogma, entscheidend ist sicherer Betrieb ohne OOM-Killer/Swap-Thrashing!).
- **16–32-GB-Workstations & Amazon WorkSpaces mit langsamer Disk (`"auto"` / `"turbo"`-Profil):** **RAM-First (Write-Back)** – dynamisches Budget auf Basis des aktuell *verfügbaren* RAMs (`psutil.virtual_memory().available` abzüglich OS-Sicherheitsreserve, z. B. ~55–65 % in `"auto"`, ~75–80 % in `"turbo"`). Innerhalb des Budgets entstehen **0 Bytes Temp-Disk-Writes**; erst bei Überlauf lagert `TempStore` die ältesten Datenblöcke automatisch LZ4-komprimiert auf echte Disk aus (**Spill-to-Disk**).

Lies vor jeder Änderung gezielt die passende Phase in `IMPLEMENTATION_PLAN.md` und die dort gelisteten `Relevante Dateien` (sowie `src/csv_editor/engine/types.py` und `src/csv_editor/engine/csv_engine.py` gezielt per Symbolsuche, wenn öffentliche Verträge oder Fassaden-Methoden betroffen sind).

---

## 1. Verbindliche Schnittstellen- & Modularitäts-Disziplin (Contract-First!)

- Die Dataclasses in `src/csv_editor/engine/types.py` und die öffentlichen Methodensignaturen von `CsvEngine` in `src/csv_editor/engine/csv_engine.py` sind der **stabile Vertrag** zwischen allen Entwicklungsphasen.
- **Benenne KEINE bestehenden Felder, Klassen oder Methodensignaturen um** und verschiebe keine Paketpfade unter `src/csv_editor/`. Du darfst private Hilfsmethoden (`_...`) und optionale Parameter mit Default-Werten ergänzen.
- **Modularität bewahren:** Hänge neue, umfangreiche Fachlogik nicht direkt an `csv_engine.py` oder `operations.py` an, sondern lagere sie in fokussierte interne Module unter `src/csv_editor/engine/` aus (`CsvEngine` bleibt schlanke Fassade). Erstelle **keine neuen Cross-Module-Imports privater `_...`-Funktionen** – geteilte Hilfsfunktionen gehören in explizite interne Shared-Module.

## 2. Nicht verhandelbare Architektur-Gesetze (NIEMALS brechen!)

1. **KEIN monolithisches Voll-Laden – strikte `65.536`-Zeilen-Block- & Out-of-Core-Architektur:**
   - Nutze **NIEMALS** `pl.read_csv()`, `pl.read_ipc()`, `df.to_pandas()`, `Path.read_text()`, `Path.read_bytes()`, monolithisches `json.loads()` oder unchunktes `.collect()` über alle Spalten der Gesamttabelle im Arbeitsspeicher (auch nicht im Turbo-Modus!).
   - Alle Basis-, Sidecar-, Sort-Run- und RowIndex-Daten werden als unveränderliche Sequenzen fester `RecordBatch`-Blöcke (`BATCH_SIZE = 65_536` Zeilen) über den **Spillable `TempStore`** geschrieben und gelesen (RAM-First bis zum Byte-Budget; Überlauf als LZ4-komprimierte Arrow-IPC-Datei im Session-Temp-Ordner).
   - Polars-Operationen über Millionen Zeilen laufen Batch-für-Batch (je `65_536` Zeilen; beim schnellen Gang-1-Import via `pl.scan_csv(...).collect_batches(chunk_size=65_536, lazy=True)`) mit striktem **Projektions-Pushdown** (immer nur die benötigten Spalten lesen!).
   - Auch **Sortierung und Deduplizierung** dürfen bei großen Text-Keys nicht unbegrenzt `key_frames` im RAM akkumulieren, sondern müssen bei Überschreiten des dynamischen RAM-Budgets Out-of-Core über `TempStore` + **Polars 2.2+ Streaming/Out-of-Core** (`pl.scan_ipc(..., memory_map=False)` mit `maintain_order=True`) laufen. Speicher-Tests und Benchmarks messen **kontinuierlichen Peak-RSS während der Operation**, nicht nur nach `gc.collect()`.

2. **Moderne Polars >= 1.20 / 2.x Syntax & Zero-Copy innerhalb der Engine:**
   - Nutze `pl.String` (NICHT veraltetes `pl.Utf8`), `Series.map_elements` (NICHT `.apply`), `collect_batches(..., lazy=True)` bzw. `collect(engine="streaming")` statt veralteter Flags.
   - **Klare Daten-Grenze:** Reine Python-Listen (`dict[col_id, list[Any]]`) gehören an die **UI-Grenze** (`fetch_page()` / `PageCache`). Engine-interne Bulk-Operationen (Filter, Sort, Dedup, Find/Replace, Text-Ops, vektorisierte Formeln) bleiben möglichst lange in **Arrow-/Polars-Strukturen** statt unnötiger Arrow → Python-Liste → Polars-Roundtrips.

3. **Strikte Trennung GUI vs. Engine, Thread-Sicherheit & Lock-Disziplin:**
   - Unter `src/csv_editor/engine/` und in `src/csv_editor/i18n.py` darf **KEIN `PySide6`** importiert werden (100 % headless per `pytest` und `csv-editor run` nutzbar!).
   - Unter `src/csv_editor/ui/` darf **KEIN `pyarrow`** direkt importiert und **KEIN Voll-Scan auf dem Main-Thread** ausgeführt werden.
   - `VirtualCsvTableModel.data()` darf **NIEMALS** – weder für `DisplayRole` noch für `EditRole` – pro Einzelzelle Disk-I/O, Rust-FFI oder blockierende Engine-Locks auf dem Main-Thread ausführen, sondern liest ausschließlich aus dem reinen Python-`PageCache` (`dict[col_id, list[Any]]`, Seitengröße `PAGE_SIZE = 1_024` Zeilen). Ziel bei Cache-Hit: `< 1 µs`.
   - Alle Operationen > 20 ms laufen asynchron im `QThreadPool` mit `CancelToken` (`threading.Event`) und echtem Fortschritts-Callback (`0..100 %` pro 65k-Batch).
   - **Lock-Disziplin:** Halte `CsvEngine._lock` niemals über langlaufende Batch-Berechnungen, Exporte oder Materialisierungen; arbeite auf einer eingefrorenen Snapshot-Referenz (Copy-on-Write) und halte den Lock nur für den kurzen atomaren State-/Undo-Commit.

4. **TempStore-Kapselung, LZ4, Atomarer Export & Plattform-Kompatibilität:**
   - **Kein Modul außerhalb von `temp_store.py`** darf direkt `pa.OSFile`, `pa.ipc.new_file` oder `pa.ipc.open_file` aufrufen, da logische `.arrow`-Pfade im RAM-First-Modus rein im Arbeitsspeicher existieren können (Ausnahme: explizites `pl.scan_ipc(..., memory_map=False)` auf von `TempStore` bereitgestellten, physisch geflushten Scratch-Dateien mit deterministischem Cleanup).
   - Überschreibe **NIEMALS** eine existierende `.arrow`-Kennung in-place (immer neue Pfade über `TempStore.next_path()`). Physisch gespillte `.arrow`-Dateien nutzen `pa.ipc.IpcWriteOptions(compression="lz4")` (erhält O(1)-Batch-Seeking und spart ~60–80 % Disk-I/O) sowie verwaltete `pa.OSFile`-Handles (kein `mmap` wegen Windows `[WinError 32]`), die vor jedem `unlink()` deterministisch geschlossen werden. Unter Linux darf Disk-Spilling (`TempStore` & `POLARS_TEMP_DIR`) nicht auf ein RAM-basiertes `tmpfs` (`/tmp`) fallen, wenn echte Disk (`/var/tmp` / `~/.cache/ArpoGrid/tmp`) verfügbar ist. Gebe niemals lebende PyArrow-Buffer bis in die UI-Schicht weiter.
   - CSV-Exporte schreiben **immer atomar** in eine temporäre `.part`-Datei im Zielordner mit anschließendem `os.replace()`, niemals direkt trunkierend auf die Zieldatei.
   - Setze `csv.field_size_limit(min(sys.maxsize, 2_147_483_647))` – `sys.maxsize` allein wirft auf 64-Bit-Windows einen `OverflowError`!

5. **Fehlertoleranz beim CSV-Lesen (LibreOffice-Prinzip):**
   - Ein CSV-Import darf **NIEMALS** wegen ungültiger Byte-Sequenzen abbrechen: nutze `errors="replace"` (erzeugt `\ufffd` / `U+FFFD` Platzhalterzeichen wie LibreOffice).
   - Unterstütze `\r\n`, `\n`, `\r` sowie gemischte Zeilenenden in derselben Datei, mehrzeilige gequotete Zellen, unescaped Quotes mitten im Text (`24" Monitor`), NUL-Bytes (`\x00`) und unterschiedlich lange Zeilen (Jagged Rows).
   - Bei `all_as_text=True` bleiben führende Nullen (`"000123"`) in allen Phasen strikt als `pl.String` erhalten.

6. **Qt-Performance & Calc-Kompatibilität bei 10M Zeilen:**
   - `QTableView` MUSS `verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)` und eine feste Zeilenhöhe (`22` px) sowie feste Start-Spaltenbreiten setzen. **NIEMALS** automatisches `ResizeToContents` auf Zeilen oder Spalten über Millionen Zellen aufrufen!
   - Zwischenablage (`Ctrl+C` / `Ctrl+V`) nutzt immer RFC-4180 TSV (`csv.reader` / `csv.writer` mit `delimiter="\t"`), niemals naives `.split("\n")`, damit mehrzeilige Zellen aus LibreOffice Calc & Excel sauber übernommen werden.

7. **Internationalisierung (i18n):**
   - Keine neuen hartcodierten sichtbaren Texte in `src/csv_editor/ui/` oder bei nutzerrelevanten Meldungen in `src/csv_editor/engine/`! Alle sichtbaren Strings laufen über `t("bereich.schluessel", ...)` aus `src/csv_editor/i18n.py`.
   - Halte `src/csv_editor/locales/de.json` und `src/csv_editor/locales/en.json` stets **1:1 synchron** (identische Schlüssel und Format-Platzhalter `{...}`).

8. **Sicherheit bei Python-Ausdrücken & Rezepten:**
   - Kein uneingeschränktes `eval()` mit vollen `__builtins__` (kein `__import__`, `open`, `exec`, `eval`, `compile`).
   - Importierte `.csvrecipe.json`-Dateien gelten als nicht vertrauenswürdig: Rezepte mit ausführbaren `python`-/`polars`-Ausdrücken dürfen nur nach expliziter Nutzer-Bestätigung (GUI-Warn-Dialog mit Code-Vorschau) bzw. CLI-Opt-in (`--allow-code`) ausgeführt werden.

---

## 3. Arbeitsweise, Phasen-Format & Test-Disziplin

1. **Phasen-Format in `IMPLEMENTATION_PLAN.md` (keine Copy-Paste-Prompts):**
   - Erstelle bei neuen Phasen (ab Phase 40) **keine Copy-Paste-Prompts** mehr (historische Phasen 1–39 bleiben unverändert).
   - Jede neue Phase bzw. jedes Teilpaket enthält stattdessen verbindlich:
     - **Status** (`offen` / `abgeschlossen`)
     - **Relevante Dateien** (konkrete Dateipfade und ggf. gezielte Referenz-Abschnitte)
     - **Aufgaben** & **Akzeptanzkriterien**
     - **Ziel-Tests** (konkrete `pytest`-Dateien für die Entwicklungs-Iteration + neu zu ergänzende Tests)

2. **Gezieltes Lesen & Token-Disziplin:**
   - Lies primär die in der Phase unter **Relevante Dateien** aufgeführten Dateien. **Andere Dateien nur dann lesen, wenn es konkret etwas bringt** – keine pauschalen Voll-Reads unbeteiligter Module.
   - **Pflicht-Caller-Check:** Bei jeder Signatur- oder Verhaltensänderung an einer geteilten Funktion/Klasse **immer** per Grep alle Aufrufer im Repo prüfen (und nur die betroffenen Aufrufstellen gezielt lesen), damit Refaktorings keine Caller stillschweigend brechen.
   - Bei **großen Dateien (`> 500` Zeilen)** (u. a. `IMPLEMENTATION_PLAN.md`, `formulas.py`, `operations.py`, `importer.py`, `main_window.py`, `table_view.py`) immer zuerst per Grep/Symbolsuche die relevanten Stellen lokalisieren und nur gezielte Zeilenbereiche lesen statt die ganze Datei.
   - Starte bei klar spezifizierten Phasen **keine Research-Subagents** (Subagents nur für echte breite Audits oder unabhängige Parallelarbeit nutzen).

3. **Test-Reihenfolge (Fast-Fail) & volle Testsuite gezielt einsetzen:**
   - **Während der Implementierung und am Ende jeder isolierten Teilphase** (z. B. `52a`, `52d`) genügen `uv run --extra dev ruff check .`, `uv run --extra dev mypy` (bzw. mit `--no-sync` nach `uv sync --locked --extra dev`) und die in der Teilphase genannten **`Ziel-Tests`** (bei Locale-Änderungen zusätzlich `tests/test_i18n.py`).
   - Die **volle `pytest`-Testsuite** (`uv run --extra dev pytest`) läuft gezielt nur dann:
     1. **einmalig am Ende der Gesamtphase** (alle Teilpakete abgeschlossen),
     2. **vor jedem Commit/Push**, oder
     3. direkt nach einer Teilphase, wenn **Querschnitts-Kernmodule** geändert wurden (`types.py`, `temp_store.py`, `overlay.py`, `csv_engine.py`, `_lifecycle.py`, `_arrow_utils.py`).

4. **Phasen-Abschluss-Hygiene:**
   - Nach erfolgreicher Umsetzung und grüner Verifikation gemäß Punkt 3 den **Status** der Phase/Teilphase in `IMPLEMENTATION_PLAN.md` auf **`abgeschlossen`** aktualisieren, damit Folge-Chats sofort den aktuellen Projektstand erkennen.

5. **Abhängigkeits- & CI-Workflow-Hygiene (`pyproject.toml` ↔ `uv.lock`):**
   - Nach jeder Änderung an `[project.dependencies]` oder `[project.optional-dependencies]` in `pyproject.toml` **immer** `uv lock` ausführen, `uv lock --check` prüfen und `uv.lock` mitcommitten.
   - In `.github/workflows/*.yml` **immer** `uv sync --locked --extra dev` (niemals `--frozen`, da `--frozen` veraltete Lockfiles stillschweigend akzeptiert) sowie `uv run --no-sync ...` (bzw. `uv run --extra dev ...` in Packaging-Build-Skripten) verwenden, damit `uv run` das `dev`-Extra nicht deinstalliert. Abgesichert durch `tests/test_release_workflows.py`.
