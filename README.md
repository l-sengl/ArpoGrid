# ArpoGrid

**High-Performance Desktop CSV & Tabular Data Editor for 1M–10M+ Rows**

**ArpoGrid** (**Ar**row + **Po**lars + **Grid**) is a fast, open-source desktop editor for massive CSV and tabular data files (**1M–10M+ rows, up to 5 GB**) built with **Python, PySide6, Polars, and PyArrow**. Inspired by LibreOffice Calc, it combines familiar spreadsheet workflows with an out-of-core columnar engine on **Windows, Linux, and macOS**.

---

## Key Features

- **Adaptive Out-of-Core Engine (`Eco` / `Auto` / `Turbo`):** Processes data in fixed `65,536`-row Arrow batches for smooth 60 FPS virtual scrolling. Uses RAM-first caching within a dynamic memory budget and automatically spills to LZ4-compressed temporary Arrow IPC files when needed (keeping `Eco` mode well below `750 MB` peak RSS).
- **Fault-Tolerant Multi-Format Import & Atomic Export:**
  - Auto-detects CSV encoding (`UTF-8`, `UTF-8-SIG`, `CP1252`, `UTF-16`, fault-tolerant `errors="replace"`), delimiter, quote character, mixed line endings (`\r\n`, `\n`, `\r`), and jagged rows.
  - Streams `.xlsx`, `.xlsm`, `.xls`, `.xlsb`, `.ods`, `.json`, `.jsonl`/`.ndjson`, and `.xml` directly into 65k-row Arrow batches while protecting non-CSV source files with Save-As-CSV.
  - Supports per-column type overrides, leading-zero preservation (`all_as_text`), whitespace trimming, mojibake repair, atomic saves (`Ctrl+S` / `Ctrl+Shift+S`), and new CSV creation (`Ctrl+N`).
- **Spreadsheet Editing & Formulas:** Phantom grid expansion, RFC-4180 TSV clipboard (including multi-line cells), multi-cell fill, drag/double-click autofill series, frozen columns, number/date display formats, O(1) Undo/Redo, Calc-style formula bar, and Polars/Python calculated columns (`Ctrl+E`).
- **Filtering, Sorting, Search & Bulk Operations:** Cascading column AutoFilter with regex (native Polars/Rust regex with automatic Python `re` fallback for lookarounds/backreferences), multi-column out-of-core sorting, non-modal Find & Replace (`Ctrl+F` / `Ctrl+H`, whole table or selection), deduplication, text transforms, text-to-columns, and live selection statistics.
- **Automation, Settings & Localization:** 1-click recipe recorder (`.csvrecipe.json`) with a Qt-free headless CLI (`csv-editor run`), persistent cross-platform user preferences, and switchable **German / English** UI (`locales/*.json`).

---

## Installation

Prebuilt standalone releases for **Windows**, **Linux**, and **macOS** (each with SHA-256 checksums) are available on the [GitHub Releases](https://github.com/l-sengl/ArpoGrid/releases) page.

### Windows (`x64`)

1. Download `ArpoGrid-<version>-windows-x64.zip` from GitHub Releases.
2. Extract the archive to a folder of your choice and run `ArpoGrid.exe`.
3. User configuration is stored at `%APPDATA%\ArpoGrid\config.json`.

### Linux (`x86_64`)

1. Download `ArpoGrid-<version>-linux-x86_64.tar.gz` from GitHub Releases.
2. Extract and launch:
   ```bash
   tar -xzf ArpoGrid-<version>-linux-x86_64.tar.gz
   ./ArpoGrid/ArpoGrid
   ```
   The archive also includes `arpogrid.desktop` and `ArpoGrid.png` for desktop menu integration.
3. User configuration is stored at `~/.config/ArpoGrid/config.json` (or `$XDG_CONFIG_HOME/ArpoGrid/config.json`).

### macOS (`arm64` / Apple Silicon)

1. Download `ArpoGrid-<version>-macos-arm64.dmg` from GitHub Releases.
2. Open the `.dmg` and drag **ArpoGrid.app** into **Applications**.
3. Open files via **Finder** (*Open With → ArpoGrid*), double-click, or by dropping them onto the Dock icon. User configuration is stored at `~/Library/Application Support/ArpoGrid/config.json`.

> **Gatekeeper notice (unsigned community builds):** If a release `.dmg` was built without an Apple Developer ID certificate, macOS Gatekeeper may show *"ArpoGrid cannot be opened because the developer cannot be verified"*. To allow it once:
> - **Right-click** (or `Control`-click) `ArpoGrid.app` in Applications → **Open** → confirm **Open**, **or**
> - Run in Terminal:
>   ```bash
>   xattr -dr com.apple.quarantine /Applications/ArpoGrid.app
>   ```

### Run from Source (`uv` or `pip`)

Requires **Python 3.11+**.

```bash
git clone https://github.com/l-sengl/ArpoGrid.git
cd ArpoGrid

# With uv (recommended)
uv sync --extra dev
uv run csv-editor
uv run csv-editor path/to/file.csv   # optional direct open (or drag & drop)
```

Or with `pip`:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
csv-editor
```

---

## Headless CLI & Recipes

Recorded `.csvrecipe.json` pipelines can be executed headless on servers or in CI without PySide6/GUI dependencies:

```bash
csv-editor run cleanup.csvrecipe.json --input raw.csv --output clean.csv
```

> **Security note:** Recipes containing custom `python`/`polars` expressions are blocked by default unless explicitly opted in via `--allow-code` (or confirmed in the GUI preview dialog).

---

## Key Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Ctrl+N` / `Ctrl+O` | New CSV / Open File (Import Wizard) |
| `Ctrl+S` / `Ctrl+Shift+S` | Save (original CSV dialect) / Export & Save As… |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo |
| `Ctrl+C` / `Ctrl+X` / `Ctrl+V` | RFC-4180 TSV Copy / Cut / Paste |
| `F2` / `Ctrl+Enter` / `Alt+Enter` | Edit cell / Fill selection / Insert newline in cell |
| `Del` / `Ctrl+-` / `Ctrl++` | Clear selection / Delete rows / Insert rows |
| `Ctrl+D` / `Ctrl+R` | Fill Down / Fill Right |
| `Alt+Down` | Open column AutoFilter dialog |
| `Ctrl+F` / `Ctrl+H` | Find / Replace (table or selection) |
| `Ctrl+G` / `Ctrl+E` | Go to Row/Cell / Calculated Column (Polars & Python) |
| `Ctrl+Arrows` / `Home` / `End` | Jump to block or table bounds (add `Shift` to extend selection) |

> **macOS Shortcuts:** Replace `Ctrl` with `⌘` (`Cmd`). Find & Replace uses `⌥⌘F` (avoiding macOS Hide `⌘H`), selecting a column uses `⌃Space` (avoiding Spotlight `⌘Space`), preferences open with `⌘,`, and copy-only fill-handle drag accepts `⌥` (`Option`) as well as `⌘`.

---

## Standalone Builds & Multi-OS Releases

Build portable standalone bundles locally (each script runs PyInstaller, verifies bundled locales, executes CLI + offscreen GUI smoke tests, and writes a `.sha256` checksum):

```powershell
# Windows (.zip portable bundle)
powershell -ExecutionPolicy Bypass -File packaging/windows/build_windows.ps1
```

```bash
# Linux (.tar.gz portable bundle + .desktop launcher)
bash packaging/linux/build_linux.sh
```

```bash
# macOS (.app bundle + compressed .dmg)
bash packaging/macos/build_dmg.sh
```

### Automated GitHub Releases

Pushing a version tag matching `v*` triggers `.github/workflows/release.yml`, which runs linting, type checking, the full test suite, and smoke-tested builds in parallel for **Windows (`x64` `.zip`)**, **Linux (`x86_64` `.tar.gz`)**, and **macOS (`arm64` `.dmg`)**, publishing all archives and `.sha256` checksums to a GitHub Release:

```bash
# Example: publish a cross-platform beta (tags containing '-' are automatically marked Pre-release)
git tag -a v0.1.0-beta.1 -m "ArpoGrid v0.1.0-beta.1"
git push origin v0.1.0-beta.1
```

Dry-run builds without creating a release can be triggered manually via **Actions → Release (macOS, Windows, Linux) → Run workflow** (or any platform workflow individually).

---

## Development, Testing & Linting

```bash
uv run ruff check .
uv run mypy
uv run pytest
TORTURE_ROWS=5000000 uv run pytest tests/test_memory_and_scale.py -v
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).
