# PolarsGrid — High-Performance CSV Editor

A fast desktop CSV & tabular data editor (**Python + PySide6 + Polars + PyArrow**) inspired by LibreOffice Calc, built for large files (**1M–10M+ rows, up to 5 GB**) on **Windows, Linux, and macOS**.

## Key Features

- **Adaptive Memory Engine (Eco / Auto / Turbo):** Processes data in fixed `65,536`-row Arrow batches with O(1) 60 FPS scrolling. Uses RAM-first caching within the configured budget and automatically spills to LZ4-compressed temporary Arrow IPC files when needed (Eco mode stays `< 750 MB` RSS).
- **Fault-Tolerant Multi-Format Import, Export & Mojibake Repair:** Auto-detects CSV encoding (`UTF-8`, `UTF-8-SIG`, `CP1252`, `UTF-16`, fault-tolerant `errors="replace"`), delimiter, quote char, mixed line endings, and jagged rows. Also imports `.xlsx`/`.xls`/`.xlsb`/`.ods`, streaming `.json`/`.jsonl`/`.ndjson`, and streaming `.xml` directly into 65k-row Arrow batches with Save-As-CSV source protection. Supports per-column type overrides, whitespace trimming, leading-zero preservation, mojibake repair, atomic saving (`Ctrl+S` / `Ctrl+Shift+S`), and new CSV creation (`Ctrl+N`).
- **Spreadsheet Editing & Formulas:** Phantom grid expansion, RFC-4180 TSV clipboard (including multi-line cells), multi-cell fill, drag/double-click autofill series, frozen columns, number/date formatting, O(1) Undo/Redo, Calc-style formula bar, and Polars/Python calculated columns (`Ctrl+E`).
- **Filtering, Sorting, Search & Bulk Ops:** Cascading column autofilter with regex (native Polars/Rust regex with automatic Python `re` fallback for lookarounds/backreferences), multi-column sorting, non-modal Find & Replace (`Ctrl+F` / `Ctrl+H`, whole table or selection only), deduplication, text transforms, text-to-columns, and live selection stats.
- **Automation, Settings & Localization:** 1-click recipe recorder (`.csvrecipe.json`) with headless CLI (`csv-editor run`), persistent user defaults, and switchable **German / English** UI via extensible `locales/*.json` files.

## Quick Start

```bash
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

## Key Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Ctrl+N` / `Ctrl+O` | New CSV / Open CSV (Import Wizard) |
| `Ctrl+S` / `Ctrl+Shift+S` | Save (original dialect) / Export & Save As… |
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

## macOS Installation

### Option 1: Prebuilt `.dmg` (Apple Silicon `arm64`)

1. Download `PolarsGrid-<version>-macos-arm64.dmg` from the GitHub Releases page (or the `Release macOS` workflow artifacts).
2. Open the `.dmg` and drag **PolarsGrid.app** into **Applications**.
3. Open files via **Finder** (*Open With → PolarsGrid*), double-click, or by dropping them onto the Dock icon. User configuration is stored at `~/Library/Application Support/PolarsGrid/config.json`.

> **Gatekeeper notice (unsigned community builds):** If the release `.dmg` was built without an Apple Developer ID certificate, macOS Gatekeeper may show *"PolarsGrid cannot be opened because the developer cannot be verified"*. To allow it once:
> - **Right-click** (or `Control`-click) `PolarsGrid.app` in Applications → **Open** → confirm **Open**, **or**
> - Run in Terminal:
>   ```bash
>   xattr -dr com.apple.quarantine /Applications/PolarsGrid.app
>   ```

### Option 2: Run from Source (`uv` / Homebrew)

```bash
brew install uv
git clone https://github.com/l-sengl/PolarsGrid.git
cd PolarsGrid
uv sync --extra dev
uv run csv-editor
```

## Testing & Linting

```bash
uv run pytest
TORTURE_ROWS=5000000 uv run pytest tests/test_memory_and_scale.py -v
uv run ruff check .
```

## Standalone Builds & Multi-OS Releases

Build portable standalone bundles locally (each script runs PyInstaller, verifies bundled locales, runs CLI + offscreen GUI smoke tests, and emits a SHA-256 checksum):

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

### Automated GitHub Releases (macOS, Windows & Linux)

Pushing a version tag matching `v*` triggers `.github/workflows/release.yml`, which builds and smoke-tests **macOS (`arm64` `.dmg`)**, **Windows (`x64` `.zip`)**, and **Linux (`x86_64` `.tar.gz`)** in parallel via the reusable platform workflows (`release-macos.yml`, `release-windows.yml`, `release-linux.yml`) and publishes all archives + `.sha256` checksums to a single GitHub Release:

```bash
# Example: publish a cross-platform beta (tags containing '-' are automatically marked Pre-release)
git tag -a v0.1.0-beta.1 -m "PolarsGrid v0.1.0-beta.1"
git push origin v0.1.0-beta.1
```

You can also run dry-run builds without creating a GitHub Release via **Actions → Release (macOS, Windows, Linux) → Run workflow** (or run any single OS workflow individually). When `APPLE_DEVELOPER_ID`, `APPLE_CERT_P12`, `APPLE_CERT_PASSWORD`, `APPLE_ID`, `APPLE_APP_PASSWORD`, and `APPLE_TEAM_ID` are set as GitHub Actions secrets, the macOS job automatically code-signs and notarizes the `.dmg`; otherwise it produces an unsigned community `.dmg`.
