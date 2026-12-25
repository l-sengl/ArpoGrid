# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building the portable Windows `ArpoGrid` bundle.

Usage (from repository root on Windows):
    uv run pyinstaller --noconfirm --clean packaging/windows/ArpoGrid.spec
"""

from __future__ import annotations

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

SPEC_DIR = Path(SPECPATH).resolve()
REPO_ROOT = SPEC_DIR.parent.parent
SRC_DIR = REPO_ROOT / "src"
LOCALES_DIR = SRC_DIR / "csv_editor" / "locales"
ICON_PATH = SPEC_DIR / "ArpoGrid.ico"

datas: list[tuple[str, str]] = [
    (str(LOCALES_DIR), "csv_editor/locales"),
]
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = [
    "csv_editor.engine.importers.spreadsheet",
    "csv_editor.engine.importers.json_importer",
    "csv_editor.engine.importers.xml_importer",
]

for pkg in ("polars", "pyarrow", "python_calamine"):
    pkg_datas, pkg_binaries, pkg_hidden = collect_all(pkg)
    datas.extend(pkg_datas)
    binaries.extend(pkg_binaries)
    hiddenimports.extend(pkg_hidden)

for pkg in ("ijson", "charset_normalizer"):
    hiddenimports.extend(collect_submodules(pkg))

a = Analysis(
    [str(SRC_DIR / "csv_editor" / "main.py")],
    pathex=[str(SRC_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "scipy", "IPython", "jupyter"],
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ArpoGrid",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
)

exe_cli = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ArpoGrid-cli",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
)

coll = COLLECT(
    exe,
    exe_cli,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ArpoGrid",
)
