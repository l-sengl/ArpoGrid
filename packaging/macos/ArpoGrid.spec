# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building the native macOS `ArpoGrid.app` bundle.

Usage (from repository root on macOS):
    uv run pyinstaller --noconfirm --clean packaging/macos/ArpoGrid.spec

Optional environment variables:
    ARPOGRID_MACOS_ARCH: Target architecture ("arm64", "x86_64", or "universal2").
                         Defaults to the native host architecture.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

SPEC_DIR = Path(SPECPATH).resolve()
REPO_ROOT = SPEC_DIR.parent.parent
SRC_DIR = REPO_ROOT / "src"
LOCALES_DIR = SRC_DIR / "csv_editor" / "locales"
ICON_PATH = SPEC_DIR / "ArpoGrid.icns"
ENTITLEMENTS_PATH = SPEC_DIR / "entitlements.plist"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"


def _read_app_version() -> str:
    env_version = os.environ.get("ARPOGRID_RELEASE_VERSION", "").strip()
    if env_version:
        return env_version
    try:
        data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
        version = data.get("project", {}).get("version")
        if isinstance(version, str) and version.strip():
            return version.strip()
    except OSError:
        pass
    return "0.1.0b1"


APP_VERSION = _read_app_version()
TARGET_ARCH = os.environ.get("ARPOGRID_MACOS_ARCH", "").strip() or None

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

INFO_PLIST: dict[str, object] = {
    "CFBundleName": "ArpoGrid",
    "CFBundleDisplayName": "ArpoGrid",
    "CFBundleIdentifier": "io.github.arpogrid.ArpoGrid",
    "CFBundleShortVersionString": APP_VERSION,
    "CFBundleVersion": APP_VERSION,
    "CFBundlePackageType": "APPL",
    "LSApplicationCategoryType": "public.app-category.productivity",
    "LSMinimumSystemVersion": "12.0",
    "NSHighResolutionCapable": True,
    "NSPrincipalClass": "NSApplication",
    "NSRequiresAquaSystemAppearance": False,
    "CFBundleDocumentTypes": [
        {
            "CFBundleTypeName": "Comma-Separated Values",
            "CFBundleTypeRole": "Editor",
            "LSHandlerRank": "Alternate",
            "CFBundleTypeExtensions": ["csv", "tsv", "txt", "tab", "dat"],
            "LSItemContentTypes": [
                "public.comma-separated-values-text",
                "public.tab-separated-values-text",
                "public.plain-text",
            ],
        },
        {
            "CFBundleTypeName": "Spreadsheet Workbook",
            "CFBundleTypeRole": "Viewer",
            "LSHandlerRank": "Alternate",
            "CFBundleTypeExtensions": ["xlsx", "xlsm", "xls", "xlsb", "ods"],
            "LSItemContentTypes": [
                "org.openxmlformats.spreadsheetml.sheet",
                "com.microsoft.excel.xls",
                "org.oasis-open.opendocument.spreadsheet",
            ],
        },
        {
            "CFBundleTypeName": "JSON Data",
            "CFBundleTypeRole": "Viewer",
            "LSHandlerRank": "Alternate",
            "CFBundleTypeExtensions": ["json", "jsonl", "ndjson"],
            "LSItemContentTypes": ["public.json"],
        },
        {
            "CFBundleTypeName": "XML Data",
            "CFBundleTypeRole": "Viewer",
            "LSHandlerRank": "Alternate",
            "CFBundleTypeExtensions": ["xml"],
            "LSItemContentTypes": ["public.xml"],
        },
    ],
}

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
    argv_emulation=False,
    target_arch=TARGET_ARCH,
    codesign_identity=None,
    entitlements_file=str(ENTITLEMENTS_PATH) if ENTITLEMENTS_PATH.is_file() else None,
    icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ArpoGrid",
)

app = BUNDLE(
    coll,
    name="ArpoGrid.app",
    icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
    bundle_identifier="io.github.arpogrid.ArpoGrid",
    info_plist=INFO_PLIST,
)
