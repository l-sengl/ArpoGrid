"""Validation tests for multi-OS packaging (Windows, Linux, macOS) & GitHub Actions workflows."""

from __future__ import annotations

import ast
import importlib.util
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_icon_module() -> object:
    gen_script = REPO_ROOT / "packaging" / "macos" / "generate_icon.py"
    spec = importlib.util.spec_from_file_location("polarsgrid_gen_icon_multi", gen_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _assert_valid_ico(path: Path) -> None:
    raw = path.read_bytes()
    assert len(raw) >= 22
    reserved, icon_type, count = struct.unpack("<HHH", raw[:6])
    assert reserved == 0
    assert icon_type == 1
    assert count >= 4
    for i in range(count):
        base = 6 + i * 16
        _w, _h, _colors, _res, _planes, bpp, size, offset = struct.unpack(
            "<BBBBHHII", raw[base : base + 16]
        )
        assert bpp == 32
        payload = raw[offset : offset + size]
        assert payload.startswith(b"\x89PNG\r\n\x1a\n")


def test_windows_ico_and_linux_png_assets(tmp_path: Path) -> None:
    ico_path = REPO_ROOT / "packaging" / "windows" / "PolarsGrid.ico"
    png_path = REPO_ROOT / "packaging" / "linux" / "PolarsGrid.png"
    assert ico_path.is_file()
    assert png_path.is_file()
    _assert_valid_ico(ico_path)
    png_bytes = png_path.read_bytes()
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    mod = _load_icon_module()
    gen_ico = tmp_path / "out.ico"
    gen_png = tmp_path / "out.png"
    mod.build_ico(gen_ico)  # type: ignore[attr-defined]
    mod.build_png(gen_png, size=64)  # type: ignore[attr-defined]
    _assert_valid_ico(gen_ico)
    assert gen_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_windows_and_linux_pyinstaller_specs_and_scripts() -> None:
    for rel in ("packaging/windows/PolarsGrid.spec", "packaging/linux/PolarsGrid.spec"):
        spec_path = REPO_ROOT / rel
        text = spec_path.read_text(encoding="utf-8")
        ast.parse(text, filename=str(spec_path))
        for token in (
            "csv_editor/locales",
            "python_calamine",
            "polars",
            "pyarrow",
            "xml_importer",
            "json_importer",
            'name="PolarsGrid"',
        ):
            assert token in text, f"Missing {token!r} in {rel}"

    win_script = (REPO_ROOT / "packaging" / "windows" / "build_windows.ps1").read_text(
        encoding="utf-8"
    )
    for token in (
        "PolarsGrid.spec",
        "PolarsGrid.exe",
        "QT_QPA_PLATFORM",
        "Compress-Archive",
        "Get-FileHash",
        "POLARSGRID_RELEASE_VERSION",
    ):
        assert token in win_script

    linux_script_raw = (REPO_ROOT / "packaging" / "linux" / "build_linux.sh").read_bytes()
    assert b"\r\n" not in linux_script_raw, "build_linux.sh must use LF line endings"
    linux_script = linux_script_raw.decode("utf-8")
    assert linux_script.startswith("#!/usr/bin/env bash\n")
    for token in (
        "PolarsGrid.spec",
        "QT_QPA_PLATFORM",
        "tar -czf",
        "sha256sum",
        "POLARSGRID_RELEASE_VERSION",
    ):
        assert token in linux_script

    desktop_raw = (REPO_ROOT / "packaging" / "linux" / "polarsgrid.desktop").read_bytes()
    assert b"\r\n" not in desktop_raw
    desktop_text = desktop_raw.decode("utf-8")
    assert "[Desktop Entry]" in desktop_text
    assert "Name=PolarsGrid" in desktop_text
    assert "text/csv" in desktop_text


def test_multi_os_github_actions_workflows() -> None:
    wf_dir = REPO_ROOT / ".github" / "workflows"
    expected_files = (
        "release.yml",
        "release-macos.yml",
        "release-windows.yml",
        "release-linux.yml",
    )
    texts: dict[str, str] = {}
    for name in expected_files:
        raw = (wf_dir / name).read_bytes()
        assert b"\r\n" not in raw, f"{name} must use LF line endings"
        texts[name] = raw.decode("utf-8")

    # Orchestrator triggers on v* tags + workflow_dispatch, fans out to all 3 OS, auto-marks beta
    orch = texts["release.yml"]
    for token in (
        '"v*"',
        "workflow_dispatch",
        "./.github/workflows/release-macos.yml",
        "./.github/workflows/release-windows.yml",
        "./.github/workflows/release-linux.yml",
        "is_prerelease",
        "actions/download-artifact",
        "softprops/action-gh-release",
        "prerelease:",
        "generate_release_notes: true",
    ):
        assert token in orch, f"Missing {token!r} in release.yml"

    # Windows workflow
    win_wf = texts["release-windows.yml"]
    for token in (
        "workflow_call",
        "workflow_dispatch",
        "windows-latest",
        "ruff check",
        "mypy",
        "pytest",
        "packaging/windows/build_windows.ps1",
        "actions/upload-artifact",
    ):
        assert token in win_wf, f"Missing {token!r} in release-windows.yml"

    # Linux workflow
    linux_wf = texts["release-linux.yml"]
    for token in (
        "workflow_call",
        "workflow_dispatch",
        "ubuntu-latest",
        "libxcb-cursor0",
        "ruff check",
        "mypy",
        "pytest",
        "packaging/linux/build_linux.sh",
        "actions/upload-artifact",
    ):
        assert token in linux_wf, f"Missing {token!r} in release-linux.yml"
