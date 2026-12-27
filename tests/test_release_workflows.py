"""Validation tests for multi-OS packaging (Windows, Linux, macOS) & GitHub Actions workflows."""

from __future__ import annotations

import ast
import importlib.util
import re
import struct
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_icon_module() -> object:
    gen_script = REPO_ROOT / "packaging" / "macos" / "generate_icon.py"
    spec = importlib.util.spec_from_file_location("arpogrid_gen_icon_multi", gen_script)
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
    ico_path = REPO_ROOT / "packaging" / "windows" / "ArpoGrid.ico"
    png_path = REPO_ROOT / "packaging" / "linux" / "ArpoGrid.png"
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
    for rel in ("packaging/windows/ArpoGrid.spec", "packaging/linux/ArpoGrid.spec"):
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
            'name="ArpoGrid"',
        ):
            assert token in text, f"Missing {token!r} in {rel}"

    win_script = (REPO_ROOT / "packaging" / "windows" / "build_windows.ps1").read_text(
        encoding="utf-8"
    )
    for token in (
        "ArpoGrid.spec",
        "ArpoGrid.exe",
        "QT_QPA_PLATFORM",
        "Compress-Archive",
        "Get-FileHash",
        "ARPOGRID_RELEASE_VERSION",
    ):
        assert token in win_script

    linux_script_raw = (REPO_ROOT / "packaging" / "linux" / "build_linux.sh").read_bytes()
    assert b"\r\n" not in linux_script_raw, "build_linux.sh must use LF line endings"
    linux_script = linux_script_raw.decode("utf-8")
    assert linux_script.startswith("#!/usr/bin/env bash\n")
    for token in (
        "ArpoGrid.spec",
        "QT_QPA_PLATFORM",
        "tar -czf",
        "sha256sum",
        "ARPOGRID_RELEASE_VERSION",
    ):
        assert token in linux_script

    desktop_raw = (REPO_ROOT / "packaging" / "linux" / "arpogrid.desktop").read_bytes()
    assert b"\r\n" not in desktop_raw
    desktop_text = desktop_raw.decode("utf-8")
    assert "[Desktop Entry]" in desktop_text
    assert "Name=ArpoGrid" in desktop_text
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

    # Phase 50f: Beta release orchestrator targets Windows + Linux without macOS job
    orch = texts["release.yml"]
    assert "./.github/workflows/release-macos.yml" not in orch
    assert "macos:" not in orch
    assert "needs: [resolve-meta, windows, linux]" in orch
    for token in (
        '"v*"',
        "workflow_dispatch",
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


_PEP503_RE = re.compile(r"[-_.]+")
_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def _normalize_pkg_name(name: str) -> str:
    return _PEP503_RE.sub("-", name).lower()


def _extract_req_names(specs: list[str]) -> set[str]:
    names: set[str] = set()
    for spec in specs:
        m = _REQ_NAME_RE.match(spec)
        assert m is not None, f"Could not parse requirement name from {spec!r}"
        names.add(_normalize_pkg_name(m.group(1)))
    return names


def test_uv_lock_covers_all_pyproject_dependencies() -> None:
    """Guard against stale uv.lock missing dependencies or dev extras from pyproject.toml."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    uv_lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))

    project = pyproject["project"]
    expected_base = _extract_req_names(project.get("dependencies", []))
    expected_dev = _extract_req_names(project.get("optional-dependencies", {}).get("dev", []))
    assert expected_base, "Expected base dependencies in pyproject.toml"
    assert "mypy" in expected_dev and "pytest" in expected_dev and "ruff" in expected_dev

    packages = uv_lock.get("package", [])
    locked_pkg_names = {_normalize_pkg_name(p["name"]) for p in packages if "name" in p}
    root_pkg = next((p for p in packages if p.get("name") == project["name"]), None)
    assert root_pkg is not None, f"Root package {project['name']!r} not found in uv.lock"

    locked_base = {_normalize_pkg_name(d["name"]) for d in root_pkg.get("dependencies", [])}
    locked_dev = {
        _normalize_pkg_name(d["name"])
        for d in root_pkg.get("optional-dependencies", {}).get("dev", [])
    }

    missing_base = expected_base - locked_base
    missing_dev = expected_dev - locked_dev
    missing_resolved = (expected_base | expected_dev) - locked_pkg_names
    assert not missing_base, (
        f"uv.lock is missing base dependencies from pyproject.toml: {sorted(missing_base)}. "
        "Run `uv lock` and commit uv.lock."
    )
    assert not missing_dev, (
        f"uv.lock is missing dev optional-dependencies from pyproject.toml: {sorted(missing_dev)}. "
        "Run `uv lock` and commit uv.lock."
    )
    assert not missing_resolved, (
        f"uv.lock has unresolved packages from pyproject.toml: {sorted(missing_resolved)}. "
        "Run `uv lock` and commit uv.lock."
    )


def test_workflows_and_build_scripts_preserve_locked_dev_extra() -> None:
    """Ensure workflows use `uv sync --locked` and never strip `dev` via bare `uv run`."""
    wf_dir = REPO_ROOT / ".github" / "workflows"
    wf_files = sorted(wf_dir.glob("*.yml"))
    assert wf_files, "Expected GitHub Actions workflow files under .github/workflows/"

    for wf in wf_files:
        raw = wf.read_bytes()
        assert b"\r\n" not in raw, f"{wf.name} must use LF line endings"
        text = raw.decode("utf-8")
        assert "uv sync --frozen" not in text, (
            f"{wf.name} must use `uv sync --locked` instead of `--frozen` "
            "so stale uv.lock fails fast"
        )
        for line_no, line in enumerate(text.splitlines(), start=1):
            if "uv run " in line:
                assert "--no-sync" in line or "--extra dev" in line, (
                    f"{wf.name}:{line_no} uses bare `uv run` without `--no-sync` or `--extra dev`, "
                    f"which uninstalls optional dev dependencies: {line.strip()!r}"
                )

    for rel in (
        "packaging/windows/build_windows.ps1",
        "packaging/linux/build_linux.sh",
        "packaging/macos/build_dmg.sh",
    ):
        script_path = REPO_ROOT / rel
        lines = script_path.read_text(encoding="utf-8").splitlines()
        for line_no, line in enumerate(lines, start=1):
            if "uv run " in line:
                assert "--extra dev" in line or "--no-sync" in line, (
                    f"{rel}:{line_no} uses bare `uv run` without `--extra dev` or `--no-sync`: "
                    f"{line.strip()!r}"
                )


def test_beta_version_consistency_across_pyproject_package_cli_lock_and_packaging(
    capsys,
) -> None:
    """Phase 50e: pyproject.toml, __version__, uv.lock, --version, and build scripts stay synced."""
    import csv_editor
    from csv_editor.main import main as cli_main

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    uv_lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))

    pyproj_version = str(pyproject["project"]["version"])
    assert re.match(r"^\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?$", pyproj_version), pyproj_version
    assert csv_editor.__version__ == pyproj_version

    root_pkg = next(
        (p for p in uv_lock.get("package", []) if p.get("name") == pyproject["project"]["name"]),
        None,
    )
    assert root_pkg is not None
    assert root_pkg.get("version") == pyproj_version

    rc = cli_main(["--version"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out == f"ArpoGrid {pyproj_version}"

    # Release orchestrator flags both hyphenated (v0.1.0-beta.1) & PEP-440 (v0.1.0b1) prereleases
    orch = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "(a|b|rc|alpha|beta|dev)" in orch

    # Windows & Linux packaging scripts stamp __version__ and assert exact CLI --version match
    win_script = (REPO_ROOT / "packaging" / "windows" / "build_windows.ps1").read_text(
        encoding="utf-8"
    )
    assert 'ArpoGrid $AppVersion' in win_script
    assert '__version__' in win_script

    linux_script = (REPO_ROOT / "packaging" / "linux" / "build_linux.sh").read_text(
        encoding="utf-8"
    )
    assert 'ArpoGrid ${APP_VERSION}' in linux_script
    assert '__version__' in linux_script
