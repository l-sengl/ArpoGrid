"""Shared pytest fixtures for engine and UI tests."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

# On Windows, PySide6's offscreen plugin has no bundled font directory and falls back
# to an oversized bitmap font (or alphabetically first system font) unless QT_QPA_FONTDIR
# is pointed at C:\Windows\Fonts before QApplication is created.
if (
    sys.platform == "win32"
    and os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
    and not os.environ.get("QT_QPA_FONTDIR")
):
    _win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    if _win_fonts.is_dir():
        os.environ["QT_QPA_FONTDIR"] = str(_win_fonts)


@pytest.hookimpl(trylast=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    """Use native Windows UI font (Segoe UI 9pt) when running Qt offscreen on Windows."""
    del item
    if sys.platform != "win32" or os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
        return
    qt_widgets = sys.modules.get("PySide6.QtWidgets")
    if qt_widgets is None:
        return
    app = qt_widgets.QApplication.instance()
    if app is not None and app.font().family() != "Segoe UI":
        from PySide6.QtGui import QFont

        app.setFont(QFont("Segoe UI", 9))


@pytest.fixture(autouse=True)
def _isolate_user_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure tests never read from or overwrite the user's real ArpoGrid config.json."""
    monkeypatch.setenv("ARPOGRID_CONFIG_PATH", str(tmp_path / "_test_user_config.json"))


@pytest.fixture(autouse=True)
def _reset_i18n_language() -> Iterator[None]:
    """Keep default language ('de') deterministic across tests unless explicitly switched."""
    from csv_editor.i18n import DEFAULT_LANGUAGE, set_language, set_locales_dir

    set_locales_dir(None)
    set_language(DEFAULT_LANGUAGE)
    yield
    set_locales_dir(None)
    set_language(DEFAULT_LANGUAGE)


@pytest.fixture
def tmp_csv_dir(tmp_path: Path) -> Path:
    """Isolated temporary directory for CSV test artifacts."""
    out = tmp_path / "csv_cases"
    out.mkdir(parents=True, exist_ok=True)
    return out
