"""UI text escaping helpers preventing unintended Qt RichText/HTML rendering."""

from __future__ import annotations

import html
from typing import Any

# Safe upper limit for single-line Qt editors (Phase 53c: 64 KiB, aligned with LibreOffice
# Calc's classic 65,535-char cell threshold while avoiding multi-second QLineEdit freezes).
MAX_EDITOR_TEXT_LENGTH: int = 65_536


def escape_html(value: Any) -> str:
    """HTML-escape untrusted dynamic text before interpolating into RichText labels."""
    return html.escape(str(value), quote=True)


def safe_tooltip(text: str) -> str:
    """Return a tooltip string guaranteed not to interpret attacker-controlled HTML tags."""
    if not text:
        return ""
    if "<" in text:
        escaped = html.escape(text, quote=True).replace("\n", "<br/>")
        return f"<qt>{escaped}</qt>"
    return text


def safe_plain_dialog_text(text: str) -> str:
    """Neutralize HTML-like markup when passing dynamic text to static QMessageBox helpers."""
    if not text:
        return ""
    if "<" in text:
        escaped = html.escape(text, quote=True).replace("\n", "<br/>")
        return f"<qt>{escaped}</qt>"
    return text
