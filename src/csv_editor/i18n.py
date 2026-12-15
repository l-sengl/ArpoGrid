"""Lightweight, Qt-free internationalization (i18n) module for PolarsGrid.

Design goals:
- ZERO PySide6 / Qt imports (100% usable in headless CLI `csv-editor run`, engine, and pytest).
- Easy maintenance for new languages: drop any `<lang>.json` into `src/csv_editor/locales/`
  with a `_meta` header and it is automatically discovered by `available_languages()`.
- Easy maintenance for UI changes: nested JSON sections grouped by UI area, dialog, and engine
  module are flattened to dot-separated keys (`"dialogs.export.title"`) at load time.
- Safe fallback chain: active language -> `"de"` -> raw `key` (never crashes on missing keys
  or malformed placeholders).
"""

from __future__ import annotations

import json
import string
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DEFAULT_LANGUAGE: str = "de"
SETTINGS_ORG: str = "CsvEditor"
SETTINGS_APP: str = "CsvEditor"
SETTINGS_LANGUAGE_KEY: str = "ui_language"

_LOCK = threading.RLock()
_CURRENT_LANGUAGE: str = DEFAULT_LANGUAGE
_CUSTOM_LOCALES_DIR: Path | None = None
_DEFAULT_LOCALES_DIR: Path | None = None
_CATALOG_CACHE: dict[tuple[Path, str], dict[str, str]] = {}

_PREFERRED_ORDER: dict[str, int] = {"de": 0, "en": 1}


def get_locales_dir() -> Path:
    """Return the active directory containing `<lang>.json` locale files.

    Supports normal source/wheel installs as well as PyInstaller frozen bundles (`sys._MEIPASS`).
    """
    global _DEFAULT_LOCALES_DIR
    with _LOCK:
        if _CUSTOM_LOCALES_DIR is not None:
            return _CUSTOM_LOCALES_DIR
        if _DEFAULT_LOCALES_DIR is not None:
            return _DEFAULT_LOCALES_DIR

    pkg_locales = Path(__file__).resolve().parent / "locales"
    if pkg_locales.is_dir():
        resolved = pkg_locales
    else:
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            bundled = Path(meipass) / "csv_editor" / "locales"
            resolved = bundled if bundled.is_dir() else pkg_locales
        else:
            resolved = pkg_locales

    with _LOCK:
        _DEFAULT_LOCALES_DIR = resolved
    return resolved


def set_locales_dir(path: Path | None) -> None:
    """Override the locales directory (mainly for testing dynamic language discovery)."""
    global _CUSTOM_LOCALES_DIR
    with _LOCK:
        _CUSTOM_LOCALES_DIR = Path(path) if path is not None else None
        _CATALOG_CACHE.clear()


def reload_translations() -> None:
    """Clear the in-memory translation catalog cache so locale files are re-read from disk."""
    with _LOCK:
        _CATALOG_CACHE.clear()


def _flatten_catalog(data: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """Flatten nested JSON translation objects into dot-separated keys, skipping `_meta`."""
    flat: dict[str, str] = {}
    for raw_key, value in data.items():
        if not isinstance(raw_key, str):
            continue
        if not prefix and raw_key == "_meta":
            continue
        full_key = f"{prefix}.{raw_key}" if prefix else raw_key
        if isinstance(value, Mapping):
            flat.update(_flatten_catalog(value, prefix=full_key))
        elif isinstance(value, str):
            flat[full_key] = value
    return flat


def load_locale_catalog(lang_code: str, locales_dir: Path | None = None) -> dict[str, str]:
    """Load and flatten a locale JSON file into a `{key: template}` dict (fault-tolerant)."""
    base_dir = Path(locales_dir) if locales_dir is not None else get_locales_dir()
    normalized = _normalize_code(lang_code)
    cache_key = (base_dir, normalized)
    with _LOCK:
        cached = _CATALOG_CACHE.get(cache_key)
        if cached is not None:
            return cached

    locale_path = base_dir / f"{normalized}.json"
    if not locale_path.is_file():
        return {}

    try:
        with open(locale_path, encoding="utf-8") as fh:
            parsed = json.load(fh)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return {}

    if not isinstance(parsed, Mapping):
        return {}

    flat = _flatten_catalog(parsed)
    with _LOCK:
        _CATALOG_CACHE[cache_key] = flat
    return flat


def _normalize_code(lang_code: str) -> str:
    return lang_code.strip().lower().replace("-", "_")


def available_languages(locales_dir: Path | None = None) -> list[tuple[str, str]]:
    """Discover all valid `locales/*.json` files and return `[(code, display_name), ...]`.

    Adding a new `<lang>.json` file with `_meta: {"code": "...", "name": "..."}` automatically
    exposes it in the UI language menu without code changes.
    """
    base_dir = Path(locales_dir) if locales_dir is not None else get_locales_dir()
    if not base_dir.is_dir():
        return [(DEFAULT_LANGUAGE, "Deutsch")]

    found: dict[str, str] = {}
    for path in sorted(base_dir.glob("*.json")):
        if not path.is_file():
            continue
        try:
            with open(path, encoding="utf-8") as fh:
                parsed = json.load(fh)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            continue
        if not isinstance(parsed, Mapping):
            continue

        stem_code = _normalize_code(path.stem)
        meta = parsed.get("_meta")
        code = stem_code
        name = stem_code.upper()
        if isinstance(meta, Mapping):
            meta_code = meta.get("code")
            meta_name = meta.get("name")
            if isinstance(meta_code, str) and meta_code.strip():
                code = _normalize_code(meta_code)
            if isinstance(meta_name, str) and meta_name.strip():
                name = meta_name.strip()

        if code:
            found[code] = name

    if not found:
        return [(DEFAULT_LANGUAGE, "Deutsch")]

    return sorted(
        found.items(),
        key=lambda item: (_PREFERRED_ORDER.get(item[0], 100), item[0]),
    )


def get_language() -> str:
    """Return the currently active language code (default: `'de'`)."""
    with _LOCK:
        return _CURRENT_LANGUAGE


def set_language(lang_code: str) -> None:
    """Activate `lang_code` (falling back to base language or `DEFAULT_LANGUAGE` if unknown)."""
    global _CURRENT_LANGUAGE
    norm = _normalize_code(lang_code) if isinstance(lang_code, str) else ""
    langs = {code for code, _name in available_languages()}

    resolved = DEFAULT_LANGUAGE
    if norm in langs:
        resolved = norm
    elif "_" in norm and norm.split("_", 1)[0] in langs:
        resolved = norm.split("_", 1)[0]

    with _LOCK:
        _CURRENT_LANGUAGE = resolved

    # Pre-warm caches for active language and fallback default language
    load_locale_catalog(resolved)
    if resolved != DEFAULT_LANGUAGE:
        load_locale_catalog(DEFAULT_LANGUAGE)


def _format_safe(template: str, kwargs: dict[str, Any]) -> str | None:
    try:
        return template.format(**kwargs)
    except (KeyError, IndexError, ValueError, TypeError):
        return None


def t(key: str, **kwargs: Any) -> str:
    """Translate `key` using the active language with safe fallback to `'de'` and then `key`."""
    lang = get_language()
    template: str | None = None

    active_catalog = load_locale_catalog(lang)
    if key in active_catalog:
        template = active_catalog[key]

    fallback_template: str | None = None
    if template is None and lang != DEFAULT_LANGUAGE:
        fallback_catalog = load_locale_catalog(DEFAULT_LANGUAGE)
        if key in fallback_catalog:
            template = fallback_catalog[key]
    elif lang != DEFAULT_LANGUAGE:
        fallback_catalog = load_locale_catalog(DEFAULT_LANGUAGE)
        fallback_template = fallback_catalog.get(key)

    if template is None:
        return key

    if not kwargs:
        return template

    formatted = _format_safe(template, kwargs)
    if formatted is not None:
        return formatted

    if fallback_template is not None and fallback_template != template:
        fallback_formatted = _format_safe(fallback_template, kwargs)
        if fallback_formatted is not None:
            return fallback_formatted

    return template


def extract_placeholders(template: str) -> set[str]:
    """Extract named/positional format field roots from a translation template."""
    fields: set[str] = set()
    for _literal, field_name, _format_spec, _conv in string.Formatter().parse(template):
        if field_name is not None:
            # Normalize e.g. 'obj.attr' or 'items[0]' to root identifier
            root = field_name.split(".", 1)[0].split("[", 1)[0]
            fields.add(root)
    return fields
