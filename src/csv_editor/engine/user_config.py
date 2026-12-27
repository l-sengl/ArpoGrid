"""Persistent Qt-free user default configuration (`UserConfig`) stored as JSON.

IMPORTANT:
- No PySide6 / Qt imports are permitted in this module.
- File-specific CSV import dialect parameters (`delimiter`, `encoding`, `quote_char`,
  `line_terminator`, `skip_rows`, `column_types`) are intentionally NOT persisted so that
  the automatic CSV sniffer always detects each file's dialect accurately.
"""

from __future__ import annotations

import codecs
import json
import os
import sys
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from csv_editor.engine.types import (
    ConcreteLineTerminator,
    CsvExportConfig,
    MemoryMode,
    NumberDisplayFormat,
)

CONFIG_SCHEMA_VERSION: int = 1
CONFIG_ENV_VAR: str = "ARPOGRID_CONFIG_PATH"

_VALID_MEMORY_MODES: frozenset[str] = frozenset({"eco", "auto", "turbo"})
_VALID_NUMBER_FORMATS: frozenset[str] = frozenset(
    {"international", "german", "dot_only", "comma_only"}
)
_VALID_LINE_TERMINATORS: frozenset[str] = frozenset({"\r\n", "\n", "\r"})
_VALID_LOCALES: frozenset[str] = frozenset({"de", "en"})

# Explicitly documented set of file-specific import dialect keys that MUST NEVER be stored.
FORBIDDEN_IMPORT_DIALECT_KEYS: frozenset[str] = frozenset(
    {
        "delimiter",
        "encoding",
        "quote_char",
        "line_terminator",
        "skip_rows",
        "column_types",
        "import_delimiter",
        "import_encoding",
        "import_quote_char",
        "import_line_terminator",
        "import_skip_rows",
        "import_column_types",
    }
)


def _is_text_encoding(name: str) -> bool:
    """Return True only for text codecs (rejecting binary codecs like hex/base64/zlib/rot_13)."""
    try:
        info = codecs.lookup(name)
    except LookupError:
        return False
    if not getattr(info, "_is_text_encoding", True):
        return False
    # Double-check actual str -> bytes -> str round-trip (catches rot_13 which returns str)
    try:
        encoded = info.encode("a")[0]
        if not isinstance(encoded, (bytes, bytearray)):
            return False
        decoded = info.decode(encoded)[0]
        return isinstance(decoded, str)
    except (TypeError, ValueError, UnicodeError):
        return False


def _read_bool(data: Mapping[str, Any], key: str, default: bool) -> bool:
    val = data.get(key)
    return val if isinstance(val, bool) else default


def _read_non_empty_str(data: Mapping[str, Any], key: str, default: str) -> str:
    val = data.get(key)
    if isinstance(val, str):
        cleaned = val.strip()
        if cleaned:
            return cleaned
    return default


@dataclass(slots=True)
class UserConfig:
    """Curated, persistent user preferences independent of per-file CSV dialect sniffing."""

    # File-independent CSV import preferences (NEVER delimiter, encoding, quote, EOL, skip_rows)
    import_all_as_text: bool = True
    import_trim_whitespace: bool = False
    import_has_header: bool = True
    import_date_target_format: str = "YYYY-MM-DD"
    warn_jagged_rows_on_import: bool = True

    # Export defaults (used for newly created CSVs & default ExportDialog)
    export_delimiter: str = ";"
    export_encoding: str = "utf-8"
    export_quote_char: str = '"'
    export_line_terminator: ConcreteLineTerminator = "\r\n"
    export_include_header: bool = True

    # View & engine settings
    memory_mode: MemoryMode = "auto"
    memory_custom_budget_mb: int | None = None
    number_display_format: NumberDisplayFormat = "dot_only"

    # Tool preferences
    text_to_cols_trim_whitespace: bool = False
    date_dialog_target_format: str = "TT.MM.JJJJ"
    date_dialog_locale: Literal["de", "en"] = "de"

    # Last folder used by File -> Open (empty = unset; falls back to the home directory).
    last_open_dir: str = ""

    # Phase 50f: one-time manual formula recalculation notice & experimental Python/Polars opt-in.
    formula_manual_recalc_notice_shown: bool = False
    enable_python_code_expressions: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return {
            "schema_version": CONFIG_SCHEMA_VERSION,
            "import_all_as_text": bool(self.import_all_as_text),
            "import_trim_whitespace": bool(self.import_trim_whitespace),
            "import_has_header": bool(self.import_has_header),
            "import_date_target_format": str(self.import_date_target_format),
            "warn_jagged_rows_on_import": bool(self.warn_jagged_rows_on_import),
            "export_delimiter": str(self.export_delimiter),
            "export_encoding": str(self.export_encoding),
            "export_quote_char": str(self.export_quote_char),
            "export_line_terminator": str(self.export_line_terminator),
            "export_include_header": bool(self.export_include_header),
            "memory_mode": str(self.memory_mode),
            "memory_custom_budget_mb": self.memory_custom_budget_mb,
            "number_display_format": str(self.number_display_format),
            "text_to_cols_trim_whitespace": bool(self.text_to_cols_trim_whitespace),
            "date_dialog_target_format": str(self.date_dialog_target_format),
            "date_dialog_locale": str(self.date_dialog_locale),
            "last_open_dir": str(self.last_open_dir),
            "formula_manual_recalc_notice_shown": bool(self.formula_manual_recalc_notice_shown),
            "enable_python_code_expressions": bool(self.enable_python_code_expressions),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> UserConfig:
        """Fault-tolerantly construct a `UserConfig`, falling back to defaults on invalid values."""
        defaults = cls()

        raw_delim = data.get("export_delimiter")
        export_delimiter = (
            raw_delim
            if isinstance(raw_delim, str) and len(raw_delim) == 1 and raw_delim not in ("\r", "\n")
            else defaults.export_delimiter
        )

        raw_enc = data.get("export_encoding")
        export_encoding = (
            raw_enc.strip()
            if isinstance(raw_enc, str) and raw_enc.strip() and _is_text_encoding(raw_enc.strip())
            else defaults.export_encoding
        )

        raw_quote = data.get("export_quote_char")
        export_quote_char = (
            raw_quote
            if isinstance(raw_quote, str)
            and len(raw_quote) <= 1
            and raw_quote not in ("\r", "\n")
            else defaults.export_quote_char
        )
        if export_quote_char and export_quote_char == export_delimiter:
            export_quote_char = (
                defaults.export_quote_char if defaults.export_quote_char != export_delimiter else ""
            )

        raw_eol = data.get("export_line_terminator")
        export_line_terminator: ConcreteLineTerminator = (
            raw_eol  # type: ignore[assignment]
            if isinstance(raw_eol, str) and raw_eol in _VALID_LINE_TERMINATORS
            else defaults.export_line_terminator
        )

        raw_mem = data.get("memory_mode")
        memory_mode: MemoryMode = (
            raw_mem  # type: ignore[assignment]
            if isinstance(raw_mem, str) and raw_mem in _VALID_MEMORY_MODES
            else defaults.memory_mode
        )

        raw_budget = data.get("memory_custom_budget_mb")
        memory_custom_budget_mb: int | None
        if (
            isinstance(raw_budget, int)
            and not isinstance(raw_budget, bool)
            and 64 <= raw_budget <= 1_048_576
        ):
            memory_custom_budget_mb = raw_budget
        else:
            memory_custom_budget_mb = None

        raw_num_fmt = data.get("number_display_format")
        number_display_format: NumberDisplayFormat = (
            raw_num_fmt  # type: ignore[assignment]
            if isinstance(raw_num_fmt, str) and raw_num_fmt in _VALID_NUMBER_FORMATS
            else defaults.number_display_format
        )

        raw_locale = data.get("date_dialog_locale")
        date_dialog_locale: Literal["de", "en"] = (
            raw_locale  # type: ignore[assignment]
            if isinstance(raw_locale, str) and raw_locale in _VALID_LOCALES
            else defaults.date_dialog_locale
        )

        return cls(
            import_all_as_text=_read_bool(
                data, "import_all_as_text", defaults.import_all_as_text
            ),
            import_trim_whitespace=_read_bool(
                data, "import_trim_whitespace", defaults.import_trim_whitespace
            ),
            import_has_header=_read_bool(
                data, "import_has_header", defaults.import_has_header
            ),
            import_date_target_format=_read_non_empty_str(
                data, "import_date_target_format", defaults.import_date_target_format
            ),
            warn_jagged_rows_on_import=_read_bool(
                data, "warn_jagged_rows_on_import", defaults.warn_jagged_rows_on_import
            ),
            export_delimiter=export_delimiter,
            export_encoding=export_encoding,
            export_quote_char=export_quote_char,
            export_line_terminator=export_line_terminator,
            export_include_header=_read_bool(
                data, "export_include_header", defaults.export_include_header
            ),
            memory_mode=memory_mode,
            memory_custom_budget_mb=memory_custom_budget_mb,
            number_display_format=number_display_format,
            text_to_cols_trim_whitespace=_read_bool(
                data,
                "text_to_cols_trim_whitespace",
                defaults.text_to_cols_trim_whitespace,
            ),
            date_dialog_target_format=_read_non_empty_str(
                data, "date_dialog_target_format", defaults.date_dialog_target_format
            ),
            date_dialog_locale=date_dialog_locale,
            last_open_dir=(
                data["last_open_dir"].strip()
                if isinstance(data.get("last_open_dir"), str)
                else defaults.last_open_dir
            ),
            formula_manual_recalc_notice_shown=_read_bool(
                data,
                "formula_manual_recalc_notice_shown",
                defaults.formula_manual_recalc_notice_shown,
            ),
            enable_python_code_expressions=_read_bool(
                data,
                "enable_python_code_expressions",
                defaults.enable_python_code_expressions,
            ),
        )

    def to_export_config(self, path: Path) -> CsvExportConfig:
        """Build a `CsvExportConfig` initialized from the stored export defaults."""
        return CsvExportConfig(
            path=Path(path),
            encoding=self.export_encoding,
            delimiter=self.export_delimiter,
            quote_char=self.export_quote_char,
            line_terminator=self.export_line_terminator,
            include_header=self.export_include_header,
        )


def _legacy_unix_config_path() -> Path:
    """Return the XDG / `~/.config` path used on Linux (and legacy macOS installs)."""
    xdg_home = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg_home) if xdg_home else (Path.home() / ".config")
    return base / "ArpoGrid" / "config.json"


def default_config_path() -> Path:
    """Return the platform-specific default path to ArpoGrid's `config.json`.

    - If environment variable `ARPOGRID_CONFIG_PATH` is set (e.g. in tests), uses that path.
    - On Windows: `%APPDATA%\\ArpoGrid\\config.json` (fallback: `~/AppData/Roaming/...`).
    - On macOS: `~/Library/Application Support/ArpoGrid/config.json`.
    - On Linux: `$XDG_CONFIG_HOME/ArpoGrid/config.json` (fallback: `~/.config/...`).
    """
    override = os.environ.get(CONFIG_ENV_VAR, "").strip()
    if override:
        return Path(override)

    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA", "").strip()
        base = Path(appdata) if appdata else (Path.home() / "AppData" / "Roaming")
        return base / "ArpoGrid" / "config.json"

    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ArpoGrid" / "config.json"

    return _legacy_unix_config_path()


def load_user_config(path: Path | None = None) -> UserConfig:
    """Load `UserConfig` from JSON fault-tolerantly (never raises on missing or corrupt files).

    On macOS (`darwin`), when no explicit `path` or `ARPOGRID_CONFIG_PATH` override is set
    and the native `~/Library/Application Support/ArpoGrid/config.json` does not exist yet,
    falls back to reading a legacy `~/.config/ArpoGrid/config.json` (or `$XDG_CONFIG_HOME`)
    if present.
    """
    target = Path(path) if path is not None else default_config_path()
    if not target.is_file():
        if (
            path is None
            and sys.platform == "darwin"
            and not os.environ.get(CONFIG_ENV_VAR, "").strip()
        ):
            legacy_candidates = [_legacy_unix_config_path()]
            dot_config = Path.home() / ".config" / "ArpoGrid" / "config.json"
            if dot_config not in legacy_candidates:
                legacy_candidates.append(dot_config)
            found_legacy = next((cand for cand in legacy_candidates if cand.is_file()), None)
            if found_legacy is None:
                return UserConfig()
            target = found_legacy
        else:
            return UserConfig()
    try:
        with open(target, encoding="utf-8") as fh:
            raw_text = fh.read(1_048_576)
        parsed = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return UserConfig()
    if not isinstance(parsed, Mapping):
        return UserConfig()
    return UserConfig.from_dict(parsed)


def save_user_config(cfg: UserConfig, path: Path | None = None) -> Path:
    """Atomically write `cfg` as human-readable UTF-8 JSON via `.part` + `os.replace()`."""
    target = Path(path) if path is not None else default_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    payload = json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False) + "\n"
    try:
        with open(part_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        if os.name == "posix":
            try:
                os.chmod(part_path, 0o600)
            except OSError:
                pass
        for attempt in range(5):
            try:
                os.replace(part_path, target)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 4:
                    raise
                time.sleep(0.015 * (attempt + 1))
    except BaseException:
        try:
            part_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def reset_user_config(path: Path | None = None) -> UserConfig:
    """Reset the configuration file to factory defaults and return the fresh `UserConfig`."""
    fresh = UserConfig()
    save_user_config(fresh, path=path)
    return fresh
