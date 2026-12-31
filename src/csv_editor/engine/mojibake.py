"""Out-of-core Anti-Mojibaker: encoding-repair heuristics, preview, and sidecar streaming.

This module is strictly headless (no PySide6 imports) and operates out-of-core in
65,536-row batches using `TempStore` and `pa.OSFile` handles.
"""

from __future__ import annotations

import contextlib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
import pyarrow as pa

from csv_editor.engine._arrow_utils import build_pid_membership
from csv_editor.engine._codecs import canonical_codec_name
from csv_editor.engine._non_ascii_sampling import (
    NonAsciiSampleResult,
    scan_non_ascii_samples,
)
from csv_editor.engine.overlay import EditOverlay
from csv_editor.engine.temp_store import TempStore
from csv_editor.engine.types import (
    BATCH_SIZE,
    INSERTED_ROW_BIT,
    CancelToken,
    ColumnRef,
    ProgressCallback,
    TableSnapshot,
    noop_progress,
)
from csv_editor.i18n import t

if TYPE_CHECKING:
    from csv_editor.engine.csv_engine import CsvEngine

# Common European + Cyrillic special character sets + custom user support
CHARSET_PRESETS: dict[str, str] = {
    "de": "äöüßÄÖÜ€",
    "fr": "éèêëàâçùûüîïôœæÉÈÊËÀÂÇÙÛÜÎÏÔŒÆ€",
    "es": "áéíóúüñ¿¡ÁÉÍÓÚÜÑ€",
    "tr": "çğıöşüÇĞİÖŞÜâîûÂÎÛ₺€",
    "da_no": "æøåÆØÅéÉ€",
    "sv_fi": "åäöÅÄÖéÉ€",
    "pl": "ąćęłńóśźżĄĆĘŁŃÓŚŹŻ€",
    "cs_sk": "áčďéěíňóřšťúůýžĺľŕôäÁČĎÉĚÍŇÓŘŠŤÚŮÝŽĹĽŔÔÄ€",
    "pt": "áàâãçéêíóôõúüÁÀÂÃÇÉÊÍÓÔÕÚÜ€",
    "it": "àèéìíîòóùúÀÈÉÌÍÎÒÓÙÚ€",
    "nl": "áéíóúàèëïöüĳÁÉÍÓÚÀÈËÏÖÜĲ€",
    "ru": "абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ₽№",
}

CHARSET_PRESET_LABELS: dict[str, str] = {
    "de": "Deutsch (äöüßÄÖÜ€)",
    "fr": "Französisch (éèêëàâçùûüîïôœæ…)",
    "es": "Spanisch (áéíóúüñ¿¡…)",
    "tr": "Türkisch (çğıöşüÇĞİÖŞÜ…)",
    "da_no": "Dänisch / Norwegisch (æøåÆØÅ…)",
    "sv_fi": "Schwedisch / Finnisch (åäöÅÄÖ…)",
    "pl": "Polnisch (ąćęłńóśźż…)",
    "cs_sk": "Tschechisch / Slowakisch (áčďéěíňóřšťúůýž…)",
    "pt": "Portugiesisch (áàâãçéêíóôõú…)",
    "it": "Italienisch (àèéìíîòóùú…)",
    "nl": "Niederländisch (áéíóúàèëïöü…)",
    "ru": "Russisch / Kyrillisch (абвгд…АБВГД…)",
}


def get_charset_preset_labels() -> dict[str, str]:
    """Return localized display labels for the target charset presets."""
    return {
        "de": t("engine.mojibake.charset_de"),
        "fr": t("engine.mojibake.charset_fr"),
        "es": t("engine.mojibake.charset_es"),
        "tr": t("engine.mojibake.charset_tr"),
        "da_no": t("engine.mojibake.charset_da_no"),
        "sv_fi": t("engine.mojibake.charset_sv_fi"),
        "pl": t("engine.mojibake.charset_pl"),
        "cs_sk": t("engine.mojibake.charset_cs_sk"),
        "pt": t("engine.mojibake.charset_pt"),
        "it": t("engine.mojibake.charset_it"),
        "nl": t("engine.mojibake.charset_nl"),
        "ru": t("engine.mojibake.charset_ru"),
    }


SUPPORTED_ENCODINGS: tuple[str, ...] = (
    "cp1252",
    "latin-1",
    "iso-8859-15",
    "cp1250",
    "cp1254",
    "cp1251",
    "cp850",
    "mac_roman",
    "utf-8",
)

_ONE_BYTE_ENCODINGS: tuple[str, ...] = (
    "cp1252",
    "latin-1",
    "iso-8859-15",
    "cp1250",
    "cp1254",
    "cp1251",
    "cp850",
    "mac_roman",
)

_ENCODING_LABELS: dict[str, str] = {
    "cp1252": "Windows-1252",
    "latin-1": "Latin-1 (ISO-8859-1)",
    "iso-8859-15": "ISO-8859-15",
    "cp1250": "Windows-1250",
    "cp1254": "Windows-1254",
    "cp1251": "Windows-1251",
    "cp850": "CP850 (DOS)",
    "mac_roman": "Mac Roman",
    "utf-8": "UTF-8",
}


def get_encoding_display_labels() -> dict[str, str]:
    """Return localized human-friendly labels for `SUPPORTED_ENCODINGS`."""
    return {
        "cp1252": t("engine.mojibake.enc_cp1252"),
        "latin-1": t("engine.mojibake.enc_latin1"),
        "iso-8859-15": t("engine.mojibake.enc_iso8859_15"),
        "cp1250": t("engine.mojibake.enc_cp1250"),
        "cp1254": t("engine.mojibake.enc_cp1254"),
        "cp1251": t("engine.mojibake.enc_cp1251"),
        "cp850": t("engine.mojibake.enc_cp850"),
        "mac_roman": t("engine.mojibake.enc_mac_roman"),
        "utf-8": t("engine.mojibake.enc_utf8"),
    }

_DOUBLE_MOJIBAKE_ENCODINGS: tuple[str, ...] = _ONE_BYTE_ENCODINGS
_SLOPPY_WIN_GAPS: dict[str, frozenset[str]] = {
    "cp1252": frozenset("\x81\x8d\x8f\x90\x9d"),
    "cp1250": frozenset("\x81\x83\x88\x90\x98"),
    "cp1254": frozenset("\x81\x8d\x8e\x8f\x90\x9d\x9e"),
    "cp1251": frozenset("\x98"),
}
_CP1252_GAP_CHARS: frozenset[str] = _SLOPPY_WIN_GAPS["cp1252"]
_BROKEN_BOM_PREFIXES: tuple[str, ...] = ("\ufeff", "ï»¿", "Ã¯Â»Â¿")
DEFAULT_REPAIRED_COL_SUFFIX: str = "_repariert"
MAX_MOJIBAKE_PASSES: int = 5


def _strip_bom_prefixes(text: str) -> str:
    """Repeatedly strip literal and mojibake UTF-8 BOM prefixes regardless of order/count."""
    cleaned = text
    while True:
        for prefix in _BROKEN_BOM_PREFIXES:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :]
                break
        else:
            return cleaned


def _encode_text(text: str, encode_as: str) -> bytes:
    """Encode `text` using `encode_as`, with Sloppy C1-gap fallback for Windows-125x."""
    try:
        return text.encode(encode_as)
    except UnicodeEncodeError:
        canon = canonical_codec_name(encode_as)
        gaps = _SLOPPY_WIN_GAPS.get(canon) if canon is not None else None
        if not gaps:
            raise
        out = bytearray()
        for ch in text:
            if ch in gaps:
                out.append(ord(ch))
            else:
                out.extend(ch.encode(encode_as))
        return bytes(out)


def clean_header_name(
    name: str,
    encode_as: str,
    decode_as: str,
    passes: int = 1,
    only_suspicious: bool = True,
    target_chars: str = CHARSET_PRESETS["de"],
) -> str:
    """Strip broken BOM prefixes (`ï»¿`, `Ã¯Â»Â¿`, `\\ufeff`) and repair mojibake in headers."""
    cleaned = _strip_bom_prefixes(name)
    repaired = repair_value(
        cleaned,
        encode_as=encode_as,
        decode_as=decode_as,
        passes=passes,
        only_suspicious=only_suspicious,
        target_chars=target_chars,
    )
    res = _strip_bom_prefixes(str(repaired) if repaired is not None else cleaned)
    return res if res.strip() else name


@dataclass(frozen=True, slots=True)
class MojibakeCandidate:
    """Ranked hypothesis for repairing mojibake in a column."""

    label: str
    encode_as: str
    decode_as: str
    passes: int
    score: float
    sample_pairs: list[tuple[str, str]]
    matched_count: int = 0
    total_samples: int = 0


@dataclass(frozen=True, slots=True)
class MojibakeRepairConfig:
    """Configuration for out-of-core mojibake repair across one or more columns."""

    col_ids: list[str]
    encode_as: str
    decode_as: str
    passes: int = 1
    only_suspicious: bool = True
    target_chars: str = CHARSET_PRESETS["de"]
    in_place: bool = True
    new_col_suffix: str | None = None


_NON_ASCII_OR_CTRL_RE = re.compile(r"[^\x20-\x7f\t\n\r]")
_NON_ASCII_POLARS_RE: str = r"[^\x00-\x7F]"
_MAX_REPAIR_MEMO_ENTRIES: int = 16_384

# Standard typographic punctuation that is valid next to target characters (preserves
# Hypothesis invariance for 'Ä–', 'Ä…', 'Ä†', 'Ö–Ü…ß“', etc. under `only_suspicious=True`).
_SAFE_TYPOGRAPHY_CHARS: frozenset[str] = frozenset("„“”‘’–—…•†‡«»‹›")

# Neutral Class-2 punctuation/symbols/numbers allowed in clean prose.
_NEUTRAL_SYMBOL_CHARS: frozenset[str] = (
    _SAFE_TYPOGRAPHY_CHARS
    | frozenset("‚§°©®™²³¹½¼¾×÷±µ·¡¿£¥¢₽₺№→←↑↓↔⇒≥≤≠≈∞∑√✓✔✗✕★☆\u00a0")
)

# Non-ASCII punctuation/connectors that may legitimately appear between letters in prose.
_WORD_INTERNAL_ALLOWED_PUNCT: frozenset[str] = frozenset("’‘–—…·•†‡×÷")

# Non-ASCII punctuation that may legitimately precede a lowercase letter at word start.
_WORD_INITIAL_ALLOWED_PUNCT: frozenset[str] = frozenset("„“”‘’«»‹›¡¿–—…•†‡")

# Class-3 mojibake artifact symbols that almost never appear in normal prose.
_CLASS3_ARTIFACT_CHARS: frozenset[str] = frozenset("¤¦¬¶¸¨¯´ˆ˜")

_ESZETT_PRECEDING_VOWELS: frozenset[str] = frozenset("aeiouyäöüAEIOUYÄÖÜ")
_WIN_EURO_ENCODINGS: frozenset[str] = frozenset(("cp1252", "cp1250", "cp1254"))
_UTF8_SELF_COLLIDE_LEADS: frozenset[str] = frozenset("ÂÃÄÅ")


@dataclass(frozen=True, slots=True)
class _TextProfile:
    """3-class character & word-context profile of a string for mojibake heuristics."""

    c1_target: int
    c2_neutral: int
    c3_mojibake: int
    ctrl: int
    anom_punct: int
    anom_case: int
    anom_eszett: int
    cyrillic: int
    greek: int
    all_safe_utf8: bool
    anom_punct_indices: frozenset[int]

    @property
    def total_anomalies(self) -> int:
        return self.anom_punct + self.anom_case + self.anom_eszett

    @property
    def non_ascii_total(self) -> int:
        return self.c1_target + self.c2_neutral + self.c3_mojibake


def _char_stats(text: str, target_set: frozenset[str]) -> tuple[int, int, int]:
    """Return `(expected_non_ascii, unexpected_non_ascii, control_or_replacement)` counts."""
    expected = 0
    unexpected = 0
    control = 0
    for ch in _NON_ASCII_OR_CTRL_RE.findall(text):
        code = ord(ch)
        if code < 128:
            control += 1
        elif ch == "\ufffd" or unicodedata.category(ch) == "Cc":
            control += 1
            unexpected += 1
        elif ch in target_set:
            expected += 1
        else:
            unexpected += 1
    return expected, unexpected, control


def _is_emoji_or_symbol_code(code: int) -> bool:
    """Return True for common symbol, arrow, math, dingbat, and emoji codepoints."""
    return (
        0x2100 <= code <= 0x22FF  # Letterlike (™, №), Number Forms, Arrows (→), Math (≥≤≠)
        or 0x25A0 <= code <= 0x27BF  # Geometric Shapes, Misc Symbols (★), Dingbats (✓)
        or 0x1F000 <= code <= 0x1FAFF  # SMP Emojis & Pictographs (🚀, 😀, flags, etc.)
        or code in (0x200D, 0xFE0E, 0xFE0F)  # ZWJ & Emoji Variation Selectors
    )


def _is_neutral_class2_char(ch: str) -> bool:
    """Return True if `ch` is a clean Class-2 international letter, typography, symbol or emoji."""
    if ch in _CLASS3_ARTIFACT_CHARS:
        return False
    if ch in _NEUTRAL_SYMBOL_CHARS:
        return True
    code = ord(ch)
    cat = unicodedata.category(ch)
    if cat in ("Cc", "Cs", "Co", "Cn", "Sk"):
        return False
    # International Latin letters (Latin-1 Supplement, Latin Ext-A/B, Latin Ext Additional)
    if cat.startswith("L") and (
        0x00C0 <= code <= 0x024F
        or 0x1E00 <= code <= 0x1EFF
        or 0x0370 <= code <= 0x052F  # Coherent Greek / Cyrillic letters
    ):
        return True
    # General Punctuation + Currency Symbols + Symbols/Arrows/Math/Dingbats/Emojis
    if 0x2000 <= code <= 0x20CF or _is_emoji_or_symbol_code(code):
        return True
    return False


def _is_plausible_repaired_char(ch: str, target_set: frozenset[str]) -> bool:
    """Return True if `ch` is plausible (ASCII, target charset, Latin/punct/symbols/emojis)."""
    code = ord(ch)
    if code < 128 or ch in target_set:
        return True
    if ch == "\ufffd" or unicodedata.category(ch) in ("Cc", "Cs", "Co", "Cn"):
        return False
    # Latin-1 Supplement + Latin Extended-A/B + Latin Extended Additional + Punct/Currency
    if (
        0x00A0 <= code <= 0x024F
        or 0x1E00 <= code <= 0x1EFF
        or 0x2000 <= code <= 0x20CF
        or _is_emoji_or_symbol_code(code)
    ):
        return True
    # Allow Greek / Cyrillic when explicitly part of target sets (blocks NKo/Hebrew/Syriac/CJK)
    if 0x0370 <= code <= 0x03FF:
        return any(0x0370 <= ord(tc) <= 0x03FF for tc in target_set)
    if 0x0400 <= code <= 0x052F:
        return any(0x0400 <= ord(tc) <= 0x052F for tc in target_set)
    return False


def _has_implausible_new_chars(orig: str, repaired: str, target_set: frozenset[str]) -> bool:
    """Return True if `repaired` introduces non-ASCII chars outside plausible target scripts."""
    orig_chars = set(orig)
    for ch in repaired:
        if (
            ord(ch) >= 128
            and ch not in orig_chars
            and not _is_plausible_repaired_char(ch, target_set)
        ):
            return True
    return False


def _analyze_text(text: str, target_set: frozenset[str]) -> _TextProfile:
    """Compute the 3-class character & word-context anomaly profile of `text`."""
    c1 = 0
    c2 = 0
    c3 = 0
    ctrl = 0
    anom_punct = 0
    anom_case = 0
    anom_eszett = 0
    cyrillic = 0
    greek = 0
    all_safe_utf8 = "â€" not in text
    anom_punct_idxs: list[int] = []

    n = len(text)
    for i, ch in enumerate(text):
        code = ord(ch)
        if code < 128:
            if code < 32 and ch not in ("\t", "\n", "\r") or code == 0x7F:
                ctrl += 1
                all_safe_utf8 = False
            continue

        cat = unicodedata.category(ch)
        if ch == "\ufffd" or cat in ("Cc", "Cs", "Co", "Cn"):
            ctrl += 1
            c3 += 1
            all_safe_utf8 = False
            continue

        if ch not in target_set and ch not in _SAFE_TYPOGRAPHY_CHARS:
            all_safe_utf8 = False

        if ch in target_set:
            c1 += 1
        elif _is_neutral_class2_char(ch):
            c2 += 1
        else:
            c3 += 1

        if cat.startswith("L"):
            if 0x0400 <= code <= 0x052F:
                cyrillic += 1
            elif 0x0370 <= code <= 0x03FF:
                greek += 1

            # Case anomaly checks for non-ASCII letters inside words
            if ch.isupper():
                prev_lower = i > 0 and text[i - 1].islower()
                prev_upper_next_lower = (
                    i > 0
                    and text[i - 1].isupper()
                    and i + 1 < n
                    and text[i + 1].islower()
                )
                if prev_lower or prev_upper_next_lower:
                    anom_case += 1
            elif ch.islower():
                if (
                    (i == 0 or not text[i - 1].isalpha())
                    and i + 1 < n
                    and text[i + 1].isupper()
                ):
                    anom_case += 1
                if ch == "ß" and (i == 0 or text[i - 1] not in _ESZETT_PRECEDING_VOWELS):
                    anom_eszett += 1
        elif cat not in ("Sk", "Zs"):
            # Word-context punct/symbol anomalies (M„rz, Gr”áe, Wroc³aw, ™ffnung, Ä°stanbul)
            prev_alpha = i > 0 and text[i - 1].isalpha()
            next_alpha = i + 1 < n and text[i + 1].isalpha()
            if prev_alpha and next_alpha and ch not in _WORD_INTERNAL_ALLOWED_PUNCT:
                anom_punct += 1
                anom_punct_idxs.append(i)
            elif (
                (i == 0 or text[i - 1].isspace())
                and i + 1 < n
                and text[i + 1].islower()
                and ch not in _WORD_INITIAL_ALLOWED_PUNCT
                and ch not in target_set
            ):
                anom_punct += 1
                anom_punct_idxs.append(i)

    return _TextProfile(
        c1_target=c1,
        c2_neutral=c2,
        c3_mojibake=c3,
        ctrl=ctrl,
        anom_punct=anom_punct,
        anom_case=anom_case,
        anom_eszett=anom_eszett,
        cyrillic=cyrillic,
        greek=greek,
        all_safe_utf8=all_safe_utf8,
        anom_punct_indices=frozenset(anom_punct_idxs),
    )


def _count_fake_utf8_target_chars(
    raw: bytes, target_set: frozenset[str], encode_as: str
) -> int:
    """Count target chars in `raw` that are actually bytes inside 3- or 4-byte UTF-8 sequences.

    Prevents byte 0x80 (`€` in CP1252/CP1250/CP1254) inside `\\xe2\\x80..` typography
    sequences (e.g. `â€ž`, `â€“`, `â€”`, `â€¦`, `â€™`, `â€¢`) or 4-byte emojis (`ðŸš€`),
    as well as `â`/`œ` inside `\\xe2\\x80..` under FR/TR/PT presets, from being counted as
    lost target characters. 2-byte sequences (`Ä€`) are intentionally excluded to preserve
    German typography invariance.
    """
    canon = canonical_codec_name(encode_as)
    if canon not in _WIN_EURO_ENCODINGS:
        return 0
    fake = 0
    i = 0
    n = len(raw)
    while i < n:
        b = raw[i]
        if b < 0x80:
            i += 1
        elif 0xC2 <= b <= 0xDF:
            # 2-byte UTF-8: only treat 0x80 (€) as fake when the lead byte is NOT a target char
            # (preserves 'Ä€' under 'de' while fixing 'Ã€' -> 'À' and 'Ð€' -> 'Ѐ').
            if i + 1 < n and raw[i + 1] == 0x80 and "€" in target_set:
                try:
                    lead_ch = bytes([b]).decode(canon)
                except UnicodeDecodeError:
                    lead_ch = ""
                if lead_ch not in target_set:
                    fake += 1
            i += 2
        elif 0xE0 <= b <= 0xEF:
            if i + 2 < n:
                if b == 0xE2 and raw[i + 1] == 0x80:
                    # All 3 bytes of \xe2\x80\x80..bf are UTF-8 typography bytes
                    for seq_b in (b, raw[i + 1], raw[i + 2]):
                        try:
                            ch = bytes([seq_b]).decode(canon)
                        except UnicodeDecodeError:
                            continue
                        if ch in target_set:
                            fake += 1
                else:
                    if raw[i + 1] == 0x80 and "€" in target_set:
                        fake += 1
                    if raw[i + 2] == 0x80 and "€" in target_set:
                        fake += 1
            i += 3
        elif 0xF0 <= b <= 0xF4:
            if i + 3 < n:
                for off in (0, 1, 2, 3):
                    try:
                        ch = bytes([raw[i + off]]).decode(canon)
                    except UnicodeDecodeError:
                        continue
                    if ch in target_set:
                        fake += 1
            i += 4
        else:
            i += 1
    return fake


def _loses_word_initial_title_case(orig: str, repaired: str) -> bool:
    """Return True if a 1-byte->1-byte repair turns word-initial uppercase non-ASCII lowercase."""
    if len(orig) != len(repaired):
        return False
    n = len(orig)
    for i, (oc, nc) in enumerate(zip(orig, repaired, strict=True)):
        if (
            oc != nc
            and ord(oc) >= 128
            and oc.isupper()
            and nc.islower()
            and (i == 0 or not orig[i - 1].isalpha())
            and i + 1 < n
            and orig[i + 1].islower()
        ):
            return True
    return False


def _cannibalizes_clean_symbol(
    orig: str, repaired: str, orig_profile: _TextProfile
) -> bool:
    """Return True if a 1-byte->1-byte repair turns a clean Class-2 symbol/punct into a letter."""
    if len(orig) != len(repaired):
        return False
    for i, (oc, nc) in enumerate(zip(orig, repaired, strict=True)):
        if (
            oc != nc
            and ord(oc) >= 128
            and not oc.isalpha()
            and nc.isalpha()
            and oc not in _CLASS3_ARTIFACT_CHARS
            and unicodedata.category(oc) not in ("Cc", "Cs", "Co", "Cn", "Sk")
            and i not in orig_profile.anom_punct_indices
        ):
            return True
    return False


def _is_script_coherence_violation(
    orig_prof: _TextProfile, new_prof: _TextProfile, *, is_utf8_collapse: bool
) -> bool:
    """Block 1-byte conversions that destroy coherent Cyrillic/Greek words into Latin."""
    if is_utf8_collapse:
        return False
    if orig_prof.cyrillic > 0 and new_prof.cyrillic < orig_prof.cyrillic:
        return True
    if orig_prof.greek > 0 and new_prof.greek < orig_prof.greek:
        return True
    return False


def _is_improvement(
    orig_stats: tuple[int, int, int],
    new_stats: tuple[int, int, int],
    orig_len: int = 0,
    new_len: int = 0,
    *,
    orig_text: str | None = None,
    new_text: str | None = None,
    target_set: frozenset[str] | None = None,
    encode_as: str | None = None,
    decode_as: str | None = None,
    orig_profile: _TextProfile | None = None,
    new_profile: _TextProfile | None = None,
    raw_bytes: bytes | None = None,
) -> bool:
    """Return True if `new_text` is strictly cleaner than `orig_text` under the 3-class model."""
    orig_exp, orig_unexp, orig_ctrl = orig_stats
    new_exp, new_unexp, new_ctrl = new_stats
    if new_ctrl > orig_ctrl:
        return False

    # Fallback path when called directly with only legacy tuple stats
    if orig_text is None or new_text is None or target_set is None:
        if new_exp > orig_exp and new_unexp <= orig_unexp:
            return True
        if new_unexp < orig_unexp and new_exp >= orig_exp:
            return True
        return new_ctrl < orig_ctrl and new_unexp <= orig_unexp and new_exp >= orig_exp

    if _has_implausible_new_chars(orig_text, new_text, target_set):
        return False

    op = orig_profile if orig_profile is not None else _analyze_text(orig_text, target_set)
    np = new_profile if new_profile is not None else _analyze_text(new_text, target_set)

    canon_dec = canonical_codec_name(decode_as) if decode_as is not None else None
    is_utf8_collapse = (
        (canon_dec == "utf-8" or decode_as is None)
        and len(new_text) < len(orig_text)
    )

    if _is_script_coherence_violation(op, np, is_utf8_collapse=is_utf8_collapse):
        return False

    if is_utf8_collapse:
        orig_non_ascii_cnt = Counter(ch for ch in orig_text if ord(ch) >= 128)
        new_non_ascii_cnt = Counter(ch for ch in new_text if ord(ch) >= 128)
        added_non_ascii = new_non_ascii_cnt - orig_non_ascii_cnt
        all_added_are_target = bool(added_non_ascii) and all(
            ch in target_set for ch in added_non_ascii
        )
        # Preserve pure target + standard typography strings (e.g. 'Ä–', 'Ä…', 'Ä†', 'Ä€')
        # unless every collapsed output char is itself a target char (e.g. pt 'Ã€'->'À',
        # cs_sk 'Ä›'->'ě', 'ÄŽ'->'Ď').
        if op.all_safe_utf8 and not all_added_are_target:
            return False

        fake_target = 0
        if encode_as is not None:
            if raw_bytes is None:
                try:
                    raw_bytes = _encode_text(orig_text, encode_as)
                except (UnicodeEncodeError, LookupError):
                    raw_bytes = None
            if raw_bytes is not None:
                fake_target = _count_fake_utf8_target_chars(raw_bytes, target_set, encode_as)

        eff_orig_c1 = max(0, op.c1_target - fake_target)
        lost_real_c1 = max(0, eff_orig_c1 - np.c1_target)
        non_ascii_drop = op.non_ascii_total - np.non_ascii_total

        if np.ctrl > op.ctrl or np.c3_mojibake > op.c3_mojibake:
            return False
        # Note: do NOT veto UTF-8 multi-byte collapse on `np.total_anomalies` because valid
        # UTF-8 strings can legitimately contain CamelCase like 'àÀ' or 'müllerÄpfel'.
        # Clean UTF-8 collapse with no lost real target chars (covers „Hallo“, 2024–2025,
        # A — B, mehr…, it’s, • item, Café “Pro”, Brand™, Müller 🚀, für, etc.)
        if lost_real_c1 == 0 and non_ascii_drop > 0:
            return True
        if all_added_are_target and non_ascii_drop > 0:
            return True
        # UTF-8 collapse where a real target char happened to be a UTF-8 lead byte
        # (e.g. 'Ã‡aÄŸlar' -> 'Çağlar', 'Ä°stanbul' -> 'İstanbul' under 'de'):
        if non_ascii_drop > lost_real_c1:
            return True
        if (op.total_anomalies - np.total_anomalies) > 0 and non_ascii_drop >= lost_real_c1:
            return True
        if (op.c3_mojibake - np.c3_mojibake) > lost_real_c1:
            return True
        return False

    # --- 1-byte <-> 1-byte (or same-length) conversion ---
    if np.c3_mojibake > op.c3_mojibake:
        return False
    if np.total_anomalies > op.total_anomalies:
        return False
    if _loses_word_initial_title_case(orig_text, new_text):
        return False
    if _cannibalizes_clean_symbol(orig_text, new_text, op):
        return False

    # Eliminated C1 controls / Class-3 mojibake artifacts (e.g. M\x9fller, M¸ller, ¯ó³æ)
    if np.c3_mojibake < op.c3_mojibake and np.c1_target >= op.c1_target:
        return True
    # Fixed word-context / case anomalies (e.g. M„rz, Gr”áe, ™ffnung, MŸller, Stra§e, Wroc³aw)
    if np.total_anomalies < op.total_anomalies and np.c1_target >= op.c1_target:
        return True
    # Genuine target-language gain without degrading anomalies, Class-3, title-case or symbols
    # (e.g. Žrger -> Ärger, šber -> Über, Schšn -> Schön, äåíü -> день under ru)
    if np.c1_target > op.c1_target:
        return True
    return False


def _quality_rank_score(
    orig: str,
    candidate: str,
    orig_prof: _TextProfile,
    cand_prof: _TextProfile,
    *,
    fake_target: int = 0,
) -> float:
    """Compute a monotonic cleanliness improvement score for comparing multi-pass candidates."""
    eff_orig_c1 = max(0, orig_prof.c1_target - fake_target)
    d_c1 = cand_prof.c1_target - eff_orig_c1
    d_c3 = orig_prof.c3_mojibake - cand_prof.c3_mojibake
    d_anom = orig_prof.total_anomalies - cand_prof.total_anomalies
    d_len = len(orig) - len(candidate)
    d_non_ascii = orig_prof.non_ascii_total - cand_prof.non_ascii_total
    return (
        d_c1 * 4.0
        + d_c3 * 3.5
        + d_anom * 4.0
        + max(0, d_len) * 2.5
        + max(0, d_non_ascii) * 1.5
    )


def repair_value(
    value: Any,
    encode_as: str,
    decode_as: str,
    passes: int = 1,
    only_suspicious: bool = True,
    target_chars: str = CHARSET_PRESETS["de"],
    _target_set: frozenset[str] | None = None,
) -> Any:
    """Repair a single cell value using `encode_as -> decode_as` re-decoding.

    When `only_suspicious=True`, already-clean values are left untouched, multi-pass
    (2x/3x) candidates are evaluated against both the original string and the current
    best pass so nested mojibake never stalls after Pass 1, and any conversion that
    fails or degrades text quality safely falls back to the best clean result.
    """
    if value is None or not isinstance(value, str) or not value or value.isascii():
        return value

    num_passes = max(1, int(passes))
    target_set = _target_set if _target_set is not None else frozenset(target_chars)
    orig_stats = _char_stats(value, target_set)
    orig_prof = _analyze_text(value, target_set)
    canon_dec = canonical_codec_name(decode_as)

    if only_suspicious:
        has_utf8_self_lead = canon_dec == "utf-8" and any(
            ch in _UTF8_SELF_COLLIDE_LEADS for ch in value
        )
        if not has_utf8_self_lead:
            if orig_stats[1] == 0 and orig_stats[2] == 0:
                return value
            if canon_dec == "utf-8" and orig_prof.all_safe_utf8:
                return value

    cur = value
    cur_prof = orig_prof
    cur_stats = orig_stats
    best = value
    best_prof = orig_prof
    best_stats = orig_stats
    best_rank = 0.0
    made_pass = False

    for _ in range(num_passes):
        try:
            raw_bytes = _encode_text(cur, encode_as)
            nxt = raw_bytes.decode(decode_as)
        except (UnicodeEncodeError, UnicodeDecodeError, LookupError):
            if only_suspicious or made_pass:
                return best
            return value

        if nxt == cur:
            break

        made_pass = True
        prev = cur
        prev_prof = cur_prof
        prev_stats = cur_stats
        cur = nxt

        if only_suspicious:
            cur_stats = _char_stats(cur, target_set)
            cur_prof = _analyze_text(cur, target_set)

            # Evaluate Pass p against predecessor pass AND against original value so
            # 2x/3x mojibake (e.g. „Hallo“, Çağlar, İstanbul, fÃƒÆ’Ã‚Â¼r) never stalls at Pass 1.
            improves_prev = _is_improvement(
                prev_stats,
                cur_stats,
                orig_len=len(prev),
                new_len=len(cur),
                orig_text=prev,
                new_text=cur,
                target_set=target_set,
                encode_as=encode_as,
                decode_as=decode_as,
                orig_profile=prev_prof,
                new_profile=cur_prof,
                raw_bytes=raw_bytes,
            )
            improves_best = (
                improves_prev
                if best == prev
                else _is_improvement(
                    best_stats,
                    cur_stats,
                    orig_len=len(best),
                    new_len=len(cur),
                    orig_text=best,
                    new_text=cur,
                    target_set=target_set,
                    encode_as=encode_as,
                    decode_as=decode_as,
                    orig_profile=best_prof,
                    new_profile=cur_prof,
                )
            )
            improves_orig = (
                improves_prev
                if prev == value
                else _is_improvement(
                    orig_stats,
                    cur_stats,
                    orig_len=len(value),
                    new_len=len(cur),
                    orig_text=value,
                    new_text=cur,
                    target_set=target_set,
                    encode_as=encode_as,
                    decode_as=decode_as,
                    orig_profile=orig_prof,
                    new_profile=cur_prof,
                )
            )

            fake_orig = (
                _count_fake_utf8_target_chars(raw_bytes, target_set, encode_as)
                if prev == value and canon_dec == "utf-8"
                else 0
            )
            cur_rank = _quality_rank_score(
                value, cur, orig_prof, cur_prof, fake_target=fake_orig
            )

            if (improves_best or (improves_prev and improves_orig)) and (
                best == value or cur_rank >= best_rank
            ):
                best = cur
                best_prof = cur_prof
                best_stats = cur_stats
                best_rank = cur_rank
                # Only early-stop when strictly ASCII + Class-1 target (0 neutral/mojibake)
                if cur_stats[1] == 0 and cur_stats[2] == 0 and cur_prof.total_anomalies == 0:
                    return best
        else:
            best = cur

    if only_suspicious:
        if best == value:
            return value
        return (
            best
            if _is_improvement(
                orig_stats,
                best_stats,
                orig_len=len(value),
                new_len=len(best),
                orig_text=value,
                new_text=best,
                target_set=target_set,
                encode_as=encode_as,
                decode_as=decode_as,
                orig_profile=orig_prof,
                new_profile=best_prof,
            )
            else value
        )
    return best


def _raw_redecode(text: str, encode_as: str, decode_as: str, passes: int) -> str | None:
    """Apply `encode_as -> decode_as` unconditionally `passes` times, or None on codec error."""
    cur = text
    for _ in range(passes):
        try:
            nxt = _encode_text(cur, encode_as).decode(decode_as)
        except (UnicodeEncodeError, UnicodeDecodeError, LookupError):
            return None
        if nxt == cur:
            break
        cur = nxt
    return cur


def _build_curated_hypotheses() -> list[tuple[str, str, int]]:
    """Return curated `(encode_as, decode_as, passes)` hypotheses (no `encode_as='utf-8'`)."""
    combos: list[tuple[str, str, int]] = []
    # 1. All 1-byte -> utf-8 (1x, 2x, 3x passes — evaluated in pass order 1 -> 2 -> 3)
    for enc in _ONE_BYTE_ENCODINGS:
        for p in (1, 2, 3):
            combos.append((enc, "utf-8", p))

    # 2. Realistic 1-byte <-> cp1252 / latin-1 pairs (1x pass)
    seen: set[tuple[str, str, int]] = set(combos)
    legacy_others = ("cp850", "mac_roman", "cp1250", "cp1254", "cp1251", "iso-8859-15")
    for other in legacy_others:
        for pair in (
            ("cp1252", other, 1),
            (other, "cp1252", 1),
            ("latin-1", other, 1),
            (other, "latin-1", 1),
        ):
            if pair not in seen:
                seen.add(pair)
                combos.append(pair)
    for pair in (("cp1252", "latin-1", 1), ("latin-1", "cp1252", 1)):
        if pair not in seen:
            seen.add(pair)
            combos.append(pair)
    return combos


def _format_candidate_label(encode_as: str, decode_as: str, passes: int) -> str:
    enc_lbl = _ENCODING_LABELS.get(encode_as, encode_as)
    dec_lbl = _ENCODING_LABELS.get(decode_as, decode_as)
    if passes > 1:
        return t("engine.mojibake.candidate_double", dec=dec_lbl, enc=enc_lbl, passes=passes)
    return t("engine.mojibake.candidate_single", dec=dec_lbl, enc=enc_lbl)


def detect_mojibake_candidates(
    samples: list[str],
    expected_chars: str = CHARSET_PRESETS["de"],
    max_candidates: int = 8,
    max_pairs: int = 25,
) -> list[MojibakeCandidate]:
    """Rank encoding-repair hypotheses using global net-balance scoring over all samples."""
    non_ascii = [s for s in samples if isinstance(s, str) and s and not s.isascii()]
    if not non_ascii:
        return []

    target_set = frozenset(expected_chars)
    orig_profiles = [_analyze_text(s, target_set) for s in non_ascii]
    total_samples = len(non_ascii)
    combos = _build_curated_hypotheses()

    # Track per-(enc, dec, passes) outputs and raw net scores to gate 2x/3x passes
    pass_results: dict[tuple[str, str, int], tuple[list[str], float]] = {}
    ranked: list[MojibakeCandidate] = []

    for enc, dec, passes in combos:
        is_utf8_target = dec == "utf-8"
        improved_count = 0
        damaged_count = 0
        net_score = 0.0
        pairs: list[tuple[str, str]] = []
        repaired_outputs: list[str] = []

        for s, orig_prof in zip(non_ascii, orig_profiles, strict=True):
            repaired = repair_value(
                s,
                encode_as=enc,
                decode_as=dec,
                passes=passes,
                only_suspicious=True,
                target_chars=expected_chars,
                _target_set=target_set,
            )
            rep_str = repaired if isinstance(repaired, str) else s
            repaired_outputs.append(rep_str)

            if rep_str != s:
                improved_count += 1
                new_prof = _analyze_text(rep_str, target_set)
                fake_t = 0
                if is_utf8_target:
                    try:
                        raw_b = _encode_text(s, enc)
                    except (UnicodeEncodeError, LookupError):
                        raw_b = None
                    if raw_b is not None:
                        fake_t = _count_fake_utf8_target_chars(raw_b, target_set, enc)
                gain = _quality_rank_score(s, rep_str, orig_prof, new_prof, fake_target=fake_t)
                net_score += max(gain, 1.0)
                if len(pairs) < max_pairs:
                    pairs.append((s, rep_str))
            else:
                # Global consistency check (no cherry-picking): penalize hypotheses that
                # would break or degrade already-clean samples when applied globally.
                raw_out = _raw_redecode(s, enc, dec, passes)
                if is_utf8_target:
                    if orig_prof.c3_mojibake == 0 and orig_prof.total_anomalies == 0:
                        if raw_out is None:
                            # Mild drag for already-valid UTF-8 in a mixed table
                            net_score -= 1.0
                        elif raw_out != s:
                            damaged_count += 1
                            net_score -= 5.0
                else:
                    if raw_out is None:
                        damaged_count += 1
                        net_score -= 4.0
                    elif raw_out != s:
                        damaged_count += 1
                        raw_prof = _analyze_text(raw_out, target_set)
                        penalty = 3.0
                        if raw_prof.c1_target < orig_prof.c1_target:
                            penalty += (orig_prof.c1_target - raw_prof.c1_target) * 5.0
                        if raw_prof.c3_mojibake > orig_prof.c3_mojibake:
                            penalty += (raw_prof.c3_mojibake - orig_prof.c3_mojibake) * 4.5
                        if raw_prof.total_anomalies > orig_prof.total_anomalies:
                            penalty += (
                                raw_prof.total_anomalies - orig_prof.total_anomalies
                            ) * 4.5
                        if _has_implausible_new_chars(s, raw_out, target_set):
                            penalty += 6.0
                        if _is_script_coherence_violation(
                            orig_prof, raw_prof, is_utf8_collapse=False
                        ):
                            penalty += 8.0
                        net_score -= penalty

        pass_results[(enc, dec, passes)] = (repaired_outputs, net_score)

        if improved_count == 0 or net_score <= 0.0:
            continue
        if not is_utf8_target and damaged_count >= improved_count:
            continue

        # 2x / 3x candidates only appear when the extra pass genuinely improves at least
        # one sample beyond `passes - 1` with a strictly higher net score.
        if passes > 1:
            prev_entry = pass_results.get((enc, dec, passes - 1))
            if prev_entry is not None:
                prev_outputs, prev_net = prev_entry
                extra_improved = sum(
                    1
                    for r_cur, r_prev in zip(repaired_outputs, prev_outputs, strict=True)
                    if r_cur != r_prev
                )
                if extra_improved == 0 or net_score <= prev_net:
                    continue

        score = net_score + (improved_count / total_samples) * 10.0
        # Mild tie-breakers for practical preference (never override real net gains)
        if dec == "utf-8":
            score += 0.15
        if enc == "cp1252":
            score += 0.10
        if passes == 1:
            score += 0.05

        ranked.append(
            MojibakeCandidate(
                label=_format_candidate_label(enc, dec, passes),
                encode_as=enc,
                decode_as=dec,
                passes=passes,
                score=round(score, 3),
                sample_pairs=pairs,
                matched_count=improved_count,
                total_samples=total_samples,
            )
        )

    ranked.sort(key=lambda c: c.score, reverse=True)
    return ranked[:max_candidates]


def collect_non_ascii_scan_from_snapshot(
    snapshot: TableSnapshot,
    col_ref: ColumnRef,
    overlay: EditOverlay,
    temp_store: TempStore,
    max_samples: int = 200,
    max_scan_batches: int = 20,
    cancel: CancelToken | None = None,
    *,
    deep_scan: bool = False,
    progress: ProgressCallback = noop_progress,
) -> NonAsciiSampleResult:
    """Budgeted, deterministic single-column non-ASCII scan (with header tagging & shadow fix)."""
    live_phys_mask = None
    live_inserted_set: set[int] | None = None
    if snapshot.base_row_ids_path is not None:
        live_phys_mask, live_inserted_set = build_pid_membership(
            snapshot.base_row_ids_path,
            snapshot.total_rows,
            snapshot.physical_row_count,
            temp_store,
            cancel=cancel,
        )
    return scan_non_ascii_samples(
        snapshot,
        [col_ref],
        overlay,
        temp_store,
        live_phys_mask=live_phys_mask,
        live_inserted_set=live_inserted_set,
        max_samples=max_samples,
        max_scan_batches=max_scan_batches,
        deep_scan=deep_scan,
        cancel=cancel,
        progress=progress,
    )


def collect_non_ascii_sample(
    engine: CsvEngine,
    col_id: str,
    max_samples: int = 200,
    max_scan_batches: int = 20,
    cancel: CancelToken | None = None,
    *,
    deep_scan: bool = False,
    progress: ProgressCallback = noop_progress,
) -> list[str]:
    """Collect up to `max_samples` unique non-ASCII values from one column (projection pushdown)."""
    snapshot = engine.current_snapshot
    col_ref = next((c for c in snapshot.columns if c.col_id == col_id), None)
    if col_ref is None:
        raise KeyError(f"Unknown column id: {col_id!r}")

    overlay = engine._get_overlay_for(snapshot)  # noqa: SLF001
    temp_store = engine._temp_store  # noqa: SLF001
    return collect_non_ascii_sample_from_snapshot(
        snapshot=snapshot,
        col_ref=col_ref,
        overlay=overlay,
        temp_store=temp_store,
        max_samples=max_samples,
        max_scan_batches=max_scan_batches,
        cancel=cancel,
        deep_scan=deep_scan,
        progress=progress,
    )


def collect_non_ascii_sample_from_snapshot(
    snapshot: TableSnapshot,
    col_ref: ColumnRef,
    overlay: EditOverlay,
    temp_store: TempStore,
    max_samples: int = 200,
    max_scan_batches: int = 20,
    cancel: CancelToken | None = None,
    *,
    deep_scan: bool = False,
    progress: ProgressCallback = noop_progress,
) -> list[str]:
    """Low-level batch sampler collecting unique non-ASCII strings from a single column."""
    return collect_non_ascii_scan_from_snapshot(
        snapshot=snapshot,
        col_ref=col_ref,
        overlay=overlay,
        temp_store=temp_store,
        max_samples=max_samples,
        max_scan_batches=max_scan_batches,
        cancel=cancel,
        deep_scan=deep_scan,
        progress=progress,
    ).samples


def repair_column_mojibake_op(
    snapshot: TableSnapshot,
    config: MojibakeRepairConfig,
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
    *,
    changed_cell_col_ids_out: set[str] | None = None,
) -> tuple[tuple[ColumnRef, ...], EditOverlay, int]:
    """Stream-repair mojibake in `config.col_ids` into new sidecar Arrow IPC files.

    Non-string columns (`Int64`, `Float64`, `Boolean`, etc.) and unchanged columns are
    left completely untouched without writing sidecar IPC files. When provided,
    `changed_cell_col_ids_out` is populated with the `col_id`s where at least one live
    cell value changed.

    Returns `(updated_columns, updated_overlay, changed_cell_count)`.
    """
    col_map = {c.col_id: c for c in snapshot.columns}
    for cid in config.col_ids:
        if cid not in col_map:
            raise KeyError(f"Unknown column id: {cid!r}")

    target_set_ids = set(config.col_ids)
    if not target_set_ids:
        return snapshot.columns, overlay, 0

    if cancel is not None:
        cancel.raise_if_cancelled()

    string_target_ids = {
        c.col_id
        for c in snapshot.columns
        if c.col_id in target_set_ids and c.dtype == pl.String
    }
    if not string_target_ids:
        progress(100, t("engine.mojibake.done", changed=0))
        return snapshot.columns, overlay, 0

    phys_count = snapshot.physical_row_count
    num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE if phys_count > 0 else 0
    total_target_cols = len(string_target_ids)

    live_phys_mask = None
    live_inserted_set: set[int] | None = None
    if snapshot.base_row_ids_path is not None:
        live_phys_mask, live_inserted_set = build_pid_membership(
            snapshot.base_row_ids_path,
            snapshot.total_rows,
            phys_count,
            temp_store,
            cancel=cancel,
        )

    target_chars_set = frozenset(config.target_chars)
    enc = config.encode_as
    dec = config.decode_as
    passes = max(1, int(config.passes))
    only_susp = config.only_suspicious
    suffix = (
        config.new_col_suffix
        if config.new_col_suffix is not None and config.new_col_suffix.strip()
        else DEFAULT_REPAIRED_COL_SUFFIX
    )

    existing_col_ids = {c.col_id for c in snapshot.columns}
    name_counts: Counter[str] = Counter(c.name for c in snapshot.columns)

    def _alloc_new_col_id(base_id: str) -> str:
        idx = 1
        while True:
            cand = f"{base_id}_fix{idx}"
            if cand not in existing_col_ids:
                existing_col_ids.add(cand)
                return cand
            idx += 1

    def _alloc_new_col_name(base_name: str) -> str:
        cand = f"{base_name}{suffix}"
        if name_counts.get(cand, 0) == 0:
            name_counts[cand] = 1
            return cand
        idx = 2
        while True:
            cand_n = f"{base_name}{suffix}_{idx}"
            if name_counts.get(cand_n, 0) == 0:
                name_counts[cand_n] = 1
                return cand_n
            idx += 1

    def _alloc_in_place_col_name(old_name: str, cleaned_header: str) -> str:
        if cleaned_header == old_name:
            return old_name
        if name_counts[old_name] > 1:
            name_counts[old_name] -= 1
        else:
            name_counts.pop(old_name, None)
        if name_counts.get(cleaned_header, 0) == 0:
            name_counts[cleaned_header] = 1
            return cleaned_header
        idx = 2
        while True:
            cand_n = f"{cleaned_header}_{idx}"
            if name_counts.get(cand_n, 0) == 0:
                name_counts[cand_n] = 1
                return cand_n
            idx += 1

    def _series_to_pa_string(series: pl.Series) -> pa.Array:
        arr = series.to_arrow().cast(pa.string())
        if isinstance(arr, pa.ChunkedArray):
            arr = arr.combine_chunks()
        return arr

    updated_cols: list[ColumnRef] = []
    cur_overlay = overlay
    processed_cols = 0
    total_changed = 0

    progress(0, t("engine.mojibake.repairing"))

    created_sidecars: list[Path] = []
    try:
        for col in snapshot.columns:
            if col.col_id not in string_target_ids:
                updated_cols.append(col)
                continue

            if cancel is not None:
                cancel.raise_if_cancelled()

            col_edits = cur_overlay.get(col.col_id) or {}
            edits_by_batch: dict[int, list[tuple[int, Any]]] = {}
            inserted_all: dict[int, Any] = {}
            inserted_changed_updates: dict[int, Any] = {}
            col_inserted_changed = 0

            for pid, val in col_edits.items():
                if 0 <= pid < phys_count:
                    b_idx = pid // BATCH_SIZE
                    b_off = pid % BATCH_SIZE
                    bucket = edits_by_batch.get(b_idx)
                    if bucket is None:
                        edits_by_batch[b_idx] = [(b_off, val)]
                    else:
                        bucket.append((b_off, val))
                elif pid >= INSERTED_ROW_BIT:
                    if isinstance(val, str) and (
                        live_inserted_set is None or pid in live_inserted_set
                    ):
                        repaired_ins = repair_value(
                            val,
                            encode_as=enc,
                            decode_as=dec,
                            passes=passes,
                            only_suspicious=only_susp,
                            target_chars=config.target_chars,
                            _target_set=target_chars_set,
                        )
                        if isinstance(repaired_ins, str) and repaired_ins != val:
                            col_inserted_changed += 1
                            inserted_changed_updates[pid] = repaired_ins
                            inserted_all[pid] = repaired_ins
                        else:
                            inserted_all[pid] = val
                    else:
                        # Preserve non-str values (None, int, float/NaN, bool) and dead rows safely
                        inserted_all[pid] = val

            cleaned_header = clean_header_name(
                col.name,
                encode_as=enc,
                decode_as=dec,
                passes=passes,
                only_suspicious=only_susp,
                target_chars=config.target_chars,
            )
            header_changed = cleaned_header != col.name

            new_col_id: str | None = col.col_id if config.in_place else None
            physical_name: str = col.physical_name or col.col_id
            sidecar_path: Path | None = None
            col_phys_changed = 0

            if phys_count > 0:
                src_reader = (
                    temp_store.open_reader(col.ipc_path) if col.ipc_path is not None else None
                )
                src_col_idx = (
                    src_reader.schema.get_field_index(col.physical_name)
                    if src_reader is not None
                    else -1
                )

                def _load_batch(
                    b_idx: int,
                    target_field_name: str,
                    *,
                    _col: ColumnRef = col,
                    _src_reader: Any = src_reader,
                    _src_col_idx: int = src_col_idx,
                    _edits_by_batch: dict[int, list[tuple[int, Any]]] = edits_by_batch,
                ) -> tuple[pl.Series, pa.Array | None]:
                    expected_rows = min(BATCH_SIZE, phys_count - b_idx * BATCH_SIZE)
                    batch_edits = _edits_by_batch.get(b_idx)
                    direct_pa_arr: pa.Array | None = None

                    if (
                        _src_reader is not None
                        and _col.ipc_path is not None
                        and _src_col_idx >= 0
                        and b_idx < _src_reader.num_record_batches
                    ):
                        src_col = temp_store.get_column_batch(
                            _col.ipc_path, b_idx, _col.physical_name, use_cache=False
                        )
                        if len(src_col) > expected_rows:
                            src_col = src_col.slice(0, expected_rows)
                        s_raw = pl.from_arrow(src_col)
                        if isinstance(s_raw, pl.Series):
                            s_batch = s_raw.cast(pl.String, strict=False).rename(target_field_name)
                        else:
                            s_batch = pl.Series(
                                target_field_name,
                                [None if v is None else str(v) for v in src_col.to_pylist()],
                                dtype=pl.String,
                            )
                        if len(s_batch) < expected_rows:
                            pad = pl.repeat(
                                None, expected_rows - len(s_batch), dtype=pl.String, eager=True
                            ).alias(target_field_name)
                            s_batch = pl.concat([s_batch, pad], rechunk=False)
                        elif not batch_edits and pa.types.is_string(src_col.type):
                            direct_pa_arr = src_col
                    else:
                        s_batch = pl.repeat(
                            None, expected_rows, dtype=pl.String, eager=True
                        ).alias(target_field_name)

                    if batch_edits:
                        edit_idxs: list[int] = []
                        edit_vals: list[str | None] = []
                        for off, v in batch_edits:
                            if 0 <= off < expected_rows:
                                edit_idxs.append(off)
                                edit_vals.append(
                                    None
                                    if v is None
                                    else (v if isinstance(v, str) else str(v))
                                )
                        if edit_idxs:
                            s_batch = s_batch.scatter(edit_idxs, edit_vals)
                            direct_pa_arr = None

                    return s_batch, direct_pa_arr

                repair_memo: dict[str, str] = {}
                with contextlib.ExitStack() as col_stack:
                    writer: Any = None
                    schema: pa.Schema | None = None

                    for b_idx in range(num_batches):
                        if cancel is not None:
                            cancel.raise_if_cancelled()

                        s_batch, direct_pa_arr = _load_batch(b_idx, physical_name)

                        # Zero-copy fast-path: skip pure ASCII / all-null batches completely
                        non_ascii_mask = s_batch.is_not_null() & s_batch.str.contains(
                            _NON_ASCII_POLARS_RE
                        )
                        changed_idxs: list[int] = []
                        changed_vals: list[str] = []
                        if bool(non_ascii_mask.any()):
                            b_start = b_idx * BATCH_SIZE
                            hit_idx_s = non_ascii_mask.arg_true()
                            hit_idxs = hit_idx_s.to_list()
                            hit_vals = s_batch.gather(hit_idx_s).to_list()
                            for off_i, raw_s in zip(hit_idxs, hit_vals, strict=True):
                                if raw_s is None:
                                    continue
                                if (
                                    live_phys_mask is not None
                                    and not live_phys_mask[b_start + off_i]
                                ):
                                    continue
                                rep = repair_memo.get(raw_s)
                                if rep is None:
                                    rep_raw = repair_value(
                                        raw_s,
                                        encode_as=enc,
                                        decode_as=dec,
                                        passes=passes,
                                        only_suspicious=only_susp,
                                        target_chars=config.target_chars,
                                        _target_set=target_chars_set,
                                    )
                                    rep = rep_raw if isinstance(rep_raw, str) else str(rep_raw)
                                    if len(repair_memo) < _MAX_REPAIR_MEMO_ENTRIES:
                                        repair_memo[raw_s] = rep
                                if rep != raw_s:
                                    changed_idxs.append(off_i)
                                    changed_vals.append(rep)
                                    col_phys_changed += 1

                        if changed_idxs and writer is None:
                            if new_col_id is None:
                                new_col_id = _alloc_new_col_id(col.col_id)
                            physical_name = (
                                (col.physical_name or col.col_id)
                                if config.in_place
                                else new_col_id
                            )
                            schema = pa.schema([pa.field(physical_name, pa.string())])
                            sidecar_path = temp_store.next_path(prefix="sidecar", suffix=".arrow")
                            writer = col_stack.enter_context(
                                temp_store.create_writer(sidecar_path, schema)
                            )
                            created_sidecars.append(sidecar_path)
                            for prev_b in range(b_idx):
                                if cancel is not None:
                                    cancel.raise_if_cancelled()
                                prev_s, prev_direct = _load_batch(prev_b, physical_name)
                                prev_arr = (
                                    prev_direct
                                    if prev_direct is not None
                                    else _series_to_pa_string(prev_s)
                                )
                                writer.write_batch(
                                    pa.RecordBatch.from_arrays([prev_arr], schema=schema)
                                )

                        if writer is not None and schema is not None:
                            if changed_idxs:
                                s_batch = s_batch.scatter(changed_idxs, changed_vals)
                                arr = _series_to_pa_string(s_batch)
                            elif direct_pa_arr is not None:
                                arr = direct_pa_arr
                            else:
                                arr = _series_to_pa_string(s_batch)
                            writer.write_batch(pa.RecordBatch.from_arrays([arr], schema=schema))

                        overall_pct = min(
                            99,
                            int(
                                ((processed_cols * num_batches + b_idx + 1) * 100)
                                // max(total_target_cols * num_batches, 1)
                            ),
                        )
                        progress(
                            overall_pct,
                            t(
                                "engine.mojibake.batch_progress",
                                col=col.name,
                                batch=b_idx + 1,
                                total=num_batches,
                            ),
                        )

            col_cell_changed = col_phys_changed + col_inserted_changed
            total_changed += col_cell_changed
            if col_cell_changed > 0 and changed_cell_col_ids_out is not None:
                changed_cell_col_ids_out.add(col.col_id)

            # Per-column No-Op: keep untouched without creating sidecars or duplicate columns
            if col_cell_changed == 0 and not header_changed:
                updated_cols.append(col)
                processed_cols += 1
                continue

            if config.in_place:
                new_col_name = _alloc_in_place_col_name(col.name, cleaned_header)
                if sidecar_path is not None:
                    repaired_col = ColumnRef(
                        col_id=col.col_id,
                        name=new_col_name,
                        ipc_path=sidecar_path,
                        physical_name=physical_name,
                        dtype=pl.String(),
                        is_date=col.is_date,
                    )
                    updated_cols.append(repaired_col)
                    cur_overlay = cur_overlay.without_columns([col.col_id])
                    if inserted_all:
                        cur_overlay = cur_overlay.with_edits({col.col_id: inserted_all})
                else:
                    repaired_col = ColumnRef(
                        col_id=col.col_id,
                        name=new_col_name,
                        ipc_path=col.ipc_path,
                        physical_name=col.physical_name,
                        dtype=col.dtype,
                        is_date=col.is_date,
                    )
                    updated_cols.append(repaired_col)
                    if inserted_changed_updates:
                        cur_overlay = cur_overlay.with_edits(
                            {col.col_id: inserted_changed_updates}
                        )
            else:
                if new_col_id is None:
                    new_col_id = _alloc_new_col_id(col.col_id)
                new_col_name = _alloc_new_col_name(cleaned_header)
                if sidecar_path is not None:
                    repaired_col = ColumnRef(
                        col_id=new_col_id,
                        name=new_col_name,
                        ipc_path=sidecar_path,
                        physical_name=physical_name,
                        dtype=pl.String(),
                        is_date=col.is_date,
                    )
                    updated_cols.append(col)
                    updated_cols.append(repaired_col)
                    if inserted_all:
                        cur_overlay = cur_overlay.with_edits({new_col_id: inserted_all})
                else:
                    repaired_col = ColumnRef(
                        col_id=new_col_id,
                        name=new_col_name,
                        ipc_path=col.ipc_path,
                        physical_name=col.physical_name,
                        dtype=col.dtype,
                        is_date=col.is_date,
                    )
                    updated_cols.append(col)
                    updated_cols.append(repaired_col)
                    new_col_edits: dict[int, Any] = {
                        pid: val for pid, val in col_edits.items() if 0 <= pid < phys_count
                    }
                    new_col_edits.update(inserted_all)
                    if new_col_edits:
                        cur_overlay = cur_overlay.with_edits({new_col_id: new_col_edits})

            processed_cols += 1

    except BaseException:
        for p_sc in created_sidecars:
            temp_store.remove_file(p_sc)
        raise

    progress(100, t("engine.mojibake.done", changed=total_changed))
    return tuple(updated_cols), cur_overlay, total_changed
