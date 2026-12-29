"""Out-of-core Anti-Mojibaker: encoding-repair heuristics, preview, and sidecar streaming.

This module is strictly headless (no PySide6 imports) and operates out-of-core in
65,536-row batches using `TempStore` and `pa.OSFile` handles.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
import pyarrow as pa

from csv_editor.engine._arrow_utils import build_pid_membership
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

# Common European special character sets + custom user support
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
    }

SUPPORTED_ENCODINGS: tuple[str, ...] = (
    "cp1252",
    "latin-1",
    "iso-8859-15",
    "cp850",
    "mac_roman",
    "utf-8",
)

_ENCODING_LABELS: dict[str, str] = {
    "cp1252": "CP1252 (Windows-1252)",
    "latin-1": "Latin-1 (ISO-8859-1)",
    "iso-8859-15": "ISO-8859-15",
    "cp850": "CP850 (DOS)",
    "mac_roman": "Mac Roman",
    "utf-8": "UTF-8",
}

_DOUBLE_MOJIBAKE_ENCODINGS: tuple[str, ...] = ("cp1252", "latin-1", "iso-8859-15")
_CP1252_GAP_CHARS: frozenset[str] = frozenset("\x81\x8d\x8f\x90\x9d")
_BROKEN_BOM_PREFIXES: tuple[str, ...] = ("\ufeff", "ï»¿", "Ã¯Â»Â¿")


def _encode_text(text: str, encode_as: str) -> bytes:
    """Encode `text` using `encode_as`, with Sloppy-CP1252 fallback for the 5 C1 gap bytes."""
    try:
        return text.encode(encode_as)
    except UnicodeEncodeError:
        if encode_as.lower().replace("_", "-") not in ("cp1252", "windows-1252"):
            raise
        out = bytearray()
        for ch in text:
            if ch in _CP1252_GAP_CHARS:
                out.append(ord(ch))
            else:
                out.extend(ch.encode("cp1252"))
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
    cleaned = name
    for prefix in _BROKEN_BOM_PREFIXES:
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    repaired = repair_value(
        cleaned,
        encode_as=encode_as,
        decode_as=decode_as,
        passes=passes,
        only_suspicious=only_suspicious,
        target_chars=target_chars,
    )
    res = str(repaired) if repaired is not None else cleaned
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


_NON_ASCII_OR_CTRL_RE = re.compile(r"[^\x20-\x7f\t\n\r]")
_NON_ASCII_POLARS_RE: str = r"[^\x00-\x7F]"
_MAX_REPAIR_MEMO_ENTRIES: int = 16_384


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


def _is_plausible_repaired_char(ch: str, target_set: frozenset[str]) -> bool:
    """Return True if `ch` is plausible (ASCII, target charset, Latin/punct/currency)."""
    code = ord(ch)
    if code < 128 or ch in target_set:
        return True
    if ch == "\ufffd" or unicodedata.category(ch) in ("Cc", "Cs", "Co", "Cn"):
        return False
    # Latin-1 Supplement + Latin Extended-A/B + General Punctuation + Currency Symbols
    if (
        0x00A0 <= code <= 0x024F
        or 0x1E00 <= code <= 0x1EFF
        or 0x2000 <= code <= 0x20CF
    ):
        return True
    # Allow Cyrillic / Greek when explicitly part of non-Latin target sets
    return any(0x0370 <= ord(tc) <= 0x052F for tc in target_set) and (0x0370 <= code <= 0x052F)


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


def _is_improvement(
    orig_stats: tuple[int, int, int],
    new_stats: tuple[int, int, int],
    orig_len: int = 0,
    new_len: int = 0,
    *,
    orig_text: str | None = None,
    new_text: str | None = None,
    target_set: frozenset[str] | None = None,
) -> bool:
    """Return True if `new_stats` is strictly cleaner than `orig_stats` without corrupting text."""
    orig_exp, orig_unexp, orig_ctrl = orig_stats
    new_exp, new_unexp, new_ctrl = new_stats
    if new_ctrl > orig_ctrl:
        return False
    if (
        orig_text is not None
        and new_text is not None
        and target_set is not None
        and _has_implausible_new_chars(orig_text, new_text, target_set)
    ):
        return False
    if new_exp > orig_exp and new_unexp <= orig_unexp:
        return True
    if new_unexp < orig_unexp and new_exp >= orig_exp:
        return True
    if new_ctrl < orig_ctrl and new_unexp <= orig_unexp and new_exp >= orig_exp:
        return True
    # Multi-byte UTF-8 mojibake collapse when a broken sequence happens to contain a target char
    # as a lead byte (e.g. 'Ã‡aÄŸlar Åžahin' -> 'Çağlar Şahin'): require a strict net drop in
    # unexpected characters exceeding any lost expected characters so valid CP1252 typography
    # like 'Ä–', 'Ä…', 'Ä†' (1:1 unexpected with lost 'Ä') is never corrupted into 'Ė', 'ą', 'Ć'.
    if (
        new_len > 0
        and new_len < orig_len
        and new_unexp < orig_unexp
        and (orig_unexp - new_unexp) > (orig_exp - new_exp)
        and orig_text is not None
        and new_text is not None
        and target_set is not None
        and not _has_implausible_new_chars(orig_text, new_text, target_set)
    ):
        return True
    return False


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

    When `only_suspicious=True`, already-clean values containing only ASCII and
    expected `target_chars` are left untouched, and any conversion that fails
    or degrades text quality safely falls back to the original value.
    """
    if value is None or not isinstance(value, str) or not value or value.isascii():
        return value

    num_passes = max(1, int(passes))
    target_set = _target_set if _target_set is not None else frozenset(target_chars)
    orig_stats = _char_stats(value, target_set)

    if only_suspicious and orig_stats[1] == 0 and orig_stats[2] == 0:
        return value

    cur = value
    best = value
    best_stats = orig_stats
    made_pass = False

    for _ in range(num_passes):
        try:
            nxt = _encode_text(cur, encode_as).decode(decode_as)
        except (UnicodeEncodeError, UnicodeDecodeError, LookupError):
            if only_suspicious or made_pass:
                return best
            return value

        if nxt == cur:
            break

        made_pass = True
        cur = nxt
        if only_suspicious:
            cur_stats = _char_stats(cur, target_set)
            if _is_improvement(
                best_stats,
                cur_stats,
                orig_len=len(best),
                new_len=len(cur),
                orig_text=best,
                new_text=cur,
                target_set=target_set,
            ):
                best = cur
                best_stats = cur_stats
                if cur_stats[1] == 0 and cur_stats[2] == 0:
                    return best
        else:
            best = cur

    if only_suspicious:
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
            )
            else value
        )
    return best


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
    """Rank encoding-repair hypotheses on a sample of non-ASCII strings."""
    non_ascii = [s for s in samples if isinstance(s, str) and s and not s.isascii()]
    if not non_ascii:
        return []

    target_set = frozenset(expected_chars)

    # Build candidate (encode_as, decode_as, passes) combinations
    combos: list[tuple[str, str, int]] = []
    for enc in SUPPORTED_ENCODINGS:
        for dec in SUPPORTED_ENCODINGS:
            if enc != dec:
                combos.append((enc, dec, 1))
    for enc in _DOUBLE_MOJIBAKE_ENCODINGS:
        combos.append((enc, "utf-8", 2))

    orig_stats_list = [_char_stats(s, target_set) for s in non_ascii]
    total_samples = len(non_ascii)
    ranked: list[MojibakeCandidate] = []

    for enc, dec, passes in combos:
        changed = 0
        delta_expected = 0
        delta_unexpected = 0
        delta_control = 0
        pairs: list[tuple[str, str]] = []

        for s, orig_st in zip(non_ascii, orig_stats_list, strict=True):
            repaired = repair_value(
                s,
                encode_as=enc,
                decode_as=dec,
                passes=passes,
                only_suspicious=True,
                target_chars=expected_chars,
                _target_set=target_set,
            )
            if repaired == s:
                continue
            new_st = _char_stats(repaired, target_set)
            if not _is_improvement(
                orig_st,
                new_st,
                orig_len=len(s),
                new_len=len(repaired),
                orig_text=s,
                new_text=repaired,
                target_set=target_set,
            ):
                continue

            changed += 1
            delta_expected += new_st[0] - orig_st[0]
            delta_unexpected += orig_st[1] - new_st[1]
            delta_control += orig_st[2] - new_st[2]
            if len(pairs) < max_pairs:
                pairs.append((s, repaired))

        if changed == 0 or (delta_expected <= 0 and delta_unexpected <= 0):
            continue

        score = (
            (delta_expected * 4.0)
            + (delta_unexpected * 2.5)
            + (delta_control * 3.0)
            + (changed / total_samples) * 10.0
        )
        # Mild tie-breakers for practical preference
        if passes == 1:
            score += 0.2
        if dec == "utf-8":
            score += 0.15
        if enc == "cp1252":
            score += 0.1

        ranked.append(
            MojibakeCandidate(
                label=_format_candidate_label(enc, dec, passes),
                encode_as=enc,
                decode_as=dec,
                passes=passes,
                score=round(score, 3),
                sample_pairs=pairs,
            )
        )

    ranked.sort(key=lambda c: c.score, reverse=True)
    return ranked[:max_candidates]


def collect_non_ascii_sample(
    engine: CsvEngine,
    col_id: str,
    max_samples: int = 200,
    max_scan_batches: int = 20,
    cancel: CancelToken | None = None,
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
    )


def collect_non_ascii_sample_from_snapshot(
    snapshot: TableSnapshot,
    col_ref: ColumnRef,
    overlay: EditOverlay,
    temp_store: TempStore,
    max_samples: int = 200,
    max_scan_batches: int = 20,
    cancel: CancelToken | None = None,
) -> list[str]:
    """Low-level batch sampler collecting unique non-ASCII strings from a single column."""
    seen: set[str] = set()
    samples: list[str] = []

    def _add_val(val: Any) -> bool:
        if val is None:
            return False
        s = val if isinstance(val, str) else str(val)
        if not s or s.isascii() or s in seen:
            return False
        seen.add(s)
        samples.append(s)
        return len(samples) >= max_samples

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

    # 1. Include overlay edits for this column first (often small and immediately relevant)
    col_edits = overlay.get(col_ref.col_id)
    if col_edits:
        for pid, val in col_edits.items():
            if cancel is not None:
                cancel.raise_if_cancelled()
            if live_phys_mask is not None and 0 <= pid < len(live_phys_mask):
                if not live_phys_mask[pid]:
                    continue
            elif live_inserted_set is not None and pid >= INSERTED_ROW_BIT:
                if pid not in live_inserted_set:
                    continue
            if _add_val(val):
                return samples

    # 2. Stream up to `max_scan_batches` batches of ONLY this column from IPC
    if col_ref.ipc_path is None or snapshot.physical_row_count <= 0:
        return samples

    reader = temp_store.open_reader(col_ref.ipc_path)
    col_idx = reader.schema.get_field_index(col_ref.physical_name)
    if col_idx < 0:
        return samples

    batches_to_scan = min(reader.num_record_batches, max_scan_batches)
    for b_idx in range(batches_to_scan):
        if cancel is not None:
            cancel.raise_if_cancelled()
        arr = temp_store.get_column_batch(
            col_ref.ipc_path, b_idx, col_ref.physical_name, use_cache=False
        )
        # Only string-like columns can contain mojibake
        if not (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type)):
            break
        b_start = b_idx * BATCH_SIZE
        expected = min(len(arr), snapshot.physical_row_count - b_start)
        if expected <= 0:
            break
        if len(arr) > expected:
            arr = arr.slice(0, expected)
        s_raw = pl.from_arrow(arr)
        if isinstance(s_raw, pl.Series):
            s_str = s_raw.cast(pl.String, strict=False)
            non_ascii_mask = s_str.is_not_null() & s_str.str.contains(_NON_ASCII_POLARS_RE)
            if not bool(non_ascii_mask.any()):
                continue
            hit_idx = non_ascii_mask.arg_true()
            hit_vals = s_str.gather(hit_idx).to_list()
            for off, val in zip(hit_idx.to_list(), hit_vals, strict=True):
                pid = b_start + off
                if live_phys_mask is not None and not live_phys_mask[pid]:
                    continue
                if _add_val(val):
                    return samples
        else:
            for off, val in enumerate(arr.to_pylist()):
                pid = b_start + off
                if pid >= snapshot.physical_row_count:
                    break
                if live_phys_mask is not None and not live_phys_mask[pid]:
                    continue
                if _add_val(val):
                    return samples

    return samples


def repair_column_mojibake_op(
    snapshot: TableSnapshot,
    config: MojibakeRepairConfig,
    overlay: EditOverlay,
    temp_store: TempStore,
    cancel: CancelToken | None = None,
    progress: ProgressCallback = noop_progress,
) -> tuple[tuple[ColumnRef, ...], EditOverlay, int]:
    """Stream-repair mojibake in `config.col_ids` into new sidecar Arrow IPC files.

    Returns `(updated_columns, updated_overlay, changed_cell_count)`.
    """
    col_map = {c.col_id: c for c in snapshot.columns}
    for cid in config.col_ids:
        if cid not in col_map:
            raise KeyError(f"Unknown column id: {cid!r}")

    target_set_ids = set(config.col_ids)
    if not target_set_ids:
        return snapshot.columns, overlay, 0

    phys_count = snapshot.physical_row_count
    num_batches = (phys_count + BATCH_SIZE - 1) // BATCH_SIZE if phys_count > 0 else 0
    total_target_cols = sum(1 for c in snapshot.columns if c.col_id in target_set_ids)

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

    existing_col_ids = {c.col_id for c in snapshot.columns}
    existing_names = {c.name for c in snapshot.columns}

    def _alloc_new_col_id(base_id: str) -> str:
        idx = 1
        while True:
            cand = f"{base_id}_fix{idx}"
            if cand not in existing_col_ids:
                existing_col_ids.add(cand)
                return cand
            idx += 1

    def _alloc_new_col_name(base_name: str) -> str:
        cand = f"{base_name}_repariert"
        if cand not in existing_names:
            existing_names.add(cand)
            return cand
        idx = 2
        while True:
            cand_n = f"{base_name}_repariert_{idx}"
            if cand_n not in existing_names:
                existing_names.add(cand_n)
                return cand_n
            idx += 1

    updated_cols: list[ColumnRef] = []
    cur_overlay = overlay
    processed_cols = 0
    total_changed = 0

    progress(0, t("engine.mojibake.repairing"))

    created_sidecars: list[Path] = []
    try:
        for col in snapshot.columns:
            if col.col_id not in target_set_ids:
                updated_cols.append(col)
                continue

            col_edits = cur_overlay.get(col.col_id) or {}
            edits_by_batch: dict[int, list[tuple[int, Any]]] = {}
            inserted_updates: dict[int, Any] = {}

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
                    repaired_ins = repair_value(
                        val,
                        encode_as=enc,
                        decode_as=dec,
                        passes=passes,
                        only_suspicious=only_susp,
                        target_chars=config.target_chars,
                        _target_set=target_chars_set,
                    )
                    if repaired_ins != val and (
                        live_inserted_set is None or pid in live_inserted_set
                    ):
                        total_changed += 1
                    inserted_updates[pid] = repaired_ins

            new_col_id = col.col_id if config.in_place else _alloc_new_col_id(col.col_id)
            cleaned_header = clean_header_name(
                col.name,
                encode_as=enc,
                decode_as=dec,
                passes=passes,
                only_suspicious=only_susp,
                target_chars=config.target_chars,
            )
            new_col_name = (
                cleaned_header if config.in_place else _alloc_new_col_name(cleaned_header)
            )
            physical_name = (col.physical_name or col.col_id) if config.in_place else new_col_id

            sidecar_path: Any = None
            if phys_count > 0:
                schema = pa.schema([pa.field(physical_name, pa.string())])
                sidecar_path = temp_store.next_path(prefix="sidecar", suffix=".arrow")
                src_reader = (
                    temp_store.open_reader(col.ipc_path) if col.ipc_path is not None else None
                )
                src_col_idx = (
                    src_reader.schema.get_field_index(col.physical_name)
                    if src_reader is not None
                    else -1
                )

                repair_memo: dict[str, str] = {}
                with temp_store.create_writer(sidecar_path, schema) as writer:
                    for b_idx in range(num_batches):
                        if cancel is not None:
                            cancel.raise_if_cancelled()

                        expected_rows = min(BATCH_SIZE, phys_count - b_idx * BATCH_SIZE)
                        batch_edits = edits_by_batch.get(b_idx)
                        direct_pa_arr: pa.Array | None = None

                        if (
                            src_reader is not None
                            and col.ipc_path is not None
                            and src_col_idx >= 0
                            and b_idx < src_reader.num_record_batches
                        ):
                            src_col = temp_store.get_column_batch(
                                col.ipc_path, b_idx, col.physical_name, use_cache=False
                            )
                            if len(src_col) > expected_rows:
                                src_col = src_col.slice(0, expected_rows)
                            s_raw = pl.from_arrow(src_col)
                            if isinstance(s_raw, pl.Series):
                                s_batch = s_raw.cast(pl.String, strict=False).rename(physical_name)
                            else:
                                s_batch = pl.Series(
                                    physical_name,
                                    [None if v is None else str(v) for v in src_col.to_pylist()],
                                    dtype=pl.String,
                                )
                            if len(s_batch) < expected_rows:
                                pad = pl.repeat(
                                    None, expected_rows - len(s_batch), dtype=pl.String, eager=True
                                ).alias(physical_name)
                                s_batch = pl.concat([s_batch, pad], rechunk=False)
                            elif not batch_edits and pa.types.is_string(src_col.type):
                                direct_pa_arr = src_col
                        else:
                            s_batch = pl.repeat(
                                None, expected_rows, dtype=pl.String, eager=True
                            ).alias(physical_name)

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

                        # Zero-copy fast-path: skip pure ASCII / all-null batches completely
                        non_ascii_mask = s_batch.is_not_null() & s_batch.str.contains(
                            _NON_ASCII_POLARS_RE
                        )
                        if not bool(non_ascii_mask.any()):
                            if direct_pa_arr is not None:
                                arr = direct_pa_arr
                            else:
                                arr = s_batch.to_arrow().cast(pa.string())
                                if isinstance(arr, pa.ChunkedArray):
                                    arr = arr.combine_chunks()
                        else:
                            b_start = b_idx * BATCH_SIZE
                            hit_idx_s = non_ascii_mask.arg_true()
                            hit_idxs = hit_idx_s.to_list()
                            hit_vals = s_batch.gather(hit_idx_s).to_list()
                            changed_idxs: list[int] = []
                            changed_vals: list[str] = []
                            for off_i, raw_s in zip(hit_idxs, hit_vals, strict=True):
                                if raw_s is None:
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
                                    if live_phys_mask is None or live_phys_mask[b_start + off_i]:
                                        total_changed += 1
                            if changed_idxs:
                                s_batch = s_batch.scatter(changed_idxs, changed_vals)
                                arr = s_batch.to_arrow().cast(pa.string())
                                if isinstance(arr, pa.ChunkedArray):
                                    arr = arr.combine_chunks()
                            elif direct_pa_arr is not None:
                                arr = direct_pa_arr
                            else:
                                arr = s_batch.to_arrow().cast(pa.string())
                                if isinstance(arr, pa.ChunkedArray):
                                    arr = arr.combine_chunks()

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
                created_sidecars.append(sidecar_path)

            repaired_col = ColumnRef(
                col_id=new_col_id,
                name=new_col_name,
                ipc_path=sidecar_path,
                physical_name=physical_name,
                dtype=pl.String(),
            )

            if config.in_place:
                updated_cols.append(repaired_col)
                cur_overlay = cur_overlay.without_columns([col.col_id])
                if inserted_updates:
                    cur_overlay = cur_overlay.with_edits({col.col_id: inserted_updates})
            else:
                # Keep original column intact, insert repaired column right beside it
                updated_cols.append(col)
                updated_cols.append(repaired_col)
                if inserted_updates:
                    cur_overlay = cur_overlay.with_edits({new_col_id: inserted_updates})

            processed_cols += 1

    except BaseException:
        for p_sc in created_sidecars:
            temp_store.remove_file(p_sc)
        raise

    progress(100, t("engine.mojibake.done", changed=total_changed))
    return tuple(updated_cols), cur_overlay, total_changed
