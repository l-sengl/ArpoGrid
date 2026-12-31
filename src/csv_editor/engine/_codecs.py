"""Shared text-codec validation helpers for engine modules.

Centralizes strict text-codec checks so `user_config`, `recipe`, and other engine
modules reject unknown codecs and non-text transforms (e.g. `hex`, `base64`, `zlib`,
`rot_13`) without duplicating or cross-importing private helpers.
"""

from __future__ import annotations

import codecs


def is_valid_text_codec(name: str) -> bool:
    """Return True only for text codecs (rejecting hex/base64/zlib/rot_13)."""
    if not isinstance(name, str) or not name or name != name.strip():
        return False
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


def canonical_codec_name(name: str) -> str | None:
    """Return the canonical Python codec name for a valid text codec, or None if invalid."""
    if not is_valid_text_codec(name):
        return None
    return codecs.lookup(name).name
