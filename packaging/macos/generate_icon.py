"""Generate the macOS `.icns` application icon for PolarsGrid without GUI/Pillow dependencies.

Uses NumPy + Python stdlib (`struct`, `zlib`) to render a crisp macOS-style squircle icon
containing PNG chunks for all standard Retina/non-Retina icon sizes (16..1024 px).

Usage:
    python packaging/macos/generate_icon.py [output_path]
"""

from __future__ import annotations

import struct
import sys
import zlib
from pathlib import Path

import numpy as np

# macOS modern PNG-backed ICNS icon types (supported on macOS 10.7+).
_ICNS_ENTRIES: tuple[tuple[bytes, int], ...] = (
    (b"icp4", 16),
    (b"icp5", 32),
    (b"icp6", 64),
    (b"ic07", 128),
    (b"ic08", 256),
    (b"ic09", 512),
    (b"ic10", 1024),
)


def _encode_png_rgba(rgba: np.ndarray) -> bytes:
    """Encode a `(H, W, 4)` uint8 RGBA NumPy array into a valid PNG byte stream."""
    height, width, channels = rgba.shape
    if channels != 4 or rgba.dtype != np.uint8:
        raise ValueError("Expected uint8 RGBA array of shape (H, W, 4).")

    # Prepend filter byte 0 (None) to each scanline
    raw = np.empty((height, width * 4 + 1), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = rgba.reshape(height, width * 4)
    compressed = zlib.compress(raw.tobytes(), level=9)

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def _rounded_rect_mask(
    x: np.ndarray,
    y: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    radius: float,
    aa: float,
) -> np.ndarray:
    """Anti-aliased coverage mask `[0, 1]` for an axis-aligned rounded rectangle."""
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    hx = 0.5 * (x1 - x0) - radius
    hy = 0.5 * (y1 - y0) - radius
    qx = np.maximum(np.abs(x - cx) - hx, 0.0)
    qy = np.maximum(np.abs(y - cy) - hy, 0.0)
    dist = np.hypot(qx, qy) - radius
    return np.clip(0.5 - dist / max(aa, 1e-6), 0.0, 1.0)


def _blend_over(
    dst_rgb: np.ndarray,
    dst_a: np.ndarray,
    src_color: tuple[float, float, float],
    src_a: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Porter-Duff source-over composite in normalized `[0, 1]` float space."""
    a = np.clip(src_a, 0.0, 1.0)
    out_a = a + dst_a * (1.0 - a)
    safe_a = np.where(out_a > 1e-6, out_a, 1.0)
    src_rgb = np.array(src_color, dtype=np.float32).reshape(1, 1, 3)
    out_rgb = (src_rgb * a[..., None] + dst_rgb * (dst_a * (1.0 - a))[..., None]) / safe_a[
        ..., None
    ]
    return out_rgb, out_a


def render_icon_rgba(size: int) -> np.ndarray:
    """Render the PolarsGrid app icon at `size x size` pixels as uint8 RGBA."""
    coords = (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    xx, yy = np.meshgrid(coords, coords)
    aa = 1.5 / float(size)

    rgb = np.zeros((size, size, 3), dtype=np.float32)
    alpha = np.zeros((size, size), dtype=np.float32)

    # 1. Outer macOS squircle background with deep polar-navy to teal-slate vertical gradient
    bg_mask = _rounded_rect_mask(xx, yy, 0.06, 0.06, 0.94, 0.94, radius=0.20, aa=aa)
    top_col = np.array([0.07, 0.14, 0.28], dtype=np.float32)
    bot_col = np.array([0.05, 0.25, 0.42], dtype=np.float32)
    t_grad = np.clip((yy - 0.06) / 0.88, 0.0, 1.0)[..., None]
    bg_rgb = top_col * (1.0 - t_grad) + bot_col * t_grad
    rgb = bg_rgb
    alpha = bg_mask

    # Subtle inner border highlight
    inner_mask = _rounded_rect_mask(xx, yy, 0.078, 0.078, 0.922, 0.922, radius=0.185, aa=aa)
    rim_alpha = np.clip(bg_mask - inner_mask, 0.0, 1.0) * 0.28
    rgb, alpha = _blend_over(rgb, alpha, (0.55, 0.82, 0.98), rim_alpha)

    # 2. Spreadsheet card inside the icon
    card_mask = _rounded_rect_mask(xx, yy, 0.18, 0.20, 0.82, 0.80, radius=0.06, aa=aa)
    rgb, alpha = _blend_over(rgb, alpha, (0.96, 0.98, 1.0), card_mask * 0.96)

    # 3. Header row bar (accent blue) clipped to card
    header_bar = np.clip((0.35 - yy) / max(aa, 1e-6) + 0.5, 0.0, 1.0) * card_mask
    rgb, alpha = _blend_over(rgb, alpha, (0.14, 0.46, 0.82), header_bar)

    # 4. Highlighted active spreadsheet cell (Polars orange accent) in row 2, col 2
    cell_mask = _rounded_rect_mask(xx, yy, 0.415, 0.385, 0.605, 0.505, radius=0.018, aa=aa)
    rgb, alpha = _blend_over(rgb, alpha, (0.91, 0.35, 0.05), cell_mask * card_mask)

    # 5. Clean grid lines (horizontal & vertical dividers inside the spreadsheet card)
    line_half = max(0.0085, 0.75 / float(size))
    grid_alpha = np.zeros((size, size), dtype=np.float32)
    for gy in (0.35, 0.52, 0.66):
        line = np.clip(1.0 - (np.abs(yy - gy) - line_half) / max(aa, 1e-6), 0.0, 1.0)
        grid_alpha = np.maximum(grid_alpha, line)
    for gx in (0.40, 0.62):
        line = np.clip(1.0 - (np.abs(xx - gx) - line_half) / max(aa, 1e-6), 0.0, 1.0)
        below_header = np.clip((yy - 0.35) / max(aa, 1e-6) + 0.5, 0.0, 1.0)
        grid_alpha = np.maximum(grid_alpha, line * (0.45 + 0.55 * below_header))
    rgb, alpha = _blend_over(rgb, alpha, (0.12, 0.24, 0.38), grid_alpha * card_mask * 0.45)

    # 6. White header ticks indicating column headers A | B | C
    for tx0, tx1 in ((0.23, 0.34), (0.45, 0.57), (0.67, 0.77)):
        pill = _rounded_rect_mask(xx, yy, tx0, 0.255, tx1, 0.295, radius=0.015, aa=aa)
        rgb, alpha = _blend_over(rgb, alpha, (0.95, 0.98, 1.0), pill * card_mask * 0.92)

    out = np.empty((size, size, 4), dtype=np.uint8)
    out[..., :3] = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
    return out


def build_icns(output_path: Path) -> Path:
    """Generate a valid macOS `.icns` icon file at `output_path`."""
    chunks: list[bytes] = []
    for ostype, px_size in _ICNS_ENTRIES:
        png_bytes = _encode_png_rgba(render_icon_rgba(px_size))
        chunk = ostype + struct.pack(">I", 8 + len(png_bytes)) + png_bytes
        chunks.append(chunk)

    body = b"".join(chunks)
    header = b"icns" + struct.pack(">I", 8 + len(body))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(header + body)
    return output_path


_ICO_SIZES: tuple[int, ...] = (16, 32, 48, 64, 128, 256)


def build_ico(output_path: Path) -> Path:
    """Generate a valid Windows multi-size `.ico` file (PNG-backed frames, Vista+)."""
    frames = [(sz, _encode_png_rgba(render_icon_rgba(sz))) for sz in _ICO_SIZES]
    header = struct.pack("<HHH", 0, 1, len(frames))
    offset = 6 + 16 * len(frames)
    entries: list[bytes] = []
    payloads: list[bytes] = []
    for sz, png_bytes in frames:
        dim = 0 if sz >= 256 else sz
        entries.append(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png_bytes), offset))
        payloads.append(png_bytes)
        offset += len(png_bytes)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(header + b"".join(entries) + b"".join(payloads))
    return output_path


def build_png(output_path: Path, size: int = 256) -> Path:
    """Generate a crisp RGBA `.png` application icon (used for Linux desktop packaging)."""
    png_bytes = _encode_png_rgba(render_icon_rgba(size))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(png_bytes)
    return output_path


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) >= 2 and args[0] == "--ico":
        out = build_ico(Path(args[1]))
        print(f"Generated Windows icon: {out} ({out.stat().st_size:,} bytes)")
        return 0
    if len(args) >= 2 and args[0] == "--png":
        out = build_png(Path(args[1]))
        print(f"Generated Linux PNG icon: {out} ({out.stat().st_size:,} bytes)")
        return 0
    target = Path(args[0]) if args else Path(__file__).resolve().parent / "PolarsGrid.icns"
    out = build_icns(target)
    print(f"Generated macOS icon: {out} ({out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
