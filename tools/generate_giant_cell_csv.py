#!/usr/bin/env python3
"""Streaming generator for giant-cell / wide-row torture CSVs (< 16 MB RAM).

Never materializes a giant cell as a single Python ``str`` or ``bytes`` object in RAM.
Payloads are streamed directly to disk in fixed 1 MiB chunks, making even > 2 GiB
single-cell test files safe to generate on constrained machines.

Supports all Phase 53a characterization dimensions:
- Configurable giant payload size in MiB (or exact byte count, e.g. > 2^31 for extreme tests)
- Position: ``header`` (header row), ``batch0`` (data row < 65,536), ``batch1`` (data row >= 65,536)
- Quoting: unquoted or RFC-4180 quoted
- Embedded newlines inside quoted giant cells
- Mode: ``single_cell`` (one giant cell) vs. ``wide_row`` (many medium-sized cells in one row)
- Configurable total data row count and delimiter
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Literal

BYTES_PER_MIB: int = 1024 * 1024
DEFAULT_CHUNK_BYTES: int = BYTES_PER_MIB
BATCH_SIZE: int = 65_536

GiantPosition = Literal["header", "batch0", "batch1"]
GiantMode = Literal["single_cell", "wide_row"]

_START_MARKER = b"GIANT_START:"
_END_MARKER = b":GIANT_END"


@dataclass(frozen=True, slots=True)
class GiantCellFileInfo:
    """Metadata describing a generated giant-cell CSV file."""

    path: Path
    position: GiantPosition
    mode: GiantMode
    total_data_rows: int
    total_columns: int
    giant_row_index: int | None  # 0-based data row index; None when position == "header"
    giant_col_indices: tuple[int, ...]
    per_cell_bytes: int
    total_giant_payload_bytes: int
    quoted: bool
    embedded_newlines: bool
    file_size_bytes: int
    generation_seconds: float


def _build_chunk(
    chunk_bytes: int,
    *,
    embedded_newlines: bool,
    delimiter: bytes,
    quote_byte: bytes = b'"',
) -> bytes:
    """Build one deterministic ASCII chunk guaranteed free of delimiter and quote chars."""
    # Safe alphabet excluding quotes, CR, LF, and common CSV delimiters (;, , \t |)
    base = bytearray(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz_-")
    for forbidden in (*delimiter, *quote_byte, ord("\r"), ord("\n")):
        for idx, b in enumerate(base):
            if b == forbidden:
                base[idx] = ord("X")
    pattern = bytes(base)
    repeats = (chunk_bytes // len(pattern)) + 1
    buf = bytearray((pattern * repeats)[:chunk_bytes])
    if embedded_newlines and chunk_bytes >= 4096:
        # Insert '\n' every 4096 bytes (leaving first/last byte untouched)
        for pos in range(4095, chunk_bytes - 1, 4096):
            buf[pos] = ord("\n")
    return bytes(buf)


def _write_streamed_cell(
    fh: BinaryIO,
    n_bytes: int,
    *,
    chunk: bytes,
    quoted: bool,
) -> None:
    """Stream exactly ``n_bytes`` of payload bytes to ``fh`` without allocating ``n_bytes``."""
    if quoted:
        fh.write(b'"')

    if n_bytes <= 0:
        if quoted:
            fh.write(b'"')
        return

    marker_len = len(_START_MARKER) + len(_END_MARKER)
    if n_bytes <= marker_len:
        fh.write(chunk[:n_bytes])
    else:
        fh.write(_START_MARKER)
        remaining = n_bytes - marker_len
        chunk_len = len(chunk)
        mv = memoryview(chunk)
        while remaining >= chunk_len:
            fh.write(mv)
            remaining -= chunk_len
        if remaining > 0:
            fh.write(mv[:remaining])
        fh.write(_END_MARKER)

    if quoted:
        fh.write(b'"')


def generate_giant_cell_csv(
    out_path: Path,
    *,
    cell_size_mb: float = 64.0,
    cell_size_bytes: int | None = None,
    position: GiantPosition = "batch0",
    giant_row_index: int | None = None,
    rows: int | None = None,
    quoted: bool = False,
    embedded_newlines: bool = False,
    mode: GiantMode = "single_cell",
    wide_cols: int = 64,
    delimiter: bytes = b";",
    line_terminator: bytes = b"\n",
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    quiet: bool = True,
) -> GiantCellFileInfo:
    """Stream-write a CSV containing normal rows plus one giant cell or wide giant row.

    Parameters
    ----------
    out_path:
        Destination CSV file path.
    cell_size_mb:
        Target giant payload size in MiB (ignored when ``cell_size_bytes`` is given).
        In ``single_cell`` mode this is the single giant cell's byte length.
        In ``wide_row`` mode this is the **total** payload across ``wide_cols`` cells in
        the giant row (each cell gets ``total_bytes // wide_cols`` bytes).
    cell_size_bytes:
        Optional exact payload byte length (useful for ``> 2**31`` extreme tests).
    position:
        ``"header"`` (giant payload in the header row), ``"batch0"`` (default data row 5),
        or ``"batch1"`` (default data row ``65_540`` > ``BATCH_SIZE``).
    giant_row_index:
        Explicit 0-based data row index for ``batch0`` / ``batch1`` (ignored for ``header``).
    rows:
        Total number of data rows. Defaults to ``128`` for ``header``/``batch0`` and
        ``65_600`` for ``batch1``.
    quoted:
        Wrap the giant cell(s) in RFC-4180 double quotes. Automatically forced ``True``
        when ``embedded_newlines=True``.
    embedded_newlines:
        Embed ``\\n`` characters inside the quoted giant cell(s) every 4 KiB.
    mode:
        ``"single_cell"`` (4 columns: ``id;label;giant;tail``) or ``"wide_row"``
        (``2 + wide_cols`` columns: ``id;label;w_0;...;w_{k-1}``).
    wide_cols:
        Number of medium-sized payload columns in ``wide_row`` mode (must be >= 2).
    delimiter:
        Single-byte field delimiter (default ``b";"``).
    line_terminator:
        Row terminator bytes (default ``b"\\n"``).
    chunk_bytes:
        Streaming write chunk size in bytes (default 1 MiB).
    quiet:
        Suppress stdout summary message when ``True``.
    """
    if len(delimiter) != 1:
        raise ValueError(f"delimiter must be a single byte, got {delimiter!r}")
    if chunk_bytes < 4096:
        raise ValueError(f"chunk_bytes must be >= 4096, got {chunk_bytes}")

    total_payload_bytes = (
        int(cell_size_bytes)
        if cell_size_bytes is not None
        else max(1, int(round(cell_size_mb * BYTES_PER_MIB)))
    )
    if total_payload_bytes <= 0:
        raise ValueError(f"total_payload_bytes must be > 0, got {total_payload_bytes}")

    effective_quoted = bool(quoted or embedded_newlines)

    if mode == "wide_row":
        if wide_cols < 2:
            raise ValueError(f"wide_cols must be >= 2, got {wide_cols}")
        per_cell_bytes = max(1, total_payload_bytes // wide_cols)
        actual_total_payload = per_cell_bytes * wide_cols
        giant_col_indices = tuple(range(2, 2 + wide_cols))
        total_columns = 2 + wide_cols
    else:
        per_cell_bytes = total_payload_bytes
        actual_total_payload = total_payload_bytes
        giant_col_indices = (2,)
        total_columns = 4

    target_row: int | None
    if position == "header":
        target_row = None
        total_rows = 128 if rows is None else int(rows)
    elif position == "batch0":
        target_row = 5 if giant_row_index is None else int(giant_row_index)
        if not (0 <= target_row < BATCH_SIZE):
            raise ValueError(
                f"batch0 giant_row_index must be in [0, {BATCH_SIZE}), got {target_row}"
            )
        total_rows = max(128, target_row + 16) if rows is None else int(rows)
    elif position == "batch1":
        target_row = (BATCH_SIZE + 4) if giant_row_index is None else int(giant_row_index)
        if target_row < BATCH_SIZE:
            raise ValueError(f"batch1 giant_row_index must be >= {BATCH_SIZE}, got {target_row}")
        total_rows = max(target_row + 60, BATCH_SIZE + 64) if rows is None else int(rows)
    else:
        raise ValueError(f"Unsupported position: {position!r}")

    if target_row is not None and total_rows <= target_row:
        raise ValueError(
            f"rows ({total_rows}) must be > giant_row_index ({target_row})"
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chunk = _build_chunk(
        min(chunk_bytes, max(4096, per_cell_bytes)),
        embedded_newlines=embedded_newlines,
        delimiter=delimiter,
    )

    t0 = time.perf_counter()
    with open(out_path, "wb", buffering=DEFAULT_CHUNK_BYTES) as fh:
        # 1. Header row
        if mode == "single_cell":
            if position == "header":
                fh.write(b"id")
                fh.write(delimiter)
                fh.write(b"label")
                fh.write(delimiter)
                _write_streamed_cell(fh, per_cell_bytes, chunk=chunk, quoted=effective_quoted)
                fh.write(delimiter)
                fh.write(b"tail")
                fh.write(line_terminator)
            else:
                fh.write(delimiter.join([b"id", b"label", b"payload", b"tail"]))
                fh.write(line_terminator)
        else:
            fh.write(b"id")
            fh.write(delimiter)
            fh.write(b"label")
            for k in range(wide_cols):
                fh.write(delimiter)
                if position == "header":
                    _write_streamed_cell(
                        fh, per_cell_bytes, chunk=chunk, quoted=effective_quoted
                    )
                else:
                    fh.write(f"w_{k:03d}".encode("ascii"))
            fh.write(line_terminator)

        # 2. Data rows (buffered small rows in 1 MiB bytearray; stream giant row directly)
        buf = bytearray()
        wide_small_tail = (
            delimiter.join(f"v{k}".encode("ascii") for k in range(wide_cols))
            if mode == "wide_row"
            else b""
        )

        for r in range(total_rows):
            if target_row is not None and r == target_row:
                if buf:
                    fh.write(buf)
                    buf.clear()
                fh.write(f"{r}".encode("ascii"))
                fh.write(delimiter)
                fh.write(b"GIANT_ROW")
                if mode == "single_cell":
                    fh.write(delimiter)
                    _write_streamed_cell(
                        fh, per_cell_bytes, chunk=chunk, quoted=effective_quoted
                    )
                    fh.write(delimiter)
                    fh.write(b"END_TAIL")
                else:
                    for _k in range(wide_cols):
                        fh.write(delimiter)
                        _write_streamed_cell(
                            fh, per_cell_bytes, chunk=chunk, quoted=effective_quoted
                        )
                fh.write(line_terminator)
                continue

            if mode == "single_cell":
                row_bytes = (
                    f"{r}".encode("ascii")
                    + delimiter
                    + f"row_{r:07d}".encode("ascii")
                    + delimiter
                    + f"normal_val_{r:07d}".encode("ascii")
                    + delimiter
                    + b"ok"
                    + line_terminator
                )
            else:
                row_bytes = (
                    f"{r}".encode("ascii")
                    + delimiter
                    + f"row_{r:07d}".encode("ascii")
                    + delimiter
                    + wide_small_tail
                    + line_terminator
                )

            buf.extend(row_bytes)
            if len(buf) >= DEFAULT_CHUNK_BYTES:
                fh.write(buf)
                buf.clear()

        if buf:
            fh.write(buf)
            buf.clear()

    dt = time.perf_counter() - t0
    file_size = os.path.getsize(out_path)
    info = GiantCellFileInfo(
        path=out_path,
        position=position,
        mode=mode,
        total_data_rows=total_rows,
        total_columns=total_columns,
        giant_row_index=target_row,
        giant_col_indices=giant_col_indices,
        per_cell_bytes=per_cell_bytes,
        total_giant_payload_bytes=actual_total_payload,
        quoted=effective_quoted,
        embedded_newlines=embedded_newlines,
        file_size_bytes=file_size,
        generation_seconds=dt,
    )
    if not quiet:
        print(
            f"Generated {out_path} ({file_size / BYTES_PER_MIB:,.2f} MiB, "
            f"rows={total_rows:,}, cols={total_columns}, pos={position}, mode={mode}, "
            f"cell={per_cell_bytes / BYTES_PER_MIB:,.2f} MiB) in {dt:.2f}s"
        )
    return info


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stream-generate a giant-cell / wide-row CSV file with O(1) RAM."
    )
    parser.add_argument("--out", type=Path, default=Path("giant_cell.csv"))
    parser.add_argument("--cell-size-mb", type=float, default=64.0)
    parser.add_argument(
        "--cell-size-bytes",
        type=int,
        default=None,
        help="Exact payload byte size (overrides --cell-size-mb, e.g. 2147483650 for > 2^31).",
    )
    parser.add_argument(
        "--position",
        choices=("header", "batch0", "batch1"),
        default="batch0",
    )
    parser.add_argument("--giant-row", type=int, default=None)
    parser.add_argument("--rows", type=int, default=None)
    parser.add_argument("--quoted", action="store_true")
    parser.add_argument("--embedded-newlines", action="store_true")
    parser.add_argument(
        "--mode",
        choices=("single_cell", "wide_row"),
        default="single_cell",
    )
    parser.add_argument("--wide-cols", type=int, default=64)
    parser.add_argument("--delimiter", type=str, default=";")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    delim = "\t" if args.delimiter == r"\t" else args.delimiter
    generate_giant_cell_csv(
        args.out,
        cell_size_mb=args.cell_size_mb,
        cell_size_bytes=args.cell_size_bytes,
        position=args.position,
        giant_row_index=args.giant_row,
        rows=args.rows,
        quoted=args.quoted,
        embedded_newlines=args.embedded_newlines,
        mode=args.mode,
        wide_cols=args.wide_cols,
        delimiter=delim.encode("utf-8"),
        quiet=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
