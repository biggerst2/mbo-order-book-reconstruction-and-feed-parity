"""V5 envelope decoder — Rithmic WS capture wire format.

Wire format (from `scripts/rithmic_full_capture_daemon.py::write()`):

    Session header (once per stream, repeated on mid-file daemon restart):
        [8B  STREAM_MAGIC b"RMBSTRM\\0"]
        [2B  stream_version u16 LE]
        [1B  symbol_len u8] [symbol bytes]
        [1B  exchange_len u8] [exchange bytes]
        [8B  start_ns u64 LE]

    Per-record (repeated):
        [4B  RECORD_MAGIC b"RMB0"]
        [8B  recv_ns u64 LE]
        [4B  tid u32 LE]
        [4B  plen u32 LE]
        [plen bytes payload]

Mid-stream restart handling: if the daemon was killed mid-chunk and re-
appended to the same .pb.zst file, a fresh STREAM_MAGIC will appear inline
between records. We detect b"RMBS" at record-boundary and re-consume the
session header. Same protocol used by `layer0_count_templates.py` and
`v5_template_schema_verify.py`.

This module is PURE FUNCTIONAL and STREAMING:
  - `iter_envelope(blob)` accepts any bytes-like (e.g. zstd-decompressed
    blob, or a pre-loaded chunk).
  - Yields `(template_id:int, payload:bytes, recv_ns:int)` tuples.
  - Returns on first malformed record (consistent with diagnostic scripts).
"""
from __future__ import annotations

import struct
from typing import Iterator

STREAM_MAGIC = b"RMBSTRM\x00"
RECORD_MAGIC = b"RMB0"
_STREAM_MAGIC_PREFIX = STREAM_MAGIC[:4]  # b"RMBS"

# struct format for the per-record fixed header following RMB0:
#   <Q  recv_ns
#   <I  tid
#   <I  plen
_REC_HDR_FMT = "<QII"
_REC_HDR_SIZE = struct.calcsize(_REC_HDR_FMT)  # 16
_REC_HDR_UNPACK = struct.Struct(_REC_HDR_FMT).unpack_from


def _consume_session_header(buf: memoryview, off: int) -> int:
    """Advance past one [STREAM_MAGIC + ver + sym + exch + start_ns] header.

    Returns the new offset. Raises ValueError on malformed magic.
    """
    if bytes(buf[off:off + 8]) != STREAM_MAGIC:
        raise ValueError(f"bad stream magic at offset {off}")
    off += 8 + 2  # magic + version
    sym_len = buf[off]
    off += 1 + sym_len
    exch_len = buf[off]
    off += 1 + exch_len
    off += 8  # start_ns
    return off


def iter_envelope(blob: bytes) -> Iterator[tuple[int, bytes, int]]:
    """Yield (tid, payload, recv_ns) from a decompressed Rithmic capture blob.

    Designed to be streaming-safe: consumes the blob in a single forward pass
    with no random access. For socket-style streaming, the caller can feed
    incremental decompressed chunks into a buffer and re-invoke once each
    record boundary is complete (Phase 0 chunk 1 doesn't ship a socket-mode
    consumer; that's the daemon's job in a later chunk).

    Behaviour on malformed data: stops iteration silently at the first bad
    record-magic that isn't a stream restart. This matches diagnostic
    scripts (`v5_template_schema_verify.iter_frames`, `layer0_count_templates.
    count_chunk`) and lets multi-file callers continue with the next file.
    """
    mv = memoryview(blob)
    n = len(mv)
    if n == 0:
        return
    off = 0

    # Initial session header (required at offset 0 in a well-formed file).
    # If absent, allow caller to start at first RMB0 — useful for unit-test
    # synthetic streams.
    if bytes(mv[0:8]) == STREAM_MAGIC:
        try:
            off = _consume_session_header(mv, 0)
        except (ValueError, IndexError):
            return

    while off + 4 <= n:
        magic4 = bytes(mv[off:off + 4])

        if magic4 == RECORD_MAGIC:
            off += 4
            if off + _REC_HDR_SIZE > n:
                return
            recv_ns, tid, plen = _REC_HDR_UNPACK(mv, off)
            off += _REC_HDR_SIZE
            if off + plen > n:
                return
            # Slice — cheap memoryview view; convert to bytes for downstream
            # protobuf ParseFromString (which copies anyway). Bytes is safe
            # across thread boundaries; memoryview into zstd buffer is not.
            payload = bytes(mv[off:off + plen])
            off += plen
            yield (tid, payload, recv_ns)
            continue

        if magic4 == _STREAM_MAGIC_PREFIX:
            # Possible mid-stream restart. Validate full 8-byte magic.
            if off + 8 <= n and bytes(mv[off:off + 8]) == STREAM_MAGIC:
                try:
                    off = _consume_session_header(mv, off)
                    continue
                except (ValueError, IndexError):
                    return
            # 4-byte prefix matched but full magic didn't → corruption.
            return

        # Unknown bytes at record boundary → stop.
        return
