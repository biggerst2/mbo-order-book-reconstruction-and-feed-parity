"""Streaming Rithmic pb.zst -> canonical_v5 -> bucketed features.

Addresses OOM in batch mode: the daemon writes one zstd frame per day-session,
so the existing `iter_decompressed_zstd_frames` + `parse_rithmic_pb_stream_to_dataframes`
decompress the whole stream into memory before aggregation. For a 529 MB
compressed day-file this blows past ~5 GB of RAM.

This module:

* Streams records one-at-a-time from the pb.zst using zstd's stream_reader
  (no full-file buffering). Memory stays O(record) not O(file).
* Runs the canonical v5 DBO order book + trade linking event-by-event.
* Feeds each canonical event into online bucket aggregators for
  1 s / 5 s / 30 s granularities.
* Flushes the per-bucket parquet files atomically at a caller-chosen
  cadence (default every 60 s of wall-clock work), or at finalize.
* Supports --start-time / --end-time filters by event_ts_ns so only the
  requested window is materialized.

Output schema matches `scripts/36_rithmic_live_dbo_to_features.py` batch mode.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import struct
import sys
import time
from typing import Iterable, Iterator

import pandas as pd
import zstandard as zstd

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from canonical.rithmic_dbo_event_builder import (  # noqa: E402
    _DboOrderBook,
    _map_dbo_event,
    _mid_or_nan,
    _to_side,
)
from canonical.level_book import _LevelOrderBook  # noqa: E402
from compare.rithmic_proto_audit import (  # noqa: E402
    classify_payload,
    coerce_to_list,
    ensure_proto_modules,
    extract_template_id,
    load_proto_modules,
)


STREAM_MAGIC = b"RMBSTRM\x00"
RECORD_MAGIC = b"RMB0"
RECORD_HEADER_LEN = 4 + 8 + 4 + 4  # magic + recv_ns + tid + plen

BUCKET_TO_SEC: dict[str, int] = {"1s": 1, "5s": 5, "30s": 30}
BUCKET_TO_NS: dict[str, int] = {k: v * 1_000_000_000 for k, v in BUCKET_TO_SEC.items()}

DEPTH_NAN_COLS: tuple[str, ...] = (
    "top1_depth_imbalance",
    "top3_depth_imbalance",
    "top5_depth_imbalance",
    "top10_depth_imbalance",
    "DOFI",
    "depth_delta",
    "levels_crossed",
    "sweep_detected",
    "reclaim_detected",
)

OUTPUT_SCHEMA: tuple[str, ...] = (
    "bucket_ts",
    "symbol",
    "add_count",
    "modify_count",
    "delete_count",
    "add_volume",
    "modify_volume",
    "delete_volume",
    "event_rate",
    "cancel_to_add_ratio",
    "modify_to_add_ratio",
    "rithmic_trade_count",
    "rithmic_trade_volume",
    "rithmic_signed_volume",
    "rithmic_delta",
    "rithmic_source_ts_ns",
    "rithmic_plant_ts_ns",
    "rithmic_recv_wall_ns",
    "rithmic_latency_ms",
    "rithmic_bid",
    "rithmic_ask",
    "rithmic_mid",
    "rithmic_spread",
    # Stage B: per-side DBO counts + OFI/DOFI (Rithmic).
    # These feed the YUPFIX dir feature set (ofi_1s/30s/60s/300s,
    # dofi_bid, dofi_ask) after rich-hub rolling windows.
    "arrive_bid",
    "arrive_ask",
    "cancel_bid",
    "cancel_ask",
    "dofi_bid",
    "dofi_ask",
    "ofi_1s",
    "cancel_asymmetry",
    # Placeholders for features only rich hub computes from rolling windows.
    "ofi_30s",
    "ofi_60s",
    "ofi_300s",
    "top1_depth_imbalance",
    "top3_depth_imbalance",
    "top5_depth_imbalance",
    "top10_depth_imbalance",
    "DOFI",
    "depth_delta",
    "levels_crossed",
    "sweep_detected",
    "reclaim_detected",
)


class UnexpectedEndOfStream(Exception):
    """Raised when the stream ends mid-record. Caller may treat as EOF."""


@dataclass
class StreamingRithmicRecord:
    capture_ts_ns: int
    template_id: int
    payload: bytes


def iter_rithmic_records_streaming(
    path: str | Path,
    *,
    read_chunk: int = 65_536,
    skip_before_ns: int | None = None,
    stop_after_ns: int | None = None,
    skip_counter: list[int] | None = None,
) -> Iterator[StreamingRithmicRecord]:
    """Yield records from a Rithmic pb.zst without buffering the whole file.

    Supports multiple concatenated session headers (daemon re-open on disconnect).
    Handles partial reads at chunk boundaries by draining the stream_reader.

    skip_before_ns: if set, records with capture_ts_ns strictly before this are
        discarded *without* materializing their payload (skips the plen bytes
        in the stream) -- huge speedup on long time-filters.
    stop_after_ns: if set, iteration ends as soon as a record's capture_ts_ns
        exceeds this threshold. Assumes the file is roughly time-ordered.
    skip_counter: optional one-element list used to report skipped-record count.
    """
    file_path = Path(path)
    dctx = zstd.ZstdDecompressor()
    skipped = 0
    with file_path.open("rb") as fh:
        with dctx.stream_reader(fh, read_across_frames=True) as sr:
            # Session header (may reappear later on reconnect).
            _consume_session_header(sr)
            while True:
                magic = _read_exact(sr, 4, allow_eof=True)
                if magic is None or len(magic) == 0:
                    return
                if magic == RECORD_MAGIC:
                    hdr_rest = _read_exact(sr, 8 + 4 + 4)
                    if hdr_rest is None:
                        return
                    recv_ns = struct.unpack_from("<Q", hdr_rest, 0)[0]
                    tid = struct.unpack_from("<I", hdr_rest, 8)[0]
                    plen = struct.unpack_from("<I", hdr_rest, 12)[0]
                    if stop_after_ns is not None and recv_ns > stop_after_ns > 0:
                        if skip_counter is not None:
                            skip_counter[0] = skipped
                        return
                    if skip_before_ns is not None and 0 < recv_ns < skip_before_ns:
                        # Skip plen bytes of payload without materializing.
                        _skip_bytes(sr, plen)
                        skipped += 1
                        continue
                    payload = _read_exact(sr, plen)
                    if payload is None or len(payload) != plen:
                        return
                    yield StreamingRithmicRecord(
                        capture_ts_ns=int(recv_ns),
                        template_id=int(tid),
                        payload=bytes(payload),
                    )
                    continue
                if magic == STREAM_MAGIC[:4]:
                    rest = _read_exact(sr, 4)
                    if rest is None or magic + rest != STREAM_MAGIC:
                        raise ValueError(
                            f"unexpected magic at record boundary: {magic + (rest or b'')!r}"
                        )
                    _consume_session_header_body(sr)
                    continue
                raise ValueError(f"bad record magic: {bytes(magic)!r}")
    if skip_counter is not None:
        skip_counter[0] = skipped


def _skip_bytes(sr, n: int) -> None:
    """Advance the stream by n bytes, discarding them."""
    remaining = n
    while remaining > 0:
        chunk = sr.read(min(remaining, 65_536))
        if not chunk:
            return
        remaining -= len(chunk)


def _read_exact(sr, n: int, *, allow_eof: bool = False) -> bytes | None:
    """Read exactly n bytes from a zstd stream_reader, draining if needed."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sr.read(n - len(buf))
        if not chunk:
            if allow_eof and len(buf) == 0:
                return b""
            if len(buf) == 0:
                return None
            return None
        buf.extend(chunk)
    return bytes(buf)


def _consume_session_header(sr) -> None:
    magic = _read_exact(sr, 8)
    if magic is None or magic != STREAM_MAGIC:
        raise ValueError(f"not a RMB stream (magic={magic!r})")
    _consume_session_header_body(sr)


def _consume_session_header_body(sr) -> None:
    # version u16
    version = _read_exact(sr, 2)
    if version is None:
        raise UnexpectedEndOfStream("truncated session header at version")
    sym_len_b = _read_exact(sr, 1)
    if sym_len_b is None:
        raise UnexpectedEndOfStream("truncated session header at sym_len")
    sym_len = sym_len_b[0]
    if sym_len and _read_exact(sr, sym_len) is None:
        raise UnexpectedEndOfStream("truncated session header at symbol")
    exch_len_b = _read_exact(sr, 1)
    if exch_len_b is None:
        raise UnexpectedEndOfStream("truncated session header at exch_len")
    exch_len = exch_len_b[0]
    if exch_len and _read_exact(sr, exch_len) is None:
        raise UnexpectedEndOfStream("truncated session header at exchange")
    start_ns = _read_exact(sr, 8)
    if start_ns is None:
        raise UnexpectedEndOfStream("truncated session header at start_ns")


# ---------------------------------------------------------------------------
# Event-at-a-time canonical builder
# ---------------------------------------------------------------------------


class StreamingCanonicalBuilder:
    """Consume Rithmic records, emit canonical_v5 events (dicts) one at a time.

    Replaces `build_canonical_v5_from_dataframes`'s in-memory DataFrame approach.
    Per-instrument order book + group-id state are kept, same as batch mode.
    """

    def __init__(self, group_gap_ns: int = 1_000_000) -> None:
        self.group_gap_ns = int(group_gap_ns)
        self.books: dict[str, _DboOrderBook] = {}
        # P7.9 — per-instrument level-aggregate book driven by ``order_book``
        # template (156). Sibling to ``books`` (per-order DBO state); both are
        # maintained in parallel from independent event streams.
        self.level_books: dict[str, _LevelOrderBook] = {}
        self.last_group_state: dict[str, dict[str, object]] = {}
        self.event_group_id: int = 0
        self.local_recv_idx: int = 0

    def on_record(
        self,
        record: StreamingRithmicRecord,
        modules: dict[str, object],
    ) -> Iterator[dict[str, object]]:
        self.local_recv_idx += 1
        template_id = extract_template_id(record.payload) or record.template_id
        class_name, message, _fields = classify_payload(record.payload, modules)
        if message is None:
            return
        if class_name == "depth_by_order":
            yield from self._emit_dbo_bundle(record, message, template_id)
            return
        if class_name == "last_trade":
            yield self._emit_trade(record, message, template_id)
            return
        if class_name == "order_book":
            # P7.9 — apply level-book updates from template 156. Does NOT
            # yield canonical events to the bucket aggregator (existing
            # event-rate counters are unaffected); the level book is read
            # directly off ``self.level_books[symbol]`` by downstream
            # consumers that need ``best_bid_size`` etc.
            self._apply_order_book(record, message, template_id)
            return

    def _emit_dbo_bundle(
        self,
        record: StreamingRithmicRecord,
        message,
        template_id: int,
    ) -> Iterator[dict[str, object]]:
        symbol = str(getattr(message, "symbol", "") or "")
        source_ts_ns = (
            int(getattr(message, "source_ssboe", 0) or 0) * 1_000_000_000
            + int(getattr(message, "source_usecs", 0) or 0) * 1_000
            + int(getattr(message, "source_nsecs", 0) or 0)
        )
        plant_ts_ns = (
            int(getattr(message, "ssboe", 0) or 0) * 1_000_000_000
            + int(getattr(message, "usecs", 0) or 0) * 1_000
        )
        seq_num = int(getattr(message, "sequence_number", 0) or 0)
        update_types = coerce_to_list(getattr(message, "update_type", []))
        transaction_types = coerce_to_list(getattr(message, "transaction_type", []))
        depth_prices = coerce_to_list(getattr(message, "depth_price", []))
        depth_sizes = coerce_to_list(getattr(message, "depth_size", []))
        priorities = coerce_to_list(getattr(message, "depth_order_priority", []))
        order_ids = coerce_to_list(getattr(message, "exchange_order_id", []))
        max_len = max(
            len(update_types), len(transaction_types), len(depth_prices),
            len(depth_sizes), len(priorities), len(order_ids), 1,
        )

        for idx in range(max_len):
            dbo_row = {
                "instrument": symbol,
                "local_recv_idx": self.local_recv_idx * 1000 + idx,
                "source_ts_ns": source_ts_ns,
                "plant_ts_ns": plant_ts_ns,
                "recv_ts_ns": int(record.capture_ts_ns),
                "sequence_number": seq_num,
                "exchange_order_id": str(order_ids[idx]) if idx < len(order_ids) else "",
                "update_type": int(update_types[idx]) if idx < len(update_types) else 0,
                "transaction_type": (
                    int(transaction_types[idx]) if idx < len(transaction_types) else 0
                ),
                "depth_price": float(depth_prices[idx]) if idx < len(depth_prices) else 0.0,
                "depth_size": float(depth_sizes[idx]) if idx < len(depth_sizes) else 0.0,
                "depth_order_priority": int(priorities[idx]) if idx < len(priorities) else 0,
            }
            yield from self._apply_dbo_event(dbo_row)

    def _apply_dbo_event(self, row: dict[str, object]) -> Iterator[dict[str, object]]:
        instrument = str(row["instrument"])
        book = self.books.setdefault(instrument, _DboOrderBook())
        pre_bid = book.best_bid()
        pre_ask = book.best_ask()
        cluster_pre_bid = pre_bid
        cluster_pre_ask = pre_ask

        current_source_ts = int(row["source_ts_ns"])
        current_seq = int(row["sequence_number"])
        state = self.last_group_state.get(instrument)
        if current_source_ts > 0 and current_seq > 0:
            if (
                state is not None
                and int(state.get("source_ts_ns", 0) or 0) > 0
                and current_source_ts - int(state["source_ts_ns"]) <= self.group_gap_ns
                and current_seq - int(state["sequence_number"]) in {0, 1}
            ):
                group_id = int(state["event_group_id"])
                group_quality = "source_ts_sequence"
                cluster_pre_bid = float(state["cluster_pre_bid"])
                cluster_pre_ask = float(state["cluster_pre_ask"])
            else:
                self.event_group_id += 1
                group_id = self.event_group_id
                group_quality = "source_ts_sequence"
        else:
            self.event_group_id += 1
            group_id = self.event_group_id
            group_quality = "recv_order_fallback"

        self.last_group_state[instrument] = {
            "event_group_id": group_id,
            "source_ts_ns": current_source_ts,
            "sequence_number": current_seq,
            "cluster_pre_bid": cluster_pre_bid,
            "cluster_pre_ask": cluster_pre_ask,
        }

        side = _to_side(int(row["transaction_type"]))
        canonical_event_type, lifecycle_quality, previous_size = book.apply_dbo(
            exchange_order_id=str(row["exchange_order_id"]),
            side=side,
            price=float(row["depth_price"]),
            size=float(row["depth_size"]),
            priority=int(row["depth_order_priority"]),
            update_type=int(row["update_type"]),
        )
        post_bid = book.best_bid()
        post_ask = book.best_ask()

        add_count = 1 if canonical_event_type == "ADD" else 0
        modify_count = 1 if canonical_event_type == "MODIFY" else 0
        cancel_count = 1 if canonical_event_type == "DELETE" else 0
        add_volume = float(row["depth_size"]) if add_count else 0.0
        modify_volume = (
            abs(float(row["depth_size"]) - previous_size) if modify_count else 0.0
        )
        cancel_volume = (
            previous_size if cancel_count and previous_size > 0
            else (float(row["depth_size"]) if cancel_count else 0.0)
        )

        yield {
            "event_ts_ns": current_source_ts if current_source_ts > 0 else int(row["recv_ts_ns"]),
            "source_ts_ns": current_source_ts,
            "plant_ts_ns": int(row["plant_ts_ns"]),
            "recv_ts_ns": int(row["recv_ts_ns"]),
            "instrument": instrument,
            "canonical_event_type": canonical_event_type,
            "side": side,  # "B" / "A" / "N" (for per-side OFI/DOFI aggregation)
            "add_count": add_count,
            "modify_count": modify_count,
            "cancel_count": cancel_count,
            "add_volume": add_volume,
            "modify_volume": modify_volume,
            "cancel_volume": cancel_volume,
            "trade_size": 0.0,
            "aggressor_side": 0,
            "pre_bid": pre_bid,
            "pre_ask": pre_ask,
            "post_bid": post_bid,
            "post_ask": post_ask,
        }

    def _emit_trade(
        self,
        record: StreamingRithmicRecord,
        message,
        template_id: int,
    ) -> dict[str, object]:
        self.event_group_id += 1
        symbol = str(getattr(message, "symbol", "") or "")
        source_ts_ns = (
            int(getattr(message, "source_ssboe", 0) or 0) * 1_000_000_000
            + int(getattr(message, "source_usecs", 0) or 0) * 1_000
            + int(getattr(message, "source_nsecs", 0) or 0)
        )
        plant_ts_ns = (
            int(getattr(message, "ssboe", 0) or 0) * 1_000_000_000
            + int(getattr(message, "usecs", 0) or 0) * 1_000
        )
        aggressor_code = int(getattr(message, "aggressor", 0) or 0)
        aggressor_side = 1 if aggressor_code == 1 else (-1 if aggressor_code == 2 else 0)
        trade_price = float(getattr(message, "trade_price", 0.0) or 0.0)
        trade_size = float(getattr(message, "trade_size", 0) or 0)

        book = self.books.setdefault(symbol, _DboOrderBook())
        pre_bid = book.best_bid()
        pre_ask = book.best_ask()

        return {
            "event_ts_ns": source_ts_ns if source_ts_ns > 0 else int(record.capture_ts_ns),
            "source_ts_ns": source_ts_ns,
            "plant_ts_ns": plant_ts_ns,
            "recv_ts_ns": int(record.capture_ts_ns),
            "instrument": symbol,
            "canonical_event_type": "TRADE",
            "side": "N",
            "add_count": 0,
            "modify_count": 0,
            "cancel_count": 0,
            "add_volume": 0.0,
            "modify_volume": 0.0,
            "cancel_volume": 0.0,
            "trade_size": trade_size if trade_price > 0 and trade_size > 0 else 0.0,
            "aggressor_side": aggressor_side,
            "pre_bid": pre_bid,
            "pre_ask": pre_ask,
            "post_bid": pre_bid,
            "post_ask": pre_ask,
        }

    # ------------------------------------------------------------------
    # P7.9 — order_book template 156 dispatch
    # ------------------------------------------------------------------

    # Rithmic OrderBook.UpdateType enum (from order_book.proto)
    _OB_CLEAR_ORDER_BOOK = 1
    _OB_NO_BOOK = 2
    _OB_SNAPSHOT_IMAGE = 3
    _OB_BEGIN = 4
    _OB_MIDDLE = 5
    _OB_END = 6
    _OB_SOLO = 7

    # presence_bits flags
    _PB_BID = 1
    _PB_ASK = 2

    def _apply_order_book(
        self,
        record: StreamingRithmicRecord,
        message,
        template_id: int,
    ) -> None:
        """Apply an OrderBook (template 156) message to the per-instrument
        ``_LevelOrderBook``. Maintains the level-aggregate book in parallel
        with the per-order ``_DboOrderBook``.

        Per P7.9.1 spec:
          * SOLO/BEGIN/MIDDLE/END: per-level update; ``size==0`` deletes the level.
          * SNAPSHOT_IMAGE: atomic replace of one or both sides per ``presence_bits``.
          * CLEAR_ORDER_BOOK: clear both sides; mark book invalid.
          * NO_BOOK: clear both sides; mark book invalid.
        """
        symbol = str(getattr(message, "symbol", "") or "")
        update_type = int(getattr(message, "update_type", 0) or 0)
        presence = int(getattr(message, "presence_bits", 0) or 0)
        bid_prices = coerce_to_list(getattr(message, "bid_price", []))
        bid_sizes = coerce_to_list(getattr(message, "bid_size", []))
        bid_orders = coerce_to_list(getattr(message, "bid_orders", []))
        ask_prices = coerce_to_list(getattr(message, "ask_price", []))
        ask_sizes = coerce_to_list(getattr(message, "ask_size", []))
        ask_orders = coerce_to_list(getattr(message, "ask_orders", []))

        lb = self.level_books.setdefault(symbol, _LevelOrderBook())

        if update_type == self._OB_CLEAR_ORDER_BOOK:
            lb.reset()
            return
        if update_type == self._OB_NO_BOOK:
            lb.mark_no_book()
            return

        if update_type == self._OB_SNAPSHOT_IMAGE:
            # Build (price, size, n_orders) tuples for each side, ignoring
            # padding. Apply only the side(s) indicated by presence_bits.
            bid_levels = None
            ask_levels = None
            if presence & self._PB_BID:
                bid_levels = []
                for i in range(len(bid_prices)):
                    p = float(bid_prices[i])
                    s = int(bid_sizes[i]) if i < len(bid_sizes) else 0
                    n = int(bid_orders[i]) if i < len(bid_orders) else 0
                    bid_levels.append((p, s, n))
            if presence & self._PB_ASK:
                ask_levels = []
                for i in range(len(ask_prices)):
                    p = float(ask_prices[i])
                    s = int(ask_sizes[i]) if i < len(ask_sizes) else 0
                    n = int(ask_orders[i]) if i < len(ask_orders) else 0
                    ask_levels.append((p, s, n))
            lb.apply_snapshot(bid_levels=bid_levels, ask_levels=ask_levels)
            return

        # SOLO/BEGIN/MIDDLE/END: per-level updates.
        if update_type == self._OB_SOLO:
            kind = "SOLO"
        elif update_type == self._OB_BEGIN:
            kind = "BEGIN"
        elif update_type == self._OB_MIDDLE:
            kind = "MIDDLE"
        elif update_type == self._OB_END:
            kind = "END"
        else:
            return  # unknown update_type; ignore defensively

        if presence & self._PB_BID:
            for i in range(len(bid_prices)):
                p = float(bid_prices[i])
                s = int(bid_sizes[i]) if i < len(bid_sizes) else 0
                n = int(bid_orders[i]) if i < len(bid_orders) else 0
                lb.apply_level("B", p, s, n, update_kind=kind)
        if presence & self._PB_ASK:
            for i in range(len(ask_prices)):
                p = float(ask_prices[i])
                s = int(ask_sizes[i]) if i < len(ask_sizes) else 0
                n = int(ask_orders[i]) if i < len(ask_orders) else 0
                lb.apply_level("A", p, s, n, update_kind=kind)


# ---------------------------------------------------------------------------
# Online bucket aggregator
# ---------------------------------------------------------------------------


class StreamingBucketAggregator:
    def __init__(self, bucket_seconds: int, default_symbol: str = "") -> None:
        self.bucket_seconds = int(bucket_seconds)
        self.bucket_ns = self.bucket_seconds * 1_000_000_000
        self.default_symbol = default_symbol
        self.current_bucket_ns: int | None = None
        self.cur: dict[str, object] | None = None
        self.rows: list[dict[str, object]] = []

    def on_event(self, event: dict[str, object]) -> None:
        event_ts_ns = int(event["event_ts_ns"])
        bucket_ts_ns = (event_ts_ns // self.bucket_ns) * self.bucket_ns
        if self.current_bucket_ns != bucket_ts_ns:
            self._close_bucket()
            self.current_bucket_ns = bucket_ts_ns
            self.cur = self._new_bucket(bucket_ts_ns, str(event.get("instrument", "") or self.default_symbol))
        self._accumulate(event)

    def _new_bucket(self, bucket_ts_ns: int, symbol: str) -> dict[str, object]:
        return {
            "bucket_ts_ns": bucket_ts_ns,
            "symbol": symbol,
            "add_count": 0,
            "modify_count": 0,
            "delete_count": 0,
            "add_volume": 0.0,
            "modify_volume": 0.0,
            "delete_volume": 0.0,
            # Stage B: per-side DBO counts. Bids use side=='B', asks side=='A'.
            # Historical mbo_feature_pipeline_v3 builds arrive_bid / cancel_bid /
            # arrive_ask / cancel_ask exactly this way (ADD per side, DELETE per side).
            "arrive_bid": 0,
            "arrive_ask": 0,
            "cancel_bid": 0,
            "cancel_ask": 0,
            "modify_bid": 0,
            "modify_ask": 0,
            "rithmic_trade_count": 0,
            "rithmic_trade_volume": 0.0,
            "rithmic_signed_volume": 0.0,
            "source_ts_last": 0,
            "plant_ts_last": 0,
            "recv_wall_last": 0,
            "pre_bid_last": 0.0,
            "pre_ask_last": 0.0,
            "latency_ms_sum": 0.0,
            "latency_ms_count": 0,
        }

    def _accumulate(self, event: dict[str, object]) -> None:
        assert self.cur is not None
        b = self.cur
        et = event["canonical_event_type"]
        side = str(event.get("side", "N"))
        if et == "ADD":
            b["add_count"] = int(b["add_count"]) + 1
            b["add_volume"] = float(b["add_volume"]) + float(event["add_volume"])
            if side == "B":
                b["arrive_bid"] = int(b["arrive_bid"]) + 1
            elif side == "A":
                b["arrive_ask"] = int(b["arrive_ask"]) + 1
        elif et == "MODIFY":
            b["modify_count"] = int(b["modify_count"]) + 1
            b["modify_volume"] = float(b["modify_volume"]) + float(event["modify_volume"])
            if side == "B":
                b["modify_bid"] = int(b["modify_bid"]) + 1
            elif side == "A":
                b["modify_ask"] = int(b["modify_ask"]) + 1
        elif et == "DELETE":
            b["delete_count"] = int(b["delete_count"]) + 1
            b["delete_volume"] = float(b["delete_volume"]) + float(event["cancel_volume"])
            if side == "B":
                b["cancel_bid"] = int(b["cancel_bid"]) + 1
            elif side == "A":
                b["cancel_ask"] = int(b["cancel_ask"]) + 1
        elif et == "TRADE":
            size = float(event["trade_size"])
            side = int(event["aggressor_side"])
            if size > 0:
                b["rithmic_trade_count"] = int(b["rithmic_trade_count"]) + 1
                b["rithmic_trade_volume"] = float(b["rithmic_trade_volume"]) + size
                b["rithmic_signed_volume"] = float(b["rithmic_signed_volume"]) + (size * side)

        source_ts = int(event["source_ts_ns"])
        plant_ts = int(event["plant_ts_ns"])
        recv_ts = int(event["recv_ts_ns"])
        if source_ts > int(b["source_ts_last"]):
            b["source_ts_last"] = source_ts
        if plant_ts > int(b["plant_ts_last"]):
            b["plant_ts_last"] = plant_ts
        if recv_ts > int(b["recv_wall_last"]):
            b["recv_wall_last"] = recv_ts
        if source_ts > 0 and recv_ts > 0:
            latency_ms = max(0.0, (recv_ts - source_ts) / 1_000_000.0)
            b["latency_ms_sum"] = float(b["latency_ms_sum"]) + latency_ms
            b["latency_ms_count"] = int(b["latency_ms_count"]) + 1

        pre_bid = float(event["pre_bid"])
        pre_ask = float(event["pre_ask"])
        if pre_bid > float(b["pre_bid_last"]):
            b["pre_bid_last"] = pre_bid
        if pre_ask > float(b["pre_ask_last"]):
            b["pre_ask_last"] = pre_ask

    def _close_bucket(self) -> None:
        if self.cur is None:
            return
        b = self.cur
        add = int(b["add_count"])
        mod = int(b["modify_count"])
        dele = int(b["delete_count"])
        event_rate = (add + mod + dele) / float(self.bucket_seconds)
        cancel_to_add = (dele / add) if add > 0 else 0.0
        modify_to_add = (mod / add) if add > 0 else 0.0
        signed = float(b["rithmic_signed_volume"])
        latency_ms = (
            float(b["latency_ms_sum"]) / int(b["latency_ms_count"])
            if int(b["latency_ms_count"]) > 0
            else float("nan")
        )
        pre_bid = float(b["pre_bid_last"])
        pre_ask = float(b["pre_ask_last"])
        valid = pre_bid > 0 and pre_ask > 0 and pre_bid < pre_ask
        mid = (pre_bid + pre_ask) / 2.0 if valid else float("nan")
        spread = (pre_ask - pre_bid) if valid else float("nan")
        arrive_bid = int(b["arrive_bid"])
        arrive_ask = int(b["arrive_ask"])
        cancel_bid = int(b["cancel_bid"])
        cancel_ask = int(b["cancel_ask"])
        # Stage B: OFI/DOFI per historical compute_rolling_features:
        #     dofi_bid = arrive_bid - cancel_bid
        #     dofi_ask = arrive_ask - cancel_ask
        #     ofi_1s   = dofi_bid - dofi_ask
        dofi_bid = float(arrive_bid - cancel_bid)
        dofi_ask = float(arrive_ask - cancel_ask)
        ofi_1s = dofi_bid - dofi_ask
        total_cancel = cancel_bid + cancel_ask
        cancel_asym = (
            float(cancel_bid - cancel_ask) / float(total_cancel)
            if total_cancel > 0
            else 0.0
        )
        row = {
            "bucket_ts": pd.Timestamp(int(b["bucket_ts_ns"]), unit="ns", tz="UTC"),
            "symbol": b["symbol"],
            "add_count": add,
            "modify_count": mod,
            "delete_count": dele,
            "add_volume": float(b["add_volume"]),
            "modify_volume": float(b["modify_volume"]),
            "delete_volume": float(b["delete_volume"]),
            "event_rate": event_rate,
            "cancel_to_add_ratio": cancel_to_add,
            "modify_to_add_ratio": modify_to_add,
            "rithmic_trade_count": int(b["rithmic_trade_count"]),
            "rithmic_trade_volume": float(b["rithmic_trade_volume"]),
            "rithmic_signed_volume": signed,
            "rithmic_delta": signed,
            "rithmic_source_ts_ns": int(b["source_ts_last"]),
            "rithmic_plant_ts_ns": int(b["plant_ts_last"]),
            "rithmic_recv_wall_ns": int(b["recv_wall_last"]),
            "rithmic_latency_ms": latency_ms,
            "rithmic_bid": pre_bid,
            "rithmic_ask": pre_ask,
            "rithmic_mid": mid,
            "rithmic_spread": spread,
            # Stage B per-side + OFI/DOFI (ofi_30s/60s/300s computed in rich hub).
            "arrive_bid": arrive_bid,
            "arrive_ask": arrive_ask,
            "cancel_bid": cancel_bid,
            "cancel_ask": cancel_ask,
            "dofi_bid": dofi_bid,
            "dofi_ask": dofi_ask,
            "ofi_1s": ofi_1s,
            "cancel_asymmetry": cancel_asym,
            # Placeholder NaN rollings (filled by rich hub).
            "ofi_30s": float("nan"),
            "ofi_60s": float("nan"),
            "ofi_300s": float("nan"),
        }
        for col in DEPTH_NAN_COLS:
            row[col] = float("nan")
        self.rows.append(row)
        self.cur = None
        self.current_bucket_ns = None

    def snapshot(self) -> pd.DataFrame:
        if not self.rows:
            return pd.DataFrame(columns=list(OUTPUT_SCHEMA))
        df = pd.DataFrame(self.rows)
        return df.reindex(columns=list(OUTPUT_SCHEMA))

    def finalize(self) -> pd.DataFrame:
        self._close_bucket()
        return self.snapshot()

    def finalize_at(self, wallclock_ns: int) -> pd.DataFrame:
        """Like finalize(), but also fills empty zero-count buckets for any
        second between the last event's bucket and `wallclock_ns`.

        Added 2026-04-29 evening. The original `finalize()` only emits
        buckets that contained events; quiet-market periods produce no
        rows. The live merge with Databento (which DOES emit a bar per
        second regardless of activity) then has Databento bars without
        matching Rithmic rows, causing per-bar `aggression_ratio_rithmic_present`
        to flip False → repeated parity flickers.

        This method emits an empty (all-zero counts) row for every
        bucket second that has no events, up to but not including the
        currently-open wallclock bucket. Backtest/replay callers use
        `finalize()` (unchanged); the live writer thread uses
        `finalize_at(time.time_ns())`.
        """
        self._close_bucket()
        if not self.rows:
            # No events seen yet; nothing to fill in.
            return self.snapshot()
        # The row dicts in self.rows store `bucket_ts` as pd.Timestamp,
        # not `bucket_ts_ns` (raw int). Convert.
        last_ts = self.rows[-1].get("bucket_ts")
        if last_ts is None:
            return self.snapshot()
        last_bucket_ns = int(pd.Timestamp(last_ts).value)
        target_bucket_ns = (int(wallclock_ns) // self.bucket_ns) * self.bucket_ns
        last_symbol = str(self.rows[-1].get("symbol", "") or "")
        if not last_symbol:
            last_symbol = self.default_symbol
        ns = last_bucket_ns + self.bucket_ns
        # Build empty buckets via the standard close path so that rows
        # land in OUTPUT schema (with derived fields), not CUR schema.
        while ns < target_bucket_ns:
            self.cur = self._new_bucket(ns, last_symbol)
            self.current_bucket_ns = ns
            self._close_bucket()
            ns += self.bucket_ns
        return self.snapshot()


# ---------------------------------------------------------------------------
# Pipeline orchestrator: stream records -> canonical -> buckets -> parquet
# ---------------------------------------------------------------------------


def _atomic_parquet_write(df: pd.DataFrame, path: Path, retries: int = 5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    last: Exception | None = None
    for attempt in range(retries):
        try:
            tmp.replace(path)
            return
        except PermissionError as exc:
            last = exc
            time.sleep(0.15 * (attempt + 1))
    try:
        df.to_parquet(path, index=False)
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    except Exception as exc:
        raise last or exc


@dataclass
class StreamingRunStats:
    records_in: int = 0
    canonical_events: int = 0
    filtered_by_window: int = 0
    flushes: int = 0


def run_streaming(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    proto_dir: str | Path,
    proto_out_dir: str | Path,
    buckets: Iterable[str] = ("1s", "5s", "30s"),
    flush_every_seconds: float = 60.0,
    start_ns: int | None = None,
    end_ns: int | None = None,
    progress_every_records: int = 200_000,
    print_fn=print,
) -> StreamingRunStats:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    generated_dir = ensure_proto_modules(proto_dir, proto_out_dir)
    modules = load_proto_modules(generated_dir)

    builder = StreamingCanonicalBuilder()
    aggregators: dict[str, StreamingBucketAggregator] = {
        b: StreamingBucketAggregator(BUCKET_TO_SEC[b]) for b in buckets
    }

    stats = StreamingRunStats()
    last_flush = time.time()

    def _flush(final: bool = False) -> None:
        for bucket, agg in aggregators.items():
            df = agg.finalize() if final else agg.snapshot()
            path = out_dir / f"rithmic_dbo_features_{bucket}.parquet"
            _atomic_parquet_write(df, path)
        stats.flushes += 1

    # The record's capture_ts_ns (host receive nanos) is within ~a few ms of
    # source_ts_ns, so we can pre-filter entire records *inside the iterator*
    # (no protobuf decode, no payload allocation) using a 1-second slack on
    # each side. The final fine-grained filter on event_ts_ns is kept in the
    # inner loop to handle any skew.
    pre_filter_start_ns = (start_ns - 1_000_000_000) if start_ns is not None else None
    pre_filter_end_ns = (end_ns + 1_000_000_000) if end_ns is not None else None
    skip_counter = [0]

    try:
        for record in iter_rithmic_records_streaming(
            input_path,
            skip_before_ns=pre_filter_start_ns,
            stop_after_ns=pre_filter_end_ns,
            skip_counter=skip_counter,
        ):
            stats.records_in += 1
            for event in builder.on_record(record, modules):
                event_ts_ns = int(event["event_ts_ns"])
                if start_ns is not None and event_ts_ns < start_ns:
                    stats.filtered_by_window += 1
                    continue
                if end_ns is not None and event_ts_ns > end_ns:
                    stats.filtered_by_window += 1
                    continue
                stats.canonical_events += 1
                for agg in aggregators.values():
                    agg.on_event(event)

            if stats.records_in % progress_every_records == 0:
                print_fn(
                    f"[stream] records={stats.records_in:,} "
                    f"events={stats.canonical_events:,} "
                    f"filtered={stats.filtered_by_window:,}"
                )

            now = time.time()
            if now - last_flush >= flush_every_seconds:
                _flush(final=False)
                last_flush = now
    finally:
        _flush(final=True)

    print_fn(
        f"[stream] DONE records={stats.records_in:,} "
        f"events={stats.canonical_events:,} "
        f"filtered={stats.filtered_by_window:,} flushes={stats.flushes}"
    )
    return stats
