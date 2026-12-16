"""Rithmic .pb.zst capture -> CanonicalMarketEvent adapter.

Reference: the V5 build plan (not included) §1.7.3.

This adapter is the ONLY ingestion path for Rithmic captures. Its output is
fed DIRECTLY into the feature pipeline (no degradation transform — Rithmic is
the live target). The Databento adapter, in contrast, must pass through
``rithmic_degradation`` before reaching features.

Both adapters share the exact same downstream code path: ``compute_features``
does not know which adapter produced its input events.

This file is one of two places (the other being ``databento_adapter.py``)
that may import vendor-specific bindings. The R|Api+ protobuf parsing itself
is vendored under ``v5/feed/rithmic_parser/``.

Rithmic template ids translated to canonical events:

    150  LastTrade            -> TRADE (with aggressor when reported)
    151  BestBidOffer         -> BBO
    160  DepthByOrder         -> ADD / MODIFY / CANCEL (per update_type)
    161  DepthByOrderEndEvent -> emits an F_LAST sentinel on the prior event;
                                  no canonical event produced.

Other templates (156 OrderBook MBP, 152 statistics, 159 front-month, etc.)
are observed but do not currently produce canonical events. They will be
added under quarantine-feature classes when needed.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import zstandard as zstd

from v5.feed.canonical_schema import (
    AggressorSide,
    CanonicalMarketEvent,
    EventType,
    Side,
)
from v5.feed.rithmic_parser import (
    TelemetryRecord,
    V5IRMsg,
    dispatch_payload,
    iter_envelope,
)
from v5.feed.tick_sizes import tick_size_usd

log = logging.getLogger(__name__)

# Rithmic depth-by-order (tid 160) enum constants — mirror those in the
# translator from my earlier project (not included).
_DBO_UPDATE_NEW = 1
_DBO_UPDATE_CHANGE = 2
_DBO_UPDATE_DELETE = 3

_DBO_TXN_BUY = 1   # bid-side
_DBO_TXN_SELL = 2  # ask-side

_LT_AGGRESSOR_BUY = 1
_LT_AGGRESSOR_SELL = 2

# Templates we know how to translate; everything else is observed-only.
_TID_LAST_TRADE = 150
_TID_BBO = 151
_TID_DEPTH_BY_ORDER = 160
_TID_DBO_END = 161

_TICK_MISALIGN_REPORTED: set[str] = set()


def _order_id_to_int(raw_oid: Any) -> int | None:
    """Rithmic exchange_order_id is a string. Convert to int64 deterministically.

    Mirrors the FNV-1a fallback used by the prior translator. Returns None
    when the field is empty or absent (callers will then either fall back to
    the SPSS hash per plan §1.7.4.1 or emit DEGRADED_ORDER_ID).
    """
    if raw_oid is None:
        return None
    if isinstance(raw_oid, int):
        return raw_oid & ((1 << 64) - 1) if raw_oid != 0 else None
    s = str(raw_oid)
    if not s:
        return None
    try:
        v = int(s)
        return v & ((1 << 64) - 1) if v != 0 else None
    except ValueError:
        h = 0xCBF29CE484222325
        for b in s.encode("utf-8"):
            h ^= b
            h = (h * 0x100000001B3) & ((1 << 64) - 1)
        return h


def _price_to_ticks(price_usd: float, tick_usd: float, symbol: str) -> int:
    """Convert float USD price -> integer ticks, round-to-nearest.

    Rithmic carries prices as doubles; we use round-to-nearest to absorb
    1e-14-style FP noise. Misalignment beyond 1 ULP is logged once per symbol.
    """
    if tick_usd <= 0:
        raise ValueError(f"non-positive tick size for {symbol}: {tick_usd}")
    raw = price_usd / tick_usd
    rounded = int(round(raw))
    if abs(raw - rounded) > 1e-6 and symbol not in _TICK_MISALIGN_REPORTED:
        log.warning(
            "Rithmic price not on tick grid for %s: price=%.10f tick=%.10f (further "
            "occurrences suppressed)",
            symbol, price_usd, tick_usd,
        )
        _TICK_MISALIGN_REPORTED.add(symbol)
    return rounded


def _dbo_event_type(update_type: int) -> EventType | None:
    if update_type == _DBO_UPDATE_NEW:
        return "ADD"
    if update_type == _DBO_UPDATE_CHANGE:
        return "MODIFY"
    if update_type == _DBO_UPDATE_DELETE:
        return "CANCEL"
    return None


def _dbo_side(transaction_type: int) -> Side:
    if transaction_type == _DBO_TXN_BUY:
        return "BID"
    if transaction_type == _DBO_TXN_SELL:
        return "ASK"
    return "UNKNOWN"


def _lt_aggressor(aggressor: int) -> AggressorSide:
    if aggressor == _LT_AGGRESSOR_BUY:
        return "BUY"
    if aggressor == _LT_AGGRESSOR_SELL:
        return "SELL"
    return "UNKNOWN"


def _convert_v5ir(msg: V5IRMsg) -> Iterator[CanonicalMarketEvent]:
    """Translate one V5IRMsg -> 0..N CanonicalMarketEvents.

    Yields nothing for messages whose template doesn't map to canonical events
    (statistics, front-month updates, OrderBook MBP, end-of-batch markers,
    subscription responses). Yields multiple events for batched templates:

      * DepthByOrder (tid 160) carries parallel REPEATED arrays — one batch
        protobuf produces N canonical events sharing the same outer timestamp.
      * BestBidOffer (tid 151) can update both sides — yields up to 2 events.
      * LastTrade (tid 150) is scalar — yields 0 or 1 events.
    """
    tid = msg.template_id
    symbol = msg.symbol or ""
    if not symbol:
        return
    try:
        tick_usd = tick_size_usd(symbol)
    except KeyError:
        # Unknown symbol — emit nothing rather than crash.
        return

    raw = msg.raw

    if tid == _TID_DEPTH_BY_ORDER:
        yield from _convert_depth_by_order(raw, msg, symbol, tick_usd)
        return

    if tid == _TID_LAST_TRADE:
        ev = _convert_last_trade(raw, msg, symbol, tick_usd)
        if ev is not None:
            yield ev
        return

    if tid == _TID_BBO:
        yield from _convert_bbo(raw, msg, symbol, tick_usd)
        return

    # tid 161 (DBO end), 156 (OrderBook MBP), 152..159, etc. — not translated.
    return


def _convert_depth_by_order(
    raw: Any, msg: V5IRMsg, symbol: str, tick_usd: float,
) -> Iterator[CanonicalMarketEvent]:
    """Translate one DepthByOrder batch protobuf into per-element events.

    The parallel REPEATED arrays (update_type, transaction_type, depth_price,
    depth_size, exchange_order_id) must all have the same length. The outer
    ts_event_ns / ts_recv_ns / sequence_number apply to every element.
    """
    update_types = list(raw.update_type)
    transaction_types = list(raw.transaction_type)
    prices = list(raw.depth_price)
    sizes = list(raw.depth_size)
    order_ids = list(raw.exchange_order_id) if raw.exchange_order_id else []
    n = len(update_types)
    if not (len(transaction_types) == len(prices) == len(sizes) == n):
        log.warning(
            "DepthByOrder batch length mismatch on %s: update_type=%d txn=%d "
            "price=%d size=%d (seq=%d) — skipping",
            symbol, n, len(transaction_types), len(prices), len(sizes),
            getattr(raw, "sequence_number", 0),
        )
        return
    sequence_id: int | None = int(getattr(raw, "sequence_number", 0)) or None
    for i in range(n):
        canonical = _dbo_event_type(int(update_types[i]))
        if canonical is None:
            continue
        side = _dbo_side(int(transaction_types[i]))
        price_usd = float(prices[i])
        size = int(sizes[i])
        price_ticks = _price_to_ticks(price_usd, tick_usd, symbol) if price_usd != 0 else 0
        order_id = _order_id_to_int(order_ids[i]) if i < len(order_ids) else None
        quality_flags: tuple[str, ...] = ()
        if order_id is None:
            quality_flags = ("DEGRADED_ORDER_ID",)
        yield CanonicalMarketEvent(
            ts_event_ns=msg.ts_event_ns,
            ts_recv_ns=msg.ts_recv_ns,
            source_feed="RITHMIC",
            symbol=symbol,
            event_type=canonical,
            side=side,
            price_ticks=price_ticks,
            size_contracts=size,
            order_id=order_id,
            sequence_id=sequence_id,
            aggressor_side="UNKNOWN",
            trade_id=None,
            quality_flags=quality_flags,
        )


def _convert_last_trade(
    raw: Any, msg: V5IRMsg, symbol: str, tick_usd: float,
) -> CanonicalMarketEvent | None:
    trade_size = int(getattr(raw, "trade_size", 0) or 0)
    if trade_size == 0:
        return None  # heartbeat / stat-only trade record.
    trade_price = float(getattr(raw, "trade_price", 0.0) or 0.0)
    aggressor_raw = int(getattr(raw, "aggressor", 0))
    aggressor = _lt_aggressor(aggressor_raw)
    price_ticks = _price_to_ticks(trade_price, tick_usd, symbol) if trade_price != 0 else 0
    trade_oid = _order_id_to_int(getattr(raw, "exchange_order_id", None))
    agg_oid = _order_id_to_int(getattr(raw, "aggressor_exchange_order_id", None))
    is_snapshot = bool(getattr(raw, "is_snapshot", False))
    quality_flags: tuple[str, ...] = ()
    if is_snapshot:
        quality_flags = quality_flags + ("SNAPSHOT_REBUILD",)
    if trade_oid is None and agg_oid is None:
        quality_flags = quality_flags + ("DEGRADED_ORDER_ID",)
    return CanonicalMarketEvent(
        ts_event_ns=msg.ts_event_ns,
        ts_recv_ns=msg.ts_recv_ns,
        source_feed="RITHMIC",
        symbol=symbol,
        event_type="TRADE",
        side="UNKNOWN",
        price_ticks=price_ticks,
        size_contracts=trade_size,
        order_id=trade_oid if trade_oid is not None else agg_oid,
        sequence_id=None,
        aggressor_side=aggressor,
        trade_id=trade_oid if trade_oid is not None else agg_oid,
        quality_flags=quality_flags,
    )


def _convert_bbo(
    raw: Any, msg: V5IRMsg, symbol: str, tick_usd: float,
) -> Iterator[CanonicalMarketEvent]:
    """Yield up to two BBO events (BID side, ASK side) per BestBidOffer message."""
    bid_price = float(getattr(raw, "bid_price", 0.0) or 0.0)
    ask_price = float(getattr(raw, "ask_price", 0.0) or 0.0)
    bid_size = int(getattr(raw, "bid_size", 0) or 0)
    ask_size = int(getattr(raw, "ask_size", 0) or 0)
    is_snapshot = bool(getattr(raw, "is_snapshot", False))
    quality_flags: tuple[str, ...] = ("SNAPSHOT_REBUILD",) if is_snapshot else ()
    for side_lit, price_usd, size in (
        ("BID", bid_price, bid_size),
        ("ASK", ask_price, ask_size),
    ):
        if price_usd <= 0 and size <= 0:
            continue
        price_ticks = _price_to_ticks(price_usd, tick_usd, symbol) if price_usd != 0 else 0
        yield CanonicalMarketEvent(
            ts_event_ns=msg.ts_event_ns,
            ts_recv_ns=msg.ts_recv_ns,
            source_feed="RITHMIC",
            symbol=symbol,
            event_type="BBO",
            side=side_lit,  # type: ignore[arg-type]
            price_ticks=price_ticks,
            size_contracts=size,
            order_id=None,
            sequence_id=None,
            aggressor_side="UNKNOWN",
            trade_id=None,
            quality_flags=quality_flags,
        )


class RithmicAdapter:
    """Rithmic .pb.zst capture -> CanonicalMarketEvent iterator.

    Plan §1.7.3: this adapter is the SOLE ingestion path for Rithmic data.
    Its output is fed directly to the feature pipeline at training time
    (Rithmic-source training data needs no degradation) and at live time.

    Symbol resolution: Rithmic protobufs carry the symbol string explicitly,
    so this adapter does not need a symbol map.
    """

    def __init__(self, symbol_filter: str | None = None) -> None:
        """
        Args:
          symbol_filter: If set, drop events whose symbol does not match.
            Most Rithmic captures contain a single symbol but the capture
            daemon may have multiplexed feeds.
        """
        self._symbol_filter = symbol_filter

    def replay_file(self, path: str | Path) -> Iterator[CanonicalMarketEvent]:
        """Yield canonical events from a single .pb.zst capture file.

        Uses the dbo-end-event boundary to add F_LAST to the *prior* emitted
        canonical event. F_LAST is the matching-event boundary marker the
        Phase 1 state engine uses to take snapshots.
        """
        path = Path(path)
        if path.suffix == ".zst":
            with path.open("rb") as fh:
                dctx = zstd.ZstdDecompressor()
                blob = dctx.stream_reader(fh).read()
        else:
            blob = path.read_bytes()
        yield from self._iter_blob(blob)

    def _iter_blob(self, blob: bytes) -> Iterator[CanonicalMarketEvent]:
        """Iterate canonical events with F_LAST tagged on the last element of
        each source V5IRMsg.

        Rationale: the Rithmic captures on disk (live_shadow/raw/rithmic*) do
        not include tid 161 (DepthByOrderEndEvent), so we cannot rely on it as
        a matching-event boundary. Each V5IRMsg corresponds to one logical
        matching event (one DepthByOrder batch, one LastTrade, one BBO), and
        the LAST canonical event emitted per V5IRMsg is the boundary. The
        Phase 1 state engine snapshots only at F_LAST.
        """
        for tid, payload, recv_ns in iter_envelope(blob):
            ir = dispatch_payload(tid, payload, recv_ns)
            if isinstance(ir, TelemetryRecord):
                # Unknown / parse-error records — drop silently in offline replay.
                continue
            if tid == _TID_DBO_END:
                # If a future capture format DOES include tid 161, we can use
                # it as a cross-message boundary. For now it produces no events
                # and we skip it. The current per-message F_LAST is sufficient.
                continue

            events: list[CanonicalMarketEvent] = []
            for ev in _convert_v5ir(ir):
                if self._symbol_filter is not None and ev.symbol != self._symbol_filter:
                    continue
                events.append(ev)
            if not events:
                continue
            # Tag the last event with F_LAST so the state engine knows it can
            # snapshot the book state.
            events[-1] = self._with_flag(events[-1], "F_LAST")
            yield from events

    @staticmethod
    def _with_flag(event: CanonicalMarketEvent, flag: str) -> CanonicalMarketEvent:
        """Return a copy of event with one extra quality flag (event is frozen)."""
        if flag in event.quality_flags:
            return event
        return CanonicalMarketEvent(
            ts_event_ns=event.ts_event_ns,
            ts_recv_ns=event.ts_recv_ns,
            source_feed=event.source_feed,
            symbol=event.symbol,
            event_type=event.event_type,
            side=event.side,
            price_ticks=event.price_ticks,
            size_contracts=event.size_contracts,
            order_id=event.order_id,
            sequence_id=event.sequence_id,
            aggressor_side=event.aggressor_side,
            trade_id=event.trade_id,
            quality_flags=event.quality_flags + (flag,),
        )


__all__ = ["RithmicAdapter"]
