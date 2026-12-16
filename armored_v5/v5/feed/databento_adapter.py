"""Databento DBN -> CanonicalMarketEvent adapter.

Reference: the V5 build plan (not included) §1.7.3.

This adapter ONLY translates the raw feed into the canonical schema. It does
NOT pass events to the feature pipeline directly — historical training data
must first traverse ``rithmic_degradation`` (plan §1.7.4) so that the model
sees Rithmic-equivalent observations.

Hard rule (plan §1.7.3): both adapters share the exact same downstream code
path. There is exactly one ``compute_features(events)``; it does not know
which adapter produced the events.

This file is the ONLY place in ``v5/feed/`` that may import ``databento``.
CI enforces that no module outside ``v5/feed/`` imports the databento client
library (plan §1.1).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

import databento  # vendor-specific import isolated here per plan §1.1

from v5.feed.canonical_schema import (
    AggressorSide,
    CanonicalMarketEvent,
    EventType,
    Side,
)
from v5.feed.tick_sizes import tick_size_scaled

log = logging.getLogger(__name__)

# Databento DBN flag bits (per databento-dbn spec).
_F_LAST: Final[int] = 0x80           # Last record in a matching event.
_F_TOB: Final[int] = 0x40            # Top-of-book change.
_F_SNAPSHOT: Final[int] = 0x20       # Part of a snapshot rebuild.
_F_MBP: Final[int] = 0x10            # Synthesized from MBP feed.
_F_BAD_TS_RECV: Final[int] = 0x08    # ts_recv flagged unreliable.
_F_MAYBE_BAD_BOOK: Final[int] = 0x04 # Book may be inconsistent.

# Databento int64 sentinel for "undefined" (CLEAR record price, etc).
_INT64_MAX_SENTINEL: Final[int] = 2**63 - 1

# Action -> canonical event type.
_ACTION_MAP: Final[dict[str, EventType | None]] = {
    "A": "ADD",
    "M": "MODIFY",
    "C": "CANCEL",
    "T": "TRADE",
    "R": "SNAPSHOT",   # Book clear / snapshot reset.
    "F": None,         # Fill: redundant with TRADE; skip.
}


def _databento_action(action: object) -> str:
    """Coerce Databento Action enum or string to its single-char code."""
    if isinstance(action, str):
        return action
    # databento_dbn.Action enum has .value attribute that is the 1-char code.
    value = getattr(action, "value", action)
    if isinstance(value, bytes):
        return value.decode("ascii")
    return str(value)


def _databento_side(side: object) -> str:
    """Coerce Databento Side enum or string to its single-char code."""
    if isinstance(side, str):
        return side
    value = getattr(side, "value", side)
    if isinstance(value, bytes):
        return value.decode("ascii")
    return str(value)


def _map_side_non_trade(db_side: str) -> Side:
    if db_side == "A":
        return "ASK"
    if db_side == "B":
        return "BID"
    return "UNKNOWN"


def _map_aggressor_for_trade(db_side: str) -> AggressorSide:
    """Map Databento TRADE side -> canonical aggressor_side.

    Empirically verified against ~6,887 NQ trades (user investigation
    2026-04-30, project_smooth5_b35_pipeline_drift_apr30 memory):
      side='A' on T  ->  aggressor BOUGHT (lifted the offer)
      side='B' on T  ->  aggressor SOLD (hit the bid)
    """
    if db_side == "A":
        return "BUY"
    if db_side == "B":
        return "SELL"
    return "UNKNOWN"


def _flags_to_quality(flags: int) -> tuple[str, ...]:
    out: list[str] = []
    if flags & _F_LAST:
        out.append("F_LAST")
    if flags & _F_SNAPSHOT:
        out.append("SNAPSHOT_REBUILD")
    if flags & _F_BAD_TS_RECV:
        out.append("BAD_TS_RECV")
    if flags & _F_MAYBE_BAD_BOOK:
        out.append("MAYBE_BAD_BOOK")
    return tuple(out)


_NON_TICK_ALIGNED_REPORTED: set[str] = set()


def _convert_record(
    record: Any,
    symbol: str,
    tick_scaled: int,
) -> CanonicalMarketEvent | None:
    """Convert one Databento MBO/MBP record to a CanonicalMarketEvent.

    Returns None for records that have no canonical equivalent (e.g.,
    fill-only 'F' records, instrument-definition msgs, system msgs).
    """
    # Records we don't translate — defs, mappings, errors, system, status.
    type_name = type(record).__name__
    if type_name not in {
        "MBOMsg", "MBP1Msg", "MBP10Msg", "TradeMsg", "BBOMsg", "CMBP1Msg", "CBBOMsg",
    }:
        return None

    db_action = _databento_action(getattr(record, "action", "A"))
    canonical_event_type: EventType | None = _ACTION_MAP.get(db_action)
    if canonical_event_type is None:
        # 'F' fills, or unmapped action.
        return None

    db_side = _databento_side(getattr(record, "side", "N"))
    flags = int(getattr(record, "flags", 0))
    quality = _flags_to_quality(flags)

    # Price conversion.
    raw_price = int(getattr(record, "price", _INT64_MAX_SENTINEL))
    if raw_price == _INT64_MAX_SENTINEL or canonical_event_type == "SNAPSHOT":
        price_ticks = 0
        if canonical_event_type != "SNAPSHOT":
            # Sentinel price on a non-clear record indicates a real undefined.
            # Mark with SNAPSHOT_REBUILD to flag downstream that book state is unsafe.
            quality = tuple(set(quality) | {"SNAPSHOT_REBUILD"})
    else:
        if raw_price % tick_scaled != 0 and symbol not in _NON_TICK_ALIGNED_REPORTED:
            log.warning(
                "Non-tick-aligned price encountered on %s (raw=%d tick_scaled=%d, "
                "record type=%s, action=%s). Further occurrences for this symbol "
                "will be suppressed; investigate symbology / spreads if unexpected.",
                symbol, raw_price, tick_scaled, type_name, db_action,
            )
            _NON_TICK_ALIGNED_REPORTED.add(symbol)
        price_ticks = raw_price // tick_scaled

    # Size: Databento uses uint32; for CLEAR/SNAPSHOT it is 0.
    size_contracts = int(getattr(record, "size", 0))

    # Side / aggressor side.
    aggressor_side: AggressorSide
    canonical_side: Side
    if canonical_event_type == "TRADE":
        aggressor_side = _map_aggressor_for_trade(db_side)
        canonical_side = "UNKNOWN"
    else:
        aggressor_side = "UNKNOWN"
        canonical_side = _map_side_non_trade(db_side)

    # Order id: Databento exposes order_id on MBO records. 0 typically means "no order_id"
    # (CLEAR records, trades without per-order linkage) — preserve 0 as None.
    raw_order_id = int(getattr(record, "order_id", 0))
    order_id: int | None = raw_order_id if raw_order_id != 0 else None

    raw_sequence = int(getattr(record, "sequence", 0))
    sequence_id: int | None = raw_sequence if raw_sequence != 0 else None

    # Trade ID — Databento does not surface a stable per-trade ID on MBOMsg; use
    # sequence for TRADE events when available, else None.
    trade_id: int | None = sequence_id if canonical_event_type == "TRADE" else None

    return CanonicalMarketEvent(
        ts_event_ns=int(record.ts_event),
        ts_recv_ns=int(record.ts_recv),
        source_feed="DATABENTO",
        symbol=symbol,
        event_type=canonical_event_type,
        side=canonical_side,
        price_ticks=price_ticks,
        size_contracts=size_contracts,
        order_id=order_id,
        sequence_id=sequence_id,
        aggressor_side=aggressor_side,
        trade_id=trade_id,
        quality_flags=quality,
    )


class DatabentoAdapter:
    """Databento DBN file / live stream -> CanonicalMarketEvent iterator.

    Plan §1.7.3: this adapter is the ONLY ingestion path for historical
    Databento data. Its output is fed through ``rithmic_degradation`` before
    reaching the feature pipeline during training.
    """

    def __init__(
        self,
        symbol_override: str | None = None,
        instrument_id_to_symbol: dict[int, str] | None = None,
    ) -> None:
        """
        Args:
          symbol_override: If provided, every event from this stream is
            labelled with this symbol. Use for single-symbol DBN files where
            the resolved root is unambiguous (e.g. NQ-only captures).
          instrument_id_to_symbol: Explicit per-instrument-id mapping. Takes
            precedence over symbol_override when present.
        """
        self._symbol_override = symbol_override
        self._instrument_id_to_symbol = instrument_id_to_symbol or {}

    # ---------- file-based replay ----------

    def replay_file(self, path: str | Path) -> Iterator[CanonicalMarketEvent]:
        """Yield canonical events from a .dbn / .dbn.zst file.

        For files with one symbol root and stype_in='parent' / 'continuous',
        this is sufficient. For multi-symbol files, the caller must supply
        ``instrument_id_to_symbol`` on the adapter or rely on the file's
        symbology to resolve names.
        """
        store = databento.DBNStore.from_file(str(path))
        yield from self._stream_from_store(store)

    def bbo_stream_file(self, path: str | Path) -> Iterator[CanonicalMarketEvent]:
        """Yield BBO canonical events from MBP-1 records.

        Each MBP-1 record carries the post-event top-of-book in
        ``levels[0]``. We emit one (or two) BBO canonical events per MBP-1
        record reflecting that top-of-book snapshot. Used by the parity
        validator to compare mid prices across feeds without first running
        the full state engine.
        """
        store = databento.DBNStore.from_file(str(path))
        meta = store.metadata
        default_symbol = self._resolve_default_symbol(meta)
        symbol_map = self._build_symbol_map(store, default_symbol)
        tick_cache: dict[str, int] = {}
        for record in store:
            if type(record).__name__ != "MBP1Msg":
                continue
            instrument_id = int(getattr(record, "instrument_id", 0))
            symbol = symbol_map.get(instrument_id, default_symbol)
            if symbol is None:
                continue
            if symbol not in tick_cache:
                try:
                    tick_cache[symbol] = tick_size_scaled(symbol)
                except KeyError:
                    tick_cache[symbol] = 0
                    continue
            scale = tick_cache[symbol]
            if scale == 0:
                continue
            levels = getattr(record, "levels", None) or []
            if not levels:
                continue
            l0 = levels[0]
            bid_px = int(getattr(l0, "bid_px", _INT64_MAX_SENTINEL))
            ask_px = int(getattr(l0, "ask_px", _INT64_MAX_SENTINEL))
            bid_sz = int(getattr(l0, "bid_sz", 0))
            ask_sz = int(getattr(l0, "ask_sz", 0))
            flags = int(getattr(record, "flags", 0))
            base_quality = _flags_to_quality(flags)
            ts_event = int(getattr(record, "ts_event", 0))
            ts_recv = int(getattr(record, "ts_recv", 0))
            # Yield BID event first, then ASK; F_LAST is set on whichever is
            # actually the last emitted (covered by upstream batch handling).
            if bid_px != _INT64_MAX_SENTINEL:
                yield CanonicalMarketEvent(
                    ts_event_ns=ts_event,
                    ts_recv_ns=ts_recv,
                    source_feed="DATABENTO",
                    symbol=symbol,
                    event_type="BBO",
                    side="BID",
                    price_ticks=bid_px // scale,
                    size_contracts=bid_sz,
                    order_id=None,
                    sequence_id=int(getattr(record, "sequence", 0)) or None,
                    aggressor_side="UNKNOWN",
                    trade_id=None,
                    quality_flags=base_quality,
                )
            if ask_px != _INT64_MAX_SENTINEL:
                yield CanonicalMarketEvent(
                    ts_event_ns=ts_event,
                    ts_recv_ns=ts_recv,
                    source_feed="DATABENTO",
                    symbol=symbol,
                    event_type="BBO",
                    side="ASK",
                    price_ticks=ask_px // scale,
                    size_contracts=ask_sz,
                    order_id=None,
                    sequence_id=int(getattr(record, "sequence", 0)) or None,
                    aggressor_side="UNKNOWN",
                    trade_id=None,
                    quality_flags=base_quality,
                )

    def _stream_from_store(self, store: Any) -> Iterator[CanonicalMarketEvent]:
        meta = store.metadata
        default_symbol = self._resolve_default_symbol(meta)
        symbol_map = self._build_symbol_map(store, default_symbol)

        # Pre-resolve tick scales per symbol root (cache).
        tick_cache: dict[str, int] = {}

        for record in store:
            instrument_id = int(getattr(record, "instrument_id", 0))
            symbol = symbol_map.get(instrument_id, default_symbol)
            if symbol is None:
                continue  # unknown instrument; skip.
            if symbol not in tick_cache:
                try:
                    tick_cache[symbol] = tick_size_scaled(symbol)
                except KeyError:
                    log.warning("No tick size for symbol %r; skipping record stream", symbol)
                    tick_cache[symbol] = 0
                    continue
            scale = tick_cache[symbol]
            if scale == 0:
                continue
            event = _convert_record(record, symbol, scale)
            if event is not None:
                yield event

    # ---------- helpers ----------

    def _resolve_default_symbol(self, meta: Any) -> str | None:
        if self._symbol_override is not None:
            return self._symbol_override
        symbols = list(getattr(meta, "symbols", []) or [])
        if len(symbols) == 1:
            return str(symbols[0])
        return None

    def _build_symbol_map(self, store: Any, default_symbol: str | None) -> dict[int, str]:
        """Build instrument_id -> symbol_root mapping using:
        1) caller-supplied explicit map (highest priority)
        2) DBN file's symbology_map (if available; for parent/continuous stype)
        3) the single resolved symbol from metadata (last resort)
        """
        if self._instrument_id_to_symbol:
            return dict(self._instrument_id_to_symbol)
        out: dict[int, str] = {}
        try:
            # databento DBNStore exposes symbology_map() that returns
            # {instrument_id: [list of (date, symbol) mappings]}. For our
            # single-day / single-symbol use-cases we collapse to the most
            # recent symbol.
            symap = store.symbology_map
            if callable(symap):
                resolved = symap()
            else:
                resolved = symap
            for inst_id, entries in (resolved or {}).items():
                if isinstance(entries, str):
                    out[int(inst_id)] = entries
                elif isinstance(entries, list) and entries:
                    last = entries[-1]
                    if isinstance(last, tuple) and len(last) >= 2:
                        out[int(inst_id)] = str(last[1])
                    elif isinstance(last, str):
                        out[int(inst_id)] = last
        except Exception as exc:
            log.debug("symbology_map() unavailable: %s", exc)

        if not out and default_symbol is not None:
            # Fall back to "every instrument_id resolves to the default symbol"
            # — appropriate for single-symbol files.
            out = {}  # caller will use default_symbol when key missing.
        return out


__all__ = ["DatabentoAdapter"]
