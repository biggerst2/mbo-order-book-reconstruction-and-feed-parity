"""V5 parser — protobuf dispatch table.

Dispatches a (template_id, payload_bytes) pair to the right vendored *_pb2
message class and normalizes the result into a `V5IRMsg` intermediate
representation. Unknown template_ids never get silently dropped — they
yield a `TelemetryRecord` so the daemon layer can log+alert (per V4 issue
#6, spec v2.1 §2 / Cross-ref table).

This module is PURE FUNCTIONAL: no I/O, no wall-clock, no module-level
state mutation. It can be called from any thread / process.

Spec references:
    §2  Component decomposition (parser duties)
    §11 Time synchronization — canonical timeline = matching-engine ts
    Caveats: tid 161 has no source_*/ssboe (boundary marker only)
"""
from __future__ import annotations

import os
import importlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Vendored protobuf modules — same path used by the capture daemon
# ---------------------------------------------------------------------------
_PROTO_DIR = Path(os.environ.get("RITHMIC_PROTO_DIR", "vendor_proto"))
if str(_PROTO_DIR) not in sys.path:
    sys.path.insert(0, str(_PROTO_DIR))


def _load(module_name: str, class_name: str) -> Any:
    """Lazy import a pb2 module + return the proto class.

    Errors are surfaced at *dispatch-table build time*, not at module-import,
    so a missing vendored pb2 fails loud-and-early instead of silently at
    first message decode.
    """
    mod = importlib.import_module(module_name)
    return getattr(mod, class_name)


# Template-id → (proto_class, semantic_name). All entries verified against
# layer0_count_templates.py TID_MAP (canonical) and v5_template_schema_verify.py.
#
# The dispatch table is the SINGLE source of truth for "which tids V5 knows
# how to parse". Anything not in this table → TelemetryRecord(UNKNOWN_TID).
TEMPLATE_DISPATCH: dict[int, tuple[Any, str]] = {
    # --- Subscription responses (100-block) ---
    100: (_load("request_market_data_update_pb2", "RequestMarketDataUpdate"),
          "RequestMarketDataUpdate"),
    101: (_load("response_market_data_update_pb2", "ResponseMarketDataUpdate"),
          "ResponseMarketDataUpdate"),
    113: (_load("response_get_instrument_by_underlying_pb2",
                "ResponseGetInstrumentByUnderlying"),
          "ResponseGetInstrumentByUnderlying"),
    114: (_load("response_get_instrument_by_underlying_keys_pb2",
                "ResponseGetInstrumentByUnderlyingKeys"),
          "ResponseGetInstrumentByUnderlyingKeys"),
    115: (_load("request_depth_by_order_snapshot_pb2",
                "RequestDepthByOrderSnapshot"),
          "RequestDepthByOrderSnapshot"),
    116: (_load("response_depth_by_order_snapshot_pb2",
                "ResponseDepthByOrderSnapshot"),
          "ResponseDepthByOrderSnapshot"),
    117: (_load("request_depth_by_order_updates_pb2",
                "RequestDepthByOrderUpdates"),
          "RequestDepthByOrderUpdates"),
    118: (_load("response_depth_by_order_updates_pb2",
                "ResponseDepthByOrderUpdates"),
          "ResponseDepthByOrderUpdates"),
    119: (_load("response_get_volume_at_price_pb2",
                "ResponseGetVolumeAtPrice"),
          "ResponseGetVolumeAtPrice"),
    121: (_load("response_give_tick_size_type_table_pb2",
                "ResponseGiveTickSizeTypeTable"),
          "ResponseGiveTickSizeTypeTable"),
    # --- Live MD feed (150-block) ---
    150: (_load("last_trade_pb2", "LastTrade"),            "LastTrade"),
    151: (_load("best_bid_offer_pb2", "BestBidOffer"),     "BestBidOffer"),
    152: (_load("trade_statistics_pb2", "TradeStatistics"),
          "TradeStatistics"),
    153: (_load("quote_statistics_pb2", "QuoteStatistics"),
          "QuoteStatistics"),
    154: (_load("indicator_prices_pb2", "IndicatorPrices"),
          "IndicatorPrices"),
    155: (_load("end_of_day_prices_pb2", "EndOfDayPrices"),
          "EndOfDayPrices"),
    156: (_load("order_book_pb2", "OrderBook"),            "OrderBook"),
    157: (_load("market_mode_pb2", "MarketMode"),          "MarketMode"),
    158: (_load("open_interest_pb2", "OpenInterest"),      "OpenInterest"),
    159: (_load("front_month_contract_update_pb2",
                "FrontMonthContractUpdate"),
          "FrontMonthContractUpdate"),
    160: (_load("depth_by_order_pb2", "DepthByOrder"),     "DepthByOrder"),
    161: (_load("depth_by_order_end_event_pb2", "DepthByOrderEndEvent"),
          "DepthByOrderEndEvent"),
    162: (_load("symbol_margin_rate_pb2", "SymbolMarginRate"),
          "SymbolMarginRate"),
    163: (_load("order_price_limits_pb2", "OrderPriceLimits"),
          "OrderPriceLimits"),
}


# ---------------------------------------------------------------------------
# Normalized intermediate representation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class V5IRMsg:
    """Normalized parser output. Pure data, no methods.

    All timestamps are int64 nanoseconds since UTC epoch.

    ts_event_ns:
        Matching-engine timestamp when available. Prefer source_ssboe/usecs/
        nsecs over ssboe/usecs (the latter are gateway recv stamps).
        For templates with NO timestamp fields (e.g. tid 161), this falls
        back to recv_ns so downstream sequencers can still order by time.

    ts_recv_ns:
        Capture-time recv stamp from the daemon's RMB0 record header.
        Never None.

    raw:
        The parsed protobuf message object. Carried by reference so the
        translator can pull repeated-fields per-element without re-parsing.

    template_id:
        The wire tid (e.g. 160, 156, 150). NOT the proto-field tag (154467).
    """
    template_id: int
    template_name: str
    ts_event_ns: int
    ts_recv_ns: int
    symbol: str
    exchange: str
    raw: Any = field(repr=False)


@dataclass(frozen=True)
class TelemetryRecord:
    """Emitted on UNKNOWN tid (spec V4-issue-#6 fix).

    The daemon layer is expected to log these and rate-limit identical-tid
    spam. Never silently dropped.
    """
    kind: str          # "UNKNOWN_TID" | "PARSE_ERROR"
    template_id: int
    ts_recv_ns: int
    detail: str
    payload_head: bytes  # first 32 bytes for forensic diff


def _compute_ts_event_ns(msg: Any, fallback_recv_ns: int) -> int:
    """Compute int64 ns event timestamp from a parsed proto message.

    Field priority (per spec §11):
        1. source_ssboe + source_nsecs   (true matching-engine time, ns precision)
        2. source_ssboe + source_usecs   (matching-engine time, µs precision)
        3. ssboe + usecs                 (gateway recv stamp; lower authority)
        4. fallback_recv_ns              (capture recv stamp; last resort)

    NOTE per spec §16: source_nsecs is sub-second ns within source_ssboe,
    NOT additive to source_usecs (they're mutually exclusive paths from
    Rithmic — verified by inspecting depth_by_order.proto field comments).
    """
    # Read fields defensively: some templates lack the source_* fields
    # (e.g. tid 156 has ssboe/usecs but no source_*; tid 161 has neither).
    def _get_int(name: str) -> Optional[int]:
        if not hasattr(msg, name):
            return None
        # Proto-3 numeric scalars default to 0 when unset. We treat 0 as
        # "absent" for ssboe (1970-01-01 00:00:00 is never a real tick ts).
        v = getattr(msg, name)
        try:
            iv = int(v)
        except (TypeError, ValueError):
            return None
        return iv if iv != 0 else None

    src_ssboe = _get_int("source_ssboe")
    src_nsecs = _get_int("source_nsecs")
    src_usecs = _get_int("source_usecs")

    if src_ssboe is not None:
        if src_nsecs is not None:
            return src_ssboe * 1_000_000_000 + src_nsecs
        if src_usecs is not None:
            return src_ssboe * 1_000_000_000 + src_usecs * 1_000
        return src_ssboe * 1_000_000_000

    ssboe = _get_int("ssboe")
    usecs = _get_int("usecs")
    if ssboe is not None:
        if usecs is not None:
            return ssboe * 1_000_000_000 + usecs * 1_000
        return ssboe * 1_000_000_000

    return fallback_recv_ns


def _extract_symbol(msg: Any) -> str:
    """Get the symbol string from a parsed proto, handling repeated case.

    tid 161 (DepthByOrderEndEvent) declares `repeated string symbol`;
    everything else uses `optional string symbol`. We tolerate both.
    """
    if not hasattr(msg, "symbol"):
        return ""
    v = msg.symbol
    if isinstance(v, str):
        return v
    # repeated string — take first if present
    try:
        return str(v[0]) if len(v) > 0 else ""
    except (TypeError, IndexError):
        return ""


def _extract_exchange(msg: Any) -> str:
    if not hasattr(msg, "exchange"):
        return ""
    v = msg.exchange
    if isinstance(v, str):
        return v
    try:
        return str(v[0]) if len(v) > 0 else ""
    except (TypeError, IndexError):
        return ""


def dispatch_payload(
    template_id: int,
    payload: bytes,
    recv_ns: int,
) -> V5IRMsg | TelemetryRecord:
    """Parse a single RMB0 payload into V5IRMsg, or telemetry on miss/fail.

    Pure functional — no logging, no I/O. Caller (daemon) decides what to
    do with returned TelemetryRecord (log, count, alert, ...).
    """
    entry = TEMPLATE_DISPATCH.get(template_id)
    if entry is None:
        return TelemetryRecord(
            kind="UNKNOWN_TID",
            template_id=template_id,
            ts_recv_ns=recv_ns,
            detail=f"tid {template_id} not in V5 dispatch table",
            payload_head=bytes(payload[:32]),
        )
    proto_cls, name = entry
    msg = proto_cls()
    try:
        msg.ParseFromString(payload)
    except Exception as e:  # noqa: BLE001 — protobuf raises generic Decode error types
        return TelemetryRecord(
            kind="PARSE_ERROR",
            template_id=template_id,
            ts_recv_ns=recv_ns,
            detail=f"{type(e).__name__}: {e}",
            payload_head=bytes(payload[:32]),
        )
    return V5IRMsg(
        template_id=template_id,
        template_name=name,
        ts_event_ns=_compute_ts_event_ns(msg, recv_ns),
        ts_recv_ns=recv_ns,
        symbol=_extract_symbol(msg),
        exchange=_extract_exchange(msg),
        raw=msg,
    )
