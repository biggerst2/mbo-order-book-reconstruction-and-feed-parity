"""Canonical v4 event schema.

One row per raw execution (T or F in Databento terms; print in Rithmic terms).
Both adapters must emit every column below with matching semantics.

Column groups:
  * identity   — which event and where in the publish stream
  * aggressor  — buy/sell aggressor with a quality flag
  * fill-BBO   — book state at the record itself
  * cluster-BBO — book state at the start of the F_LAST-bounded exchange event
  * stable-BBO — last book state after the previous cluster finalised
  * book-validity — whether the book can be trusted for spread/depth features
  * sweep       — aggregate across the cluster
"""

from __future__ import annotations

import math

# ---- column names -------------------------------------------------------

# identity / ordering
COL_EVENT_TS_NS = "event_ts_ns"
COL_RECV_TS_NS = "recv_ts_ns"
COL_INSTRUMENT_ID = "instrument_id"
COL_INSTRUMENT_KEY = "instrument_key"
COL_SOURCE_EVENT_ID = "source_event_id"
COL_SOURCE_SEQ = "source_seq"
COL_ACTION = "action"              # T or F
COL_RAW_SIDE = "raw_side"          # vendor-native side as string (B/A/N for DBN)

# aggressor
COL_AGGRESSOR_SIDE = "aggressor_side"              # +1 buy, -1 sell, 0 unknown
COL_AGGRESSOR_SIDE_QUALITY = "aggressor_side_quality"  # "native" | "inferred" | "unknown"

# trade
COL_TRADE_PRICE = "trade_price"
COL_TRADE_SIZE = "trade_size"

# BBO at this record (fill-level)
COL_PRE_BID = "pre_bid"
COL_PRE_ASK = "pre_ask"
COL_PRE_MID = "pre_mid"
COL_PRE_SPREAD = "pre_spread"
COL_POST_BID = "post_bid"
COL_POST_ASK = "post_ask"
COL_POST_MID = "post_mid"
COL_POST_SPREAD = "post_spread"

# BBO at cluster start (pre-event)
COL_CLUSTER_PRE_BID = "cluster_pre_bid"
COL_CLUSTER_PRE_ASK = "cluster_pre_ask"
COL_CLUSTER_PRE_MID = "cluster_pre_mid"

# BBO of the previous cluster's last record (the "stable" mid between events)
COL_STABLE_BID = "stable_bid"
COL_STABLE_ASK = "stable_ask"
COL_STABLE_MID = "stable_mid"

# book validity
COL_BOOK_VALID = "book_valid"
COL_BOOK_INVALID_REASON = "book_invalid_reason"

# cluster membership / aggregates
COL_IS_LAST_IN_EVENT = "is_last_in_event"
COL_EVENT_CLUSTER_ID = "event_cluster_id"
COL_EVENT_CLUSTER_SIZE = "event_cluster_size"   # count of executions in cluster
COL_CLUSTER_TOTAL_SIZE = "cluster_total_size"   # sum of trade_size in cluster
COL_CLUSTER_VWAP = "cluster_vwap"

# sweep / path
COL_LEVELS_CROSSED = "levels_crossed"
COL_PRICE_START = "price_start"
COL_PRICE_END = "price_end"
COL_IS_SWEEP = "is_sweep"
COL_SWEEP_LEVELS = "sweep_levels"


CANONICAL_V4_COLUMNS: tuple[str, ...] = (
    COL_EVENT_TS_NS, COL_RECV_TS_NS,
    COL_INSTRUMENT_ID, COL_INSTRUMENT_KEY,
    COL_SOURCE_EVENT_ID, COL_SOURCE_SEQ,
    COL_ACTION, COL_RAW_SIDE,
    COL_AGGRESSOR_SIDE, COL_AGGRESSOR_SIDE_QUALITY,
    COL_TRADE_PRICE, COL_TRADE_SIZE,
    COL_PRE_BID, COL_PRE_ASK, COL_PRE_MID, COL_PRE_SPREAD,
    COL_POST_BID, COL_POST_ASK, COL_POST_MID, COL_POST_SPREAD,
    COL_CLUSTER_PRE_BID, COL_CLUSTER_PRE_ASK, COL_CLUSTER_PRE_MID,
    COL_STABLE_BID, COL_STABLE_ASK, COL_STABLE_MID,
    COL_BOOK_VALID, COL_BOOK_INVALID_REASON,
    COL_IS_LAST_IN_EVENT, COL_EVENT_CLUSTER_ID,
    COL_EVENT_CLUSTER_SIZE, COL_CLUSTER_TOTAL_SIZE, COL_CLUSTER_VWAP,
    COL_LEVELS_CROSSED, COL_PRICE_START, COL_PRICE_END,
    COL_IS_SWEEP, COL_SWEEP_LEVELS,
)


# quality-flag constants
AGGRESSOR_QUALITY_NATIVE = "native"      # vendor said side B/A and we trust it
AGGRESSOR_QUALITY_INFERRED = "inferred"  # we derived from quote/tick rule
AGGRESSOR_QUALITY_UNKNOWN = "unknown"


# book_invalid_reason tags (empty string = book_valid=True)
BOOK_INVALID_MAYBE_BAD_BOOK = "maybe_bad_book"
BOOK_INVALID_EMPTY_SIDE = "empty_side"
BOOK_INVALID_CROSSED = "crossed"


SWEEP_LEVELS_THRESHOLD = 2


def mid_or_nan(bid: float, ask: float) -> float:
    if bid is None or ask is None:
        return math.nan
    if bid <= 0 or ask <= 0:
        return math.nan
    return (bid + ask) / 2.0


def spread_or_nan(bid: float, ask: float) -> float:
    if bid is None or ask is None:
        return math.nan
    if bid <= 0 or ask <= 0:
        return math.nan
    return ask - bid
