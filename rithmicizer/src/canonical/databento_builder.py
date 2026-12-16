"""Databento → canonical v4 builder.

Consumes raw MBO records (as loaded by ``load_databento_mbo_file``) and emits
one canonical row per T/F execution, carrying both fill-level and cluster-
level book snapshots plus book-validity and sweep aggregates.

Cluster semantics: a Databento exchange event for a given instrument is the
sequence of records ending in the first one that has ``F_LAST`` set. All T/F
executions in that sequence share a single ``event_cluster_id`` and a common
``cluster_pre_bid``/``cluster_pre_ask`` snapshot taken just before the first
record of the cluster.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Iterator

import databento as db
import pandas as pd
from pandas import DatetimeTZDtype

from .book_builder import OrderBookState
from .schema import (
    AGGRESSOR_QUALITY_INFERRED,
    AGGRESSOR_QUALITY_NATIVE,
    AGGRESSOR_QUALITY_UNKNOWN,
    BOOK_INVALID_CROSSED,
    BOOK_INVALID_EMPTY_SIDE,
    BOOK_INVALID_MAYBE_BAD_BOOK,
    CANONICAL_V4_COLUMNS,
    SWEEP_LEVELS_THRESHOLD,
    mid_or_nan,
    spread_or_nan,
)


# Databento MBO flag bits (per Databento GLBX.MDP3 spec)
F_LAST = 0x80
F_TOB = 0x40
F_SNAPSHOT = 0x20
F_MBP = 0x10
F_BAD_TS_RECV = 0x08
F_MAYBE_BAD_BOOK = 0x04
F_PUBLISHER_SPECIFIC = 0x02


TICK_SIZE_DEFAULT = 0.25


# ---- record normalisation ----------------------------------------------


def _normalize_dbn_replay_price(raw_price: int | float) -> float:
    # Databento encodes fixed-point price as int scaled by 1e9.
    return float(raw_price) / 1_000_000_000.0


def _native_aggressor(action: str, side: str) -> tuple[int, str]:
    """Map DBN action+side to (aggressor_side, quality).

    For T records the Databento ``side`` is the aggressor side.
    For F records Databento's semantics treat ``side`` as the *resting* order's
    side, so the aggressor is the opposite.
    """
    if action == "T":
        if side == "B":
            return 1, AGGRESSOR_QUALITY_NATIVE
        if side == "A":
            return -1, AGGRESSOR_QUALITY_NATIVE
        return 0, AGGRESSOR_QUALITY_UNKNOWN
    if action == "F":
        if side == "B":
            return -1, AGGRESSOR_QUALITY_NATIVE
        if side == "A":
            return 1, AGGRESSOR_QUALITY_NATIVE
        return 0, AGGRESSOR_QUALITY_UNKNOWN
    return 0, AGGRESSOR_QUALITY_UNKNOWN


def _quote_rule_side(trade_price: float, bid: float, ask: float, last_price: float | None, last_side: int) -> tuple[int, str]:
    if ask > 0 and trade_price >= ask:
        return 1, AGGRESSOR_QUALITY_INFERRED
    if bid > 0 and trade_price <= bid:
        return -1, AGGRESSOR_QUALITY_INFERRED
    if last_price is not None:
        if trade_price > last_price:
            return 1, AGGRESSOR_QUALITY_INFERRED
        if trade_price < last_price:
            return -1, AGGRESSOR_QUALITY_INFERRED
    if last_side != 0:
        return last_side, AGGRESSOR_QUALITY_INFERRED
    return 0, AGGRESSOR_QUALITY_UNKNOWN


# ---- cluster state -----------------------------------------------------


class _ClusterState:
    """One F_LAST-bounded exchange event for a single instrument."""

    __slots__ = (
        "cluster_id", "pre_bid", "pre_ask",
        "exec_count", "total_size", "notional",
        "price_start", "price_end", "min_price", "max_price",
        "first_record_seen",
    )

    def __init__(self, cluster_id: int) -> None:
        self.cluster_id: int = cluster_id
        self.pre_bid: float = 0.0
        self.pre_ask: float = 0.0
        self.exec_count: int = 0
        self.total_size: float = 0.0
        self.notional: float = 0.0
        self.price_start: float = 0.0
        self.price_end: float = 0.0
        self.min_price: float = math.inf
        self.max_price: float = -math.inf
        self.first_record_seen: bool = False

    def observe_pre(self, book: OrderBookState) -> None:
        if self.first_record_seen:
            return
        self.pre_bid = book.best_bid()
        self.pre_ask = book.best_ask()
        self.first_record_seen = True

    def record_execution(self, price: float, size: float) -> None:
        self.exec_count += 1
        self.total_size += size
        self.notional += price * size
        if self.exec_count == 1:
            self.price_start = price
        self.price_end = price
        if price < self.min_price:
            self.min_price = price
        if price > self.max_price:
            self.max_price = price

    def vwap(self) -> float:
        if self.total_size <= 0:
            return math.nan
        return self.notional / self.total_size


# ---- main builder ------------------------------------------------------


def build_canonical_from_records(
    records: Iterable[dict],
    *,
    instrument_key: str | None = None,
    start_ts_ns: int | None = None,
    end_ts_ns: int | None = None,
    tick_size: float = TICK_SIZE_DEFAULT,
    default_instrument_id: int = 0,
) -> pd.DataFrame:
    """Core v4 builder. Consumes a sequence of dict-like records with keys:

    ``ts_event`` (ns int or Timestamp), ``ts_recv`` (ns int or Timestamp),
    ``action``, ``side``, ``price`` (float), ``size``, ``order_id``,
    ``flags`` (int), ``instrument_id`` (int, optional), ``sequence`` (int, optional).

    The result is a DataFrame with all ``CANONICAL_V4_COLUMNS``.
    """
    books: dict[int, OrderBookState] = {}
    clusters: dict[int, _ClusterState] = {}
    stable_bid: dict[int, float] = {}
    stable_ask: dict[int, float] = {}
    last_cluster_id: dict[int, int] = {}
    cluster_id_counter = 0
    last_price: float | None = None
    last_aggressor: int = 0

    emitted: list[list] = []
    emitted_in_cluster: list[list[list]] = []  # per-cluster buffers (same inst)
    active_cluster_inst: dict[int, list[list]] = {}

    for rec in records:
        action = _to_str(rec["action"])
        side = _to_str(rec["side"])
        price = float(rec.get("price", 0.0) or 0.0)
        size = float(rec.get("size", 0.0) or 0.0)
        order_id = int(rec.get("order_id", 0) or 0)
        flags = int(rec.get("flags", 0) or 0)
        instrument_id = int(rec.get("instrument_id", default_instrument_id) or default_instrument_id)
        source_seq = int(rec.get("sequence", 0) or 0)
        ts_event_ns = _as_ns(rec["ts_event"])
        ts_recv_ns = _as_ns(rec["ts_recv"])

        if start_ts_ns is not None and ts_event_ns < start_ts_ns:
            # Still feed book updates so state is warm when window starts.
            _apply_non_execution(books, clusters, instrument_id, action, side, price, size, order_id, flags, cluster_id_counter)
            continue
        if end_ts_ns is not None and ts_event_ns >= end_ts_ns:
            break

        book = books.setdefault(instrument_id, OrderBookState())

        if flags & F_MAYBE_BAD_BOOK:
            book.mark_invalid(BOOK_INVALID_MAYBE_BAD_BOOK)

        if action == "R":
            book.reset()
            # Close any open cluster on reset — it never completed.
            clusters.pop(instrument_id, None)
            active_cluster_inst.pop(instrument_id, None)
            # Do not update stable here; reset is not a "stable state".
            continue

        # Get-or-create current cluster and snapshot pre-BBO if brand new.
        cluster = clusters.get(instrument_id)
        if cluster is None:
            cluster_id_counter += 1
            cluster = _ClusterState(cluster_id_counter)
            clusters[instrument_id] = cluster
            active_cluster_inst[instrument_id] = []
        cluster.observe_pre(book)

        # Snapshot fill-level BBO *before* applying book changes from this rec.
        pre_bid = book.best_bid()
        pre_ask = book.best_ask()

        if action in {"T", "F"} and price > 0 and size > 0:
            agg, quality = _native_aggressor(action, side)
            if agg == 0:
                agg, quality = _quote_rule_side(price, pre_bid, pre_ask, last_price, last_aggressor)

            # Book update for F: decrement resting-order size at the real trade
            # price. T records do not themselves change book state in DBN MBO.
            if action == "F":
                book.apply_fill(order_id, price, size)

            # Validity probing: empty/crossed side means the book can't price a
            # mid right now. This does NOT flip book_valid permanently; it's a
            # per-row signal that spread features should ignore this row.
            row_valid = book.book_valid
            row_reason = book.invalid_reason
            if row_valid:
                if pre_bid <= 0 or pre_ask <= 0:
                    row_valid = False
                    row_reason = BOOK_INVALID_EMPTY_SIDE
                elif pre_bid >= pre_ask:
                    row_valid = False
                    row_reason = BOOK_INVALID_CROSSED

            cluster.record_execution(price, size)

            post_bid = book.best_bid()
            post_ask = book.best_ask()

            row = [
                ts_event_ns, ts_recv_ns,
                instrument_id, instrument_key or "",
                f"{instrument_id}:{cluster.cluster_id}", source_seq,
                action, side,
                agg, quality,
                price, size,
                pre_bid, pre_ask,
                mid_or_nan(pre_bid, pre_ask), spread_or_nan(pre_bid, pre_ask),
                post_bid, post_ask,
                mid_or_nan(post_bid, post_ask), spread_or_nan(post_bid, post_ask),
                cluster.pre_bid, cluster.pre_ask,
                mid_or_nan(cluster.pre_bid, cluster.pre_ask),
                stable_bid.get(instrument_id, 0.0),
                stable_ask.get(instrument_id, 0.0),
                mid_or_nan(stable_bid.get(instrument_id, 0.0), stable_ask.get(instrument_id, 0.0)),
                row_valid, "" if row_valid else row_reason,
                False,          # is_last_in_event — will be patched on F_LAST
                cluster.cluster_id,
                0, 0.0, math.nan,  # cluster aggregates — patched on finalize
                0, 0.0, 0.0, False, 0,  # sweep fields — patched on finalize
            ]
            active_cluster_inst[instrument_id].append(row)
            emitted.append(row)
            last_price = price
            last_aggressor = agg

        elif action == "A":
            book.add(order_id, side, price, size)
        elif action == "C":
            book.cancel(order_id, size if size > 0 else None)
        elif action == "M":
            book.modify(order_id, side, price, size)

        # Finalise cluster on F_LAST.
        if flags & F_LAST:
            _finalise_cluster(
                cluster,
                active_cluster_inst.get(instrument_id, []),
                tick_size=tick_size,
            )
            # Propagate stable BBO to the *next* cluster's snapshot for this
            # instrument. Post-cluster post_bid/post_ask of the last record is
            # the quiet-state quote.
            last_buffer = active_cluster_inst.get(instrument_id, [])
            if last_buffer:
                last_row = last_buffer[-1]
                stable_bid[instrument_id] = last_row[16]  # post_bid
                stable_ask[instrument_id] = last_row[17]  # post_ask
            last_cluster_id[instrument_id] = cluster.cluster_id
            clusters.pop(instrument_id, None)
            active_cluster_inst[instrument_id] = []

    if not emitted:
        return pd.DataFrame(columns=list(CANONICAL_V4_COLUMNS))

    df = pd.DataFrame(emitted, columns=list(CANONICAL_V4_COLUMNS))
    # Sort by (event_ts, seq) to be safe.
    df = df.sort_values([
        "event_ts_ns", "source_seq", "recv_ts_ns"
    ], kind="mergesort").reset_index(drop=True)
    return df


def _apply_non_execution(
    books: dict[int, OrderBookState],
    clusters: dict[int, _ClusterState],
    instrument_id: int,
    action: str,
    side: str,
    price: float,
    size: float,
    order_id: int,
    flags: int,
    cluster_id_counter: int,
) -> None:
    # Warm-up path: still process book mutations but emit nothing. Used for
    # records before the requested start_ts_ns so the book is populated when
    # the window opens.
    book = books.setdefault(instrument_id, OrderBookState())
    if flags & F_MAYBE_BAD_BOOK:
        book.mark_invalid(BOOK_INVALID_MAYBE_BAD_BOOK)
    if action == "R":
        book.reset()
        return
    if action == "A":
        book.add(order_id, side, price, size)
    elif action == "C":
        book.cancel(order_id, size if size > 0 else None)
    elif action == "M":
        book.modify(order_id, side, price, size)
    elif action == "F":
        book.apply_fill(order_id, price, size)


def _finalise_cluster(
    cluster: _ClusterState,
    buffer_rows: list[list],
    *,
    tick_size: float,
) -> None:
    """Patch per-row cluster aggregates onto every row in the buffer."""
    if cluster.exec_count == 0 or not buffer_rows:
        return
    vwap = cluster.vwap()
    if math.isfinite(cluster.min_price) and math.isfinite(cluster.max_price):
        levels_crossed = int(round((cluster.max_price - cluster.min_price) / tick_size)) + 1
    else:
        levels_crossed = 0
    is_sweep = levels_crossed >= SWEEP_LEVELS_THRESHOLD
    sweep_levels = levels_crossed if is_sweep else 0

    last_idx = len(buffer_rows) - 1
    for i, row in enumerate(buffer_rows):
        row[28] = i == last_idx  # is_last_in_event
        row[30] = cluster.exec_count      # event_cluster_size
        row[31] = cluster.total_size      # cluster_total_size
        row[32] = vwap                    # cluster_vwap
        row[33] = levels_crossed
        row[34] = cluster.price_start
        row[35] = cluster.price_end
        row[36] = is_sweep
        row[37] = sweep_levels


def _as_ns(value) -> int:
    if isinstance(value, pd.Timestamp):
        return int(value.value)
    if isinstance(value, int):
        return value
    # Fall back: coerce via pandas.
    return int(pd.Timestamp(value, tz="UTC").value)


def _to_str(value) -> str:
    if isinstance(value, str):
        return value
    return str(value)


# ---- public loader-from-DBN path ---------------------------------------


def build_canonical_from_dbn(
    input_path: str | Path,
    symbol: str,
    start_ts: str | None = None,
    end_ts: str | None = None,
    tick_size: float = TICK_SIZE_DEFAULT,
) -> pd.DataFrame:
    """Read a DBN file, filter to ``symbol`` and the window, emit canonical v4."""
    start_ns = int(pd.Timestamp(start_ts, tz="UTC").value) if start_ts else None
    end_ns = int(pd.Timestamp(end_ts, tz="UTC").value) if end_ts else None

    def _iter() -> Iterator[dict]:
        store = db.DBNStore.from_file(str(input_path))
        df = store.to_df()
        # Databento `to_df` puts ts_recv on the index; restore as a column.
        if df.index.name == "ts_recv":
            df = df.reset_index()
        if "symbol" in df.columns:
            df = df[df["symbol"] == symbol]
        if df.empty:
            return
        for col in ("ts_recv", "ts_event"):
            if not isinstance(df[col].dtype, DatetimeTZDtype):
                df[col] = pd.to_datetime(df[col], utc=True)
        df = df.sort_values("ts_recv", kind="mergesort").reset_index(drop=True)
        for col in ("action", "side"):
            df[col] = df[col].astype(str)
        df["price"] = pd.to_numeric(df["price"], errors="coerce").astype("float64")
        df["size"] = pd.to_numeric(df["size"], errors="coerce").fillna(0.0).astype("float64")
        df["order_id"] = pd.to_numeric(df["order_id"], errors="coerce").fillna(0).astype("uint64")
        if "flags" in df.columns:
            df["flags"] = pd.to_numeric(df["flags"], errors="coerce").fillna(0).astype("int64")
        else:
            df["flags"] = 0
        if "instrument_id" not in df.columns:
            df["instrument_id"] = 0
        if "sequence" not in df.columns:
            df["sequence"] = 0

        for record in df.to_dict("records"):
            yield record

    return build_canonical_from_records(
        _iter(),
        instrument_key=symbol,
        start_ts_ns=start_ns,
        end_ts_ns=end_ns,
        tick_size=tick_size,
    )


# Convenience: accept an already-decoded trade/action DataFrame (for tests).
def build_canonical_from_action_frame(
    frame: pd.DataFrame,
    *,
    instrument_key: str | None = None,
    tick_size: float = TICK_SIZE_DEFAULT,
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=list(CANONICAL_V4_COLUMNS))
    df = frame.copy()
    for col in ("ts_recv", "ts_event"):
        if not isinstance(df[col].dtype, DatetimeTZDtype):
            df[col] = pd.to_datetime(df[col], utc=True)
    df = df.sort_values(["ts_recv", "ts_event"], kind="mergesort").reset_index(drop=True)
    for col in ("action", "side"):
        df[col] = df[col].astype(str)
    if "flags" not in df.columns:
        df["flags"] = 0
    if "instrument_id" not in df.columns:
        df["instrument_id"] = 0
    if "sequence" not in df.columns:
        df["sequence"] = 0
    return build_canonical_from_records(
        df.to_dict("records"),
        instrument_key=instrument_key,
        tick_size=tick_size,
    )
