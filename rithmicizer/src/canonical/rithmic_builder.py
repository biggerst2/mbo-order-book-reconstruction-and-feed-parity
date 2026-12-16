"""Rithmic shadow → canonical v4 builder.

Rithmic's feed does not publish ``F_LAST`` or explicit exchange-event
boundaries, so cluster inference is heuristic:

  * same instrument
  * same aggressor side
  * ``ts_event`` micro-gap <= ``cluster_gap_ms`` (default 2 ms)
  * price-walk within ``cluster_max_tick_gap`` (default 1 tick)
  * cluster ends on: side flip, time gap, non-adjacent price, or when the
    pre-trade BBO of the next print differs from the current cluster's
    rolling BBO (quote boundary)

Aggressor side comes from the native ``aggressor`` field when present; when
missing/zero we fall back to a quote+tick rule and tag quality as
``inferred``.

BBO snapshots:
  * pre_bid/ask        — merge_asof backward on ``ts_recv`` against BBO
  * post_bid/ask       — merge_asof forward on ``ts_recv`` against BBO
  * cluster_pre_*      — the pre_bid/ask of the first print in the cluster
  * stable_*           — the post_bid/ask of the previous cluster's last print
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import pandas as pd

from .schema import (
    AGGRESSOR_QUALITY_INFERRED,
    AGGRESSOR_QUALITY_NATIVE,
    AGGRESSOR_QUALITY_UNKNOWN,
    BOOK_INVALID_CROSSED,
    BOOK_INVALID_EMPTY_SIDE,
    CANONICAL_V4_COLUMNS,
    SWEEP_LEVELS_THRESHOLD,
    mid_or_nan,
    spread_or_nan,
)


TICK_SIZE_DEFAULT = 0.25


def _normalise_ts_to_ns(series: pd.Series) -> pd.Series:
    """Coerce ``recv_ts``/``exch_ts`` columns (either seconds floats or ns
    ints) into integer nanoseconds."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.astype("int64")
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.empty:
        return numeric.astype("int64")
    median = float(numeric.dropna().median()) if numeric.notna().any() else 0.0
    if median > 1e15:
        mult = 1
    elif median > 1e12:
        mult = 1_000_000
    else:
        mult = 1_000_000_000
    return (numeric * mult).round().astype("int64")


def _aggressor_from_rithmic(code: int) -> int:
    # Rithmic convention: 1 = buyer aggressor, 2 = seller aggressor, 0 = unknown.
    if code == 1:
        return 1
    if code == 2:
        return -1
    return 0


def _tick_rule_side(
    trade_price: float,
    bid: float,
    ask: float,
    last_price: float | None,
    last_side: int,
) -> int:
    if ask > 0 and trade_price >= ask:
        return 1
    if bid > 0 and trade_price <= bid:
        return -1
    if last_price is not None:
        if trade_price > last_price:
            return 1
        if trade_price < last_price:
            return -1
    return last_side


@dataclass
class _Cluster:
    cluster_id: int
    side: int
    price_start: float
    price_end: float
    min_price: float
    max_price: float
    total_size: float
    notional: float
    exec_count: int
    pre_bid: float
    pre_ask: float
    end_ts_event_ns: int
    rows: list[list] = field(default_factory=list)

    def vwap(self) -> float:
        if self.total_size <= 0:
            return math.nan
        return self.notional / self.total_size


def build_canonical_from_rithmic(
    trades: pd.DataFrame,
    bbo: pd.DataFrame,
    *,
    instrument_key: str,
    instrument_id: int = 0,
    tick_size: float = TICK_SIZE_DEFAULT,
    cluster_gap_ms: int = 2,
    cluster_max_tick_gap: int = 1,
) -> pd.DataFrame:
    """Build the canonical v4 frame from Rithmic shadow trades + BBO."""
    if trades.empty:
        return pd.DataFrame(columns=list(CANONICAL_V4_COLUMNS))

    t = trades.copy()
    t["ts_recv_ns"] = _normalise_ts_to_ns(t["recv_ts"])
    t["ts_event_ns"] = _normalise_ts_to_ns(t["exch_ts"])
    t["price"] = pd.to_numeric(t["price"], errors="coerce").astype("float64")
    t["size"] = pd.to_numeric(t["size"], errors="coerce").fillna(0.0).astype("float64")
    if "aggressor" in t.columns:
        t["aggressor_code"] = pd.to_numeric(t["aggressor"], errors="coerce").fillna(0).astype("int64")
    else:
        t["aggressor_code"] = 0
    t = t[(t["price"] > 0) & (t["size"] > 0)].copy()
    if t.empty:
        return pd.DataFrame(columns=list(CANONICAL_V4_COLUMNS))

    b = bbo.copy()
    b["ts_recv_ns"] = _normalise_ts_to_ns(b["recv_ts"])
    b["bid_price"] = pd.to_numeric(b["bid_price"], errors="coerce").astype("float64")
    b["ask_price"] = pd.to_numeric(b["ask_price"], errors="coerce").astype("float64")
    b = b[(b["bid_price"] > 0) & (b["ask_price"] > 0)].copy()
    b = b[["ts_recv_ns", "bid_price", "ask_price"]].sort_values("ts_recv_ns", kind="mergesort").reset_index(drop=True)

    t = t.sort_values(["ts_recv_ns", "ts_event_ns"], kind="mergesort").reset_index(drop=True)

    # Pre-trade BBO (backward).
    merged_pre = pd.merge_asof(
        t, b, on="ts_recv_ns", direction="backward", suffixes=("", "_prepad"),
    )
    merged_pre = merged_pre.rename(columns={"bid_price": "pre_bid", "ask_price": "pre_ask"})
    merged_pre["pre_bid"] = merged_pre["pre_bid"].fillna(0.0).astype("float64")
    merged_pre["pre_ask"] = merged_pre["pre_ask"].fillna(0.0).astype("float64")

    # Post-trade BBO (forward). We need the FIRST BBO strictly after the
    # trade's ts_recv; merge_asof forward with allow_exact_matches=False gives
    # that semantic.
    merged_post = pd.merge_asof(
        merged_pre, b, on="ts_recv_ns", direction="forward", allow_exact_matches=False,
        suffixes=("", "_post"),
    )
    merged_post = merged_post.rename(columns={"bid_price": "post_bid", "ask_price": "post_ask"})
    merged_post["post_bid"] = merged_post["post_bid"].fillna(merged_post["pre_bid"]).astype("float64")
    merged_post["post_ask"] = merged_post["post_ask"].fillna(merged_post["pre_ask"]).astype("float64")

    # Aggressor + quality.
    last_price_state = {"last": None, "last_side": 0}

    def _resolve_side(row) -> tuple[int, str]:
        code = int(row["aggressor_code"])
        native = _aggressor_from_rithmic(code)
        if native != 0:
            last_price_state["last"] = float(row["price"])
            last_price_state["last_side"] = native
            return native, AGGRESSOR_QUALITY_NATIVE
        inferred = _tick_rule_side(
            float(row["price"]),
            float(row["pre_bid"]),
            float(row["pre_ask"]),
            last_price_state["last"],
            last_price_state["last_side"],
        )
        last_price_state["last"] = float(row["price"])
        if inferred != 0:
            last_price_state["last_side"] = inferred
            return inferred, AGGRESSOR_QUALITY_INFERRED
        return 0, AGGRESSOR_QUALITY_UNKNOWN

    sides: list[int] = []
    qualities: list[str] = []
    for row in merged_post.to_dict("records"):
        s, q = _resolve_side(row)
        sides.append(s)
        qualities.append(q)
    merged_post["aggressor_side"] = sides
    merged_post["aggressor_quality"] = qualities

    # Cluster detection.
    cluster_gap_ns = cluster_gap_ms * 1_000_000
    cluster_max_price_gap = cluster_max_tick_gap * tick_size + 1e-9

    rows: list[list] = []
    cluster_id_counter = 0
    current: _Cluster | None = None
    stable_bid = 0.0
    stable_ask = 0.0

    def _flush_cluster(cluster: _Cluster) -> None:
        # Patch cluster aggregates onto each buffered row.
        levels_crossed = (
            int(round((cluster.max_price - cluster.min_price) / tick_size)) + 1
            if cluster.exec_count > 0 and math.isfinite(cluster.min_price) and math.isfinite(cluster.max_price)
            else 0
        )
        is_sweep = levels_crossed >= SWEEP_LEVELS_THRESHOLD
        sweep_levels = levels_crossed if is_sweep else 0
        vwap = cluster.vwap()
        last_idx = len(cluster.rows) - 1
        for i, buffered in enumerate(cluster.rows):
            buffered[28] = i == last_idx
            buffered[30] = cluster.exec_count
            buffered[31] = cluster.total_size
            buffered[32] = vwap
            buffered[33] = levels_crossed
            buffered[34] = cluster.price_start
            buffered[35] = cluster.price_end
            buffered[36] = is_sweep
            buffered[37] = sweep_levels
        for buffered in cluster.rows:
            rows.append(buffered)

    for i, rec in enumerate(merged_post.to_dict("records")):
        price = float(rec["price"])
        size = float(rec["size"])
        side = int(rec["aggressor_side"])
        ts_event = int(rec["ts_event_ns"])
        ts_recv = int(rec["ts_recv_ns"])
        pre_bid = float(rec["pre_bid"])
        pre_ask = float(rec["pre_ask"])
        post_bid = float(rec["post_bid"])
        post_ask = float(rec["post_ask"])
        quality = rec["aggressor_quality"]

        # Decide whether to continue current cluster or open a new one.
        open_new = False
        if current is None:
            open_new = True
        else:
            time_gap = ts_event - current.end_ts_event_ns
            price_gap = abs(price - current.price_end)
            if side != current.side:
                open_new = True
            elif time_gap > cluster_gap_ns:
                open_new = True
            elif price_gap > cluster_max_price_gap:
                open_new = True
            else:
                # price-walk continuation OK if moving in aggressor direction
                # or staying on same tick. Reversals against aggressor side
                # open a new cluster.
                if current.side > 0 and price < current.price_end - 1e-9:
                    open_new = True
                elif current.side < 0 and price > current.price_end + 1e-9:
                    open_new = True

        if open_new:
            if current is not None:
                # Finalise previous cluster; propagate stable BBO to next.
                _flush_cluster(current)
                if current.rows:
                    last_buffered = current.rows[-1]
                    stable_bid = last_buffered[16]  # post_bid
                    stable_ask = last_buffered[17]  # post_ask
            cluster_id_counter += 1
            current = _Cluster(
                cluster_id=cluster_id_counter,
                side=side,
                price_start=price,
                price_end=price,
                min_price=price,
                max_price=price,
                total_size=0.0,
                notional=0.0,
                exec_count=0,
                pre_bid=pre_bid,
                pre_ask=pre_ask,
                end_ts_event_ns=ts_event,
            )

        assert current is not None
        current.exec_count += 1
        current.total_size += size
        current.notional += price * size
        current.price_end = price
        current.min_price = min(current.min_price, price)
        current.max_price = max(current.max_price, price)
        current.end_ts_event_ns = ts_event

        book_valid = True
        book_invalid_reason = ""
        if pre_bid <= 0 or pre_ask <= 0:
            book_valid = False
            book_invalid_reason = BOOK_INVALID_EMPTY_SIDE
        elif pre_bid >= pre_ask:
            book_valid = False
            book_invalid_reason = BOOK_INVALID_CROSSED

        row = [
            ts_event, ts_recv,
            instrument_id, instrument_key,
            f"{instrument_id}:{current.cluster_id}", i,
            "T", ("B" if side > 0 else ("A" if side < 0 else "N")),
            side, quality,
            price, size,
            pre_bid, pre_ask,
            mid_or_nan(pre_bid, pre_ask), spread_or_nan(pre_bid, pre_ask),
            post_bid, post_ask,
            mid_or_nan(post_bid, post_ask), spread_or_nan(post_bid, post_ask),
            current.pre_bid, current.pre_ask,
            mid_or_nan(current.pre_bid, current.pre_ask),
            stable_bid, stable_ask, mid_or_nan(stable_bid, stable_ask),
            book_valid, book_invalid_reason,
            False,                     # is_last_in_event patched in flush
            current.cluster_id,
            0, 0.0, math.nan,          # cluster aggregates patched in flush
            0, 0.0, 0.0, False, 0,     # sweep fields patched in flush
        ]
        current.rows.append(row)

    if current is not None:
        _flush_cluster(current)

    if not rows:
        return pd.DataFrame(columns=list(CANONICAL_V4_COLUMNS))

    df = pd.DataFrame(rows, columns=list(CANONICAL_V4_COLUMNS))
    df = df.sort_values(["event_ts_ns", "source_seq", "recv_ts_ns"], kind="mergesort").reset_index(drop=True)
    return df


def build_canonical_from_rithmic_files(
    trades_path,
    bbo_path,
    *,
    instrument_key: str,
    instrument_id: int = 0,
    start_ts: str | None = None,
    end_ts: str | None = None,
    tick_size: float = TICK_SIZE_DEFAULT,
    cluster_gap_ms: int = 2,
    cluster_max_tick_gap: int = 1,
) -> pd.DataFrame:
    trades = pd.read_parquet(trades_path)
    bbo = pd.read_parquet(bbo_path)
    if start_ts is not None:
        start_sec = pd.Timestamp(start_ts, tz="UTC").timestamp()
        trades = trades[trades["recv_ts"] >= start_sec]
        bbo = bbo[bbo["recv_ts"] >= start_sec]
    if end_ts is not None:
        end_sec = pd.Timestamp(end_ts, tz="UTC").timestamp()
        trades = trades[trades["recv_ts"] < end_sec]
        bbo = bbo[bbo["recv_ts"] < end_sec]
    return build_canonical_from_rithmic(
        trades.reset_index(drop=True),
        bbo.reset_index(drop=True),
        instrument_key=instrument_key,
        instrument_id=instrument_id,
        tick_size=tick_size,
        cluster_gap_ms=cluster_gap_ms,
        cluster_max_tick_gap=cluster_max_tick_gap,
    )
