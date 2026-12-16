from __future__ import annotations

from pathlib import Path

import databento as db
import numpy as np
import pandas as pd
from pandas import DatetimeTZDtype


CANONICAL_COLUMNS = [
    "ts_event_ns",
    "ts_recv_ns",
    "price",
    "size",
    "side",
    "best_bid",
    "best_ask",
]

DB_ACTION_COLUMNS = ["ts_recv", "ts_event", "action", "side", "price", "size", "order_id", "flags"]

# Databento MBO flag bits (per Databento docs, GLBX.MDP3).
# Only the values we reference are named here; the rest are left implicit.
MBO_FLAG_LAST = 0x80               # last record of an event cluster for this instrument
MBO_FLAG_TOB = 0x40                # top-of-book affected (diff feed)
MBO_FLAG_SNAPSHOT = 0x20           # part of a snapshot / book reconstruction
MBO_FLAG_MBP = 0x10                # MBP-aggregated record
MBO_FLAG_BAD_TS_RECV = 0x08        # ts_recv is unreliable (often paired with snapshot replay)
MBO_FLAG_MAYBE_BAD_BOOK = 0x04     # publisher flagged the book as possibly inconsistent
MBO_FLAG_PUBLISHER_SPECIFIC = 0x02  # publisher-specific semantics


def _to_ns(series: pd.Series) -> pd.Series:
    if np.issubdtype(series.dtype, np.datetime64):
        return series.astype("int64")
    numeric = pd.to_numeric(series, errors="coerce")
    median = float(numeric.dropna().median()) if numeric.notna().any() else 0.0
    if median > 1e15:
        multiplier = 1
    elif median > 1e12:
        multiplier = 1_000_000
    else:
        multiplier = 1_000_000_000
    return (numeric * multiplier).round().astype("int64")


def _normalize_order_ids(series: pd.Series) -> pd.Series:
    if np.issubdtype(series.dtype, np.integer):
        return series.astype("int64")
    return pd.Categorical(series).codes.astype("int64")


def normalize_canonical_frame(frame: pd.DataFrame, column_map: dict[str, str]) -> pd.DataFrame:
    renamed = frame.rename(columns=column_map).copy()
    missing = [col for col in CANONICAL_COLUMNS if col not in renamed.columns]
    if missing:
        raise ValueError(f"Missing canonical columns: {missing}")
    out = renamed[CANONICAL_COLUMNS].copy()
    out["ts_event_ns"] = out["ts_event_ns"].astype("int64")
    out["ts_recv_ns"] = out["ts_recv_ns"].astype("int64")
    out["price"] = out["price"].astype("float64")
    out["size"] = out["size"].astype("float64")
    out["side"] = out["side"].astype("int8")
    out["best_bid"] = out["best_bid"].astype("float64")
    out["best_ask"] = out["best_ask"].astype("float64")
    return out.sort_values(["ts_event_ns", "ts_recv_ns"], kind="mergesort").reset_index(drop=True)


def _normalize_trade_quote_frame(frame: pd.DataFrame, quote_columns: list[str]) -> pd.DataFrame:
    out = frame.copy()
    out["ts_event_ns"] = out["ts_event_ns"].astype("int64")
    out["ts_recv_ns"] = out["ts_recv_ns"].astype("int64")
    out["price"] = out["price"].astype("float64")
    out["size"] = out["size"].astype("float64")
    out["side"] = out["side"].astype("int8")
    for column in quote_columns:
        out[column] = out[column].astype("float64")
    keep = ["ts_event_ns", "ts_recv_ns", "price", "size", "side", *quote_columns]
    return out[keep].sort_values(["ts_event_ns", "ts_recv_ns"], kind="mergesort").reset_index(drop=True)


def write_canonical_frame(frame: pd.DataFrame, output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    return output


def load_databento_mbo_file(
    input_path: str | Path,
    symbol: str,
    end_ts: str | None = None,
) -> pd.DataFrame:
    store = db.DBNStore.from_file(str(input_path))
    df = store.to_df()
    df = df[df["symbol"] == symbol].copy()
    if df.empty:
        raise ValueError(f"No Databento rows found for symbol={symbol}")

    df = df.reset_index()
    if not df["ts_recv"].is_monotonic_increasing:
        df = df.sort_values("ts_recv", kind="mergesort").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    if end_ts is not None:
        end = pd.Timestamp(end_ts, tz="UTC")
        df = df[df["ts_recv"] < end].copy()

    for column in ["action", "side"]:
        df[column] = df[column].astype(str)
    df["price"] = pd.to_numeric(df["price"], errors="coerce").astype("float64")
    df["size"] = pd.to_numeric(df["size"], errors="coerce").fillna(0.0).astype("float64")
    df["order_id"] = pd.to_numeric(df["order_id"], errors="coerce").fillna(0).astype("uint64")
    if "flags" in df.columns:
        df["flags"] = pd.to_numeric(df["flags"], errors="coerce").fillna(0).astype("int64")
    else:
        df["flags"] = 0
    return df[DB_ACTION_COLUMNS].copy()


def build_databento_fill_canonical(frame: pd.DataFrame) -> pd.DataFrame:
    rich = build_databento_trade_quote_frame(frame)
    return normalize_canonical_frame(
        rich,
        {
            "ts_event_ns": "ts_event_ns",
            "ts_recv_ns": "ts_recv_ns",
            "price": "price",
            "size": "size",
            "side": "side",
            "pre_best_bid": "best_bid",
            "pre_best_ask": "best_ask",
        },
    )


def build_databento_trade_quote_frame(frame: pd.DataFrame) -> pd.DataFrame:
    events = frame.copy()
    if not isinstance(events["ts_recv"].dtype, DatetimeTZDtype):
        events["ts_recv"] = pd.to_datetime(events["ts_recv"], utc=True)
    if not isinstance(events["ts_event"].dtype, DatetimeTZDtype):
        events["ts_event"] = pd.to_datetime(events["ts_event"], utc=True)

    if not events["ts_recv"].is_monotonic_increasing:
        events = events.sort_values("ts_recv", kind="mergesort").reset_index(drop=True)
    else:
        events = events.reset_index(drop=True)

    orders: dict[int, tuple[str, float, float]] = {}
    bid_levels: dict[float, float] = {}
    ask_levels: dict[float, float] = {}
    rows: list[dict[str, int | float]] = []

    def best_bid() -> float:
        return max(bid_levels.keys()) if bid_levels else 0.0

    def best_ask() -> float:
        return min(ask_levels.keys()) if ask_levels else 0.0

    for record in events.to_dict("records"):
        action = record["action"]
        side = record["side"]
        price = float(record["price"]) if pd.notna(record["price"]) else 0.0
        size = float(record["size"])
        order_id = int(record["order_id"])
        flags = int(record.get("flags", 0) or 0)

        if action == "R":
            orders.clear()
            bid_levels.clear()
            ask_levels.clear()
            continue

        if action == "A":
            # Per Databento spec: F_MAYBE_BAD_BOOK (0x04) invalidates the book
            # until the next R/snapshot; F_SNAPSHOT (0x20) is a legitimate
            # reconstruction record. We used to drop 0x20 here out of caution —
            # that was wrong and silently removed ~2.6k real limit orders per
            # day. Now we keep snapshot adds and rely on rec.price being the
            # authoritative trade price on F to prevent strategy-leg M quirks
            # from corrupting emitted fills.
            if flags & MBO_FLAG_MAYBE_BAD_BOOK:
                continue
            if side not in {"A", "B"} or price <= 0 or size <= 0:
                continue
            orders[order_id] = (side, price, size)
            levels = bid_levels if side == "B" else ask_levels
            levels[price] = levels.get(price, 0.0) + size
            continue

        if action == "C":
            if order_id not in orders:
                continue
            old_side, old_price, old_size = orders.pop(order_id)
            levels = bid_levels if old_side == "B" else ask_levels
            levels[old_price] = levels.get(old_price, 0.0) - old_size
            if levels[old_price] <= 0:
                del levels[old_price]
            continue

        if action == "M":
            if order_id not in orders:
                if side not in {"A", "B"} or price <= 0 or size <= 0:
                    continue
                use_side = side
            else:
                old_side, old_price, old_size = orders[order_id]
                levels = bid_levels if old_side == "B" else ask_levels
                levels[old_price] = levels.get(old_price, 0.0) - old_size
                if levels[old_price] <= 0:
                    del levels[old_price]
                use_side = old_side if side == "N" else side
            orders[order_id] = (use_side, price, size)
            levels = bid_levels if use_side == "B" else ask_levels
            levels[price] = levels.get(price, 0.0) + size
            continue

        if action != "F" or order_id not in orders or size <= 0:
            continue

        resting_side, resting_price, resting_size = orders[order_id]
        pre_bid = best_bid()
        pre_ask = best_ask()

        # The F record's own price field is the authoritative trade price.
        # Use rec.price (not resting_price) for both the emitted row and the
        # book-level decrement, so publisher-side strategy-leg price quirks
        # don't produce 47k-point effective-spread outliers.
        trade_price = price if price > 0 else resting_price
        levels = bid_levels if resting_side == "B" else ask_levels
        level_key = trade_price if trade_price in levels else resting_price
        if level_key in levels:
            levels[level_key] = levels.get(level_key, 0.0) - size
            if levels[level_key] <= 0:
                del levels[level_key]

        remaining = resting_size - size
        if remaining <= 0:
            del orders[order_id]
        else:
            orders[order_id] = (resting_side, resting_price, remaining)

        rows.append(
            {
                "ts_event_ns": int(record["ts_event"].value),
                "ts_recv_ns": int(record["ts_recv"].value),
                "price": trade_price,
                "size": size,
                "side": 1 if resting_side == "A" else -1,
                "pre_best_bid": pre_bid,
                "pre_best_ask": pre_ask,
                "post_best_bid": best_bid(),
                "post_best_ask": best_ask(),
            }
        )

    return _normalize_trade_quote_frame(
        pd.DataFrame(rows),
        ["pre_best_bid", "pre_best_ask", "post_best_bid", "post_best_ask"],
    )


def load_rithmic_shadow_file(
    trades_path: str | Path,
    bbo_path: str | Path,
    start_ts: str | None = None,
    end_ts: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    trades = pd.read_parquet(trades_path).copy()
    bbo = pd.read_parquet(bbo_path).copy()

    for frame in [trades, bbo]:
        if start_ts is not None:
            start = pd.Timestamp(start_ts, tz="UTC").timestamp()
            frame.drop(frame[frame["recv_ts"] < start].index, inplace=True)
        if end_ts is not None:
            end = pd.Timestamp(end_ts, tz="UTC").timestamp()
            frame.drop(frame[frame["recv_ts"] >= end].index, inplace=True)

    return trades.reset_index(drop=True), bbo.reset_index(drop=True)


def build_rithmic_trade_canonical(trades: pd.DataFrame, bbo: pd.DataFrame) -> pd.DataFrame:
    rich = build_rithmic_trade_quote_frame(trades, bbo)
    return normalize_canonical_frame(
        rich,
        {
            "ts_event_ns": "ts_event_ns",
            "ts_recv_ns": "ts_recv_ns",
            "price": "price",
            "size": "size",
            "side": "side",
            "best_bid": "best_bid",
            "best_ask": "best_ask",
        },
    )


def build_rithmic_trade_quote_frame(trades: pd.DataFrame, bbo: pd.DataFrame) -> pd.DataFrame:
    left = trades.copy()
    right = bbo.copy()

    left = left[(left["price"] > 0) & (left["size"] > 0)].copy()
    left["ts_recv_ns"] = _to_ns(left["recv_ts"])
    left["ts_event_ns"] = _to_ns(left["exch_ts"])
    left["side"] = left["aggressor"].map({1: 1, 2: -1}).fillna(0).astype("int8")
    left = left[left["side"] != 0].copy()

    right = right[(right["bid_price"] > 0) & (right["ask_price"] > 0)].copy()
    right["ts_recv_ns"] = _to_ns(right["recv_ts"])
    right = right.sort_values("ts_recv_ns", kind="mergesort").reset_index(drop=True)
    left = left.sort_values("ts_recv_ns", kind="mergesort").reset_index(drop=True)

    merged = pd.merge_asof(
        left,
        right[["ts_recv_ns", "bid_price", "ask_price"]],
        on="ts_recv_ns",
        direction="backward",
    ).dropna(subset=["bid_price", "ask_price"])

    return _normalize_trade_quote_frame(
        merged,
        ["bid_price", "ask_price"],
    ).rename(columns={"bid_price": "best_bid", "ask_price": "best_ask"})


def build_rithmic_quote_updates(bbo: pd.DataFrame) -> pd.DataFrame:
    right = bbo.copy()
    right = right[(right["bid_price"] > 0) & (right["ask_price"] > 0)].copy()
    right["ts_recv_ns"] = _to_ns(right["recv_ts"])
    right["ts_event_ns"] = _to_ns(right["exch_ts"])
    out = right[["ts_event_ns", "ts_recv_ns", "bid_price", "ask_price"]].rename(
        columns={"bid_price": "best_bid", "ask_price": "best_ask"}
    )
    out["best_bid"] = out["best_bid"].astype("float64")
    out["best_ask"] = out["best_ask"].astype("float64")
    return out.sort_values(["ts_recv_ns", "ts_event_ns"], kind="mergesort").reset_index(drop=True)


def build_databento_quote_updates(frame: pd.DataFrame) -> pd.DataFrame:
    events = frame.copy()
    if not isinstance(events["ts_recv"].dtype, DatetimeTZDtype):
        events["ts_recv"] = pd.to_datetime(events["ts_recv"], utc=True)
    if not isinstance(events["ts_event"].dtype, DatetimeTZDtype):
        events["ts_event"] = pd.to_datetime(events["ts_event"], utc=True)
    if not events["ts_recv"].is_monotonic_increasing:
        events = events.sort_values("ts_recv", kind="mergesort").reset_index(drop=True)
    else:
        events = events.reset_index(drop=True)

    orders: dict[int, tuple[str, float, float]] = {}
    bid_levels: dict[float, float] = {}
    ask_levels: dict[float, float] = {}
    rows: list[dict[str, int | float]] = []

    def best_bid() -> float:
        return max(bid_levels.keys()) if bid_levels else 0.0

    def best_ask() -> float:
        return min(ask_levels.keys()) if ask_levels else 0.0

    for record in events.to_dict("records"):
        action = record["action"]
        side = record["side"]
        price = float(record["price"]) if pd.notna(record["price"]) else 0.0
        size = float(record["size"])
        order_id = int(record["order_id"])
        changed = False

        if action == "R":
            orders.clear()
            bid_levels.clear()
            ask_levels.clear()
            changed = True
        elif action == "A":
            if side in {"A", "B"} and price > 0 and size > 0:
                orders[order_id] = (side, price, size)
                levels = bid_levels if side == "B" else ask_levels
                levels[price] = levels.get(price, 0.0) + size
                changed = True
        elif action == "C":
            if order_id in orders:
                old_side, old_price, old_size = orders.pop(order_id)
                levels = bid_levels if old_side == "B" else ask_levels
                levels[old_price] = levels.get(old_price, 0.0) - old_size
                if levels[old_price] <= 0:
                    del levels[old_price]
                changed = True
        elif action == "M":
            if order_id in orders:
                old_side, old_price, old_size = orders[order_id]
                levels = bid_levels if old_side == "B" else ask_levels
                levels[old_price] = levels.get(old_price, 0.0) - old_size
                if levels[old_price] <= 0:
                    del levels[old_price]
                use_side = old_side if side == "N" else side
                orders[order_id] = (use_side, price, size)
                levels = bid_levels if use_side == "B" else ask_levels
                levels[price] = levels.get(price, 0.0) + size
                changed = True
            elif side in {"A", "B"} and price > 0 and size > 0:
                orders[order_id] = (side, price, size)
                levels = bid_levels if side == "B" else ask_levels
                levels[price] = levels.get(price, 0.0) + size
                changed = True
        elif action == "F":
            if order_id in orders and size > 0:
                old_side, old_price, old_size = orders[order_id]
                levels = bid_levels if old_side == "B" else ask_levels
                levels[old_price] = levels.get(old_price, 0.0) - size
                if levels[old_price] <= 0:
                    del levels[old_price]
                remaining = old_size - size
                if remaining <= 0:
                    del orders[order_id]
                else:
                    orders[order_id] = (old_side, old_price, remaining)
                changed = True

        if changed:
            rows.append(
                {
                    "ts_event_ns": int(record["ts_event"].value),
                    "ts_recv_ns": int(record["ts_recv"].value),
                    "best_bid": best_bid(),
                    "best_ask": best_ask(),
                }
            )

    out = pd.DataFrame(rows)
    out["best_bid"] = out["best_bid"].astype("float64")
    out["best_ask"] = out["best_ask"].astype("float64")
    return out.sort_values(["ts_recv_ns", "ts_event_ns"], kind="mergesort").reset_index(drop=True)


def load_databento_mbo(
    input_path: str | Path,
    symbol: str | None = None,
    start_ts: str | None = None,
    end_ts: str | None = None,
) -> pd.DataFrame:
    path = Path(input_path)
    if path.suffix in {".parquet", ".pq"}:
        frame = pd.read_parquet(path)
        return normalize_canonical_frame(
            frame,
            {
                "ts_event_ns": "ts_event_ns",
                "ts_recv_ns": "ts_recv_ns",
                "price": "price",
                "size": "size",
                "side": "side",
                "best_bid": "best_bid",
                "best_ask": "best_ask",
            },
        )

    if symbol is None:
        raise ValueError("symbol is required for raw Databento DBN input")

    raw = load_databento_mbo_file(path, symbol=symbol, end_ts=end_ts)
    canonical = build_databento_fill_canonical(raw)
    if start_ts is not None:
        start_ns = pd.Timestamp(start_ts, tz="UTC").value
        canonical = canonical[canonical["ts_recv_ns"] >= start_ns].reset_index(drop=True)
    if end_ts is not None:
        end_ns = pd.Timestamp(end_ts, tz="UTC").value
        canonical = canonical[canonical["ts_recv_ns"] < end_ns].reset_index(drop=True)
    return canonical


def load_rithmic_shadow(
    input_path: str | Path | None = None,
    trades_path: str | Path | None = None,
    bbo_path: str | Path | None = None,
    start_ts: str | None = None,
    end_ts: str | None = None,
) -> pd.DataFrame:
    if input_path is not None:
        frame = pd.read_parquet(input_path)
        return normalize_canonical_frame(
            frame,
            {
                "exch_ts": "ts_event_ns",
                "recv_ts": "ts_recv_ns",
                "price": "price",
                "size": "size",
                "side": "side",
                "best_bid": "best_bid",
                "best_ask": "best_ask",
            },
        )

    if trades_path is None or bbo_path is None:
        raise ValueError("Provide either input_path or both trades_path and bbo_path")

    trades, bbo = load_rithmic_shadow_file(trades_path, bbo_path, start_ts=start_ts, end_ts=end_ts)
    return build_rithmic_trade_canonical(trades, bbo)
