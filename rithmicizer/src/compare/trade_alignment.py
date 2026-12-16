from __future__ import annotations

import math
from pathlib import Path

import databento as db
import pandas as pd
from pandas import DatetimeTZDtype
from sortedcontainers import SortedDict


def normalize_dbn_replay_price(raw_price: float) -> float:
    return float(raw_price) / 1_000_000_000.0


def db_side_T_native(action: str, side: str) -> int:
    if action != "T":
        return 0
    if side == "B":
        return 1
    if side == "A":
        return -1
    return 0


def db_side_T_flipped(action: str, side: str) -> int:
    if action != "T":
        return 0
    if side == "B":
        return -1
    if side == "A":
        return 1
    return 0


def db_side_T_plus_F_inverted(action: str, side: str) -> int:
    if side == "N":
        return 0
    if action == "T":
        return db_side_T_native(action, side)
    if action == "F":
        if side == "A":
            return 1
        if side == "B":
            return -1
    return 0


def quote_rule_side(
    trade_price: float,
    bid_before: float,
    ask_before: float,
    last_trade_price: float | None = None,
    last_side: int = 0,
) -> int:
    if ask_before > 0 and trade_price >= ask_before:
        return 1
    if bid_before > 0 and trade_price <= bid_before:
        return -1
    if last_trade_price is not None:
        if trade_price > last_trade_price:
            return 1
        if trade_price < last_trade_price:
            return -1
    return last_side


def build_databento_trade_alignment_frame(events: pd.DataFrame) -> pd.DataFrame:
    frame = events.copy()
    if not isinstance(frame["ts_recv"].dtype, DatetimeTZDtype):
        frame["ts_recv"] = pd.to_datetime(frame["ts_recv"], utc=True)
    if not isinstance(frame["ts_event"].dtype, DatetimeTZDtype):
        frame["ts_event"] = pd.to_datetime(frame["ts_event"], utc=True)
    if not frame["ts_recv"].is_monotonic_increasing:
        frame = frame.sort_values("ts_recv", kind="mergesort").reset_index(drop=True)
    else:
        frame = frame.reset_index(drop=True)

    orders: dict[int, tuple[str, float, float]] = {}
    bid_levels: dict[float, float] = {}
    ask_levels: dict[float, float] = {}
    rows: list[dict[str, int | float | str]] = []
    last_trade_price: float | None = None
    last_quote_side = 0

    def best_bid() -> float:
        return max(bid_levels.keys()) if bid_levels else 0.0

    def best_ask() -> float:
        return min(ask_levels.keys()) if ask_levels else 0.0

    for record in frame.to_dict("records"):
        action = record["action"]
        side = record["side"]
        price = float(record["price"]) if pd.notna(record["price"]) else 0.0
        size = float(record["size"])
        order_id = int(record["order_id"])

        pre_bid = best_bid()
        pre_ask = best_ask()

        if action in {"T", "F"} and price > 0 and size > 0:
            side_quote = quote_rule_side(price, pre_bid, pre_ask, last_trade_price, last_quote_side)
            side_native = db_side_T_native(action, side)
            if side_native != 0:
                last_quote_side = side_native
            elif side_quote != 0:
                last_quote_side = side_quote
            last_trade_price = price
            rows.append(
                {
                    "action": action,
                    "raw_side": side,
                    "ts_event_ns": int(record["ts_event"].value),
                    "ts_recv_ns": int(record["ts_recv"].value),
                    "price": price,
                    "size": size,
                    "best_bid": pre_bid,
                    "best_ask": pre_ask,
                    "side_T_native": side_native,
                    "side_T_flipped": db_side_T_flipped(action, side),
                    "side_T_plus_F_inverted": db_side_T_plus_F_inverted(action, side),
                    "side_quote_rule": side_quote,
                    "side_T_native_with_quote_fallback": side_native if side_native != 0 else side_quote,
                }
            )

        if action == "R":
            orders.clear()
            bid_levels.clear()
            ask_levels.clear()
            continue
        if action == "A":
            if side in {"A", "B"} and price > 0 and size > 0:
                orders[order_id] = (side, price, size)
                levels = bid_levels if side == "B" else ask_levels
                levels[price] = levels.get(price, 0.0) + size
            continue
        if action == "C":
            if order_id in orders:
                old_side, old_price, old_size = orders.pop(order_id)
                levels = bid_levels if old_side == "B" else ask_levels
                levels[old_price] = levels.get(old_price, 0.0) - old_size
                if levels[old_price] <= 0:
                    del levels[old_price]
            continue
        if action == "M":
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
            elif side in {"A", "B"} and price > 0 and size > 0:
                orders[order_id] = (side, price, size)
                levels = bid_levels if side == "B" else ask_levels
                levels[price] = levels.get(price, 0.0) + size
            continue
        if action == "F":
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

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["ts_recv_ns", "ts_event_ns"], kind="mergesort").reset_index(drop=True)


def build_databento_trade_alignment_from_dbn(
    input_path: str | Path,
    start_ts: str,
    end_ts: str,
) -> pd.DataFrame:
    start_ns = pd.Timestamp(start_ts, tz="UTC").value
    end_ns = pd.Timestamp(end_ts, tz="UTC").value

    bid_levels: SortedDict[float, float] = SortedDict()
    ask_levels: SortedDict[float, float] = SortedDict()
    orders: dict[int, tuple[str, float, float]] = {}
    inst_counts: dict[int, int] = {}
    dominant_inst: int | None = None
    last_trade_price: float | None = None
    last_quote_side = 0
    rows: list[dict[str, int | float | str]] = []

    def best_bid() -> float:
        if not bid_levels:
            return 0.0
        neg_price, _ = bid_levels.peekitem(0)
        return -neg_price

    def best_ask() -> float:
        if not ask_levels:
            return 0.0
        price, _ = ask_levels.peekitem(0)
        return price

    def clear_book() -> None:
        bid_levels.clear()
        ask_levels.clear()
        orders.clear()

    def cb(rec) -> None:
        nonlocal dominant_inst, last_trade_price, last_quote_side
        ts_ns = int(rec.ts_recv)
        if ts_ns >= end_ns:
            raise StopIteration

        inst_id = int(rec.instrument_id)
        inst_counts[inst_id] = inst_counts.get(inst_id, 0) + 1
        current_dom = max(inst_counts, key=inst_counts.get)
        if dominant_inst != current_dom:
            clear_book()
            dominant_inst = current_dom
        if inst_id != dominant_inst:
            return

        action = rec.action.value
        side = rec.side.value
        price = normalize_dbn_replay_price(rec.price)
        size = float(rec.size)
        order_id = int(rec.order_id)

        pre_bid = best_bid()
        pre_ask = best_ask()

        if action in {"T", "F"} and ts_ns >= start_ns and price > 0 and size > 0:
            side_quote = quote_rule_side(price, pre_bid, pre_ask, last_trade_price, last_quote_side)
            side_native = db_side_T_native(action, side)
            if side_native != 0:
                last_quote_side = side_native
            elif side_quote != 0:
                last_quote_side = side_quote
            last_trade_price = price
            rows.append(
                {
                    "action": action,
                    "raw_side": side,
                    "ts_event_ns": int(rec.ts_event),
                    "ts_recv_ns": ts_ns,
                    "price": price,
                    "size": size,
                    "best_bid": pre_bid,
                    "best_ask": pre_ask,
                    "side_T_native": side_native,
                    "side_T_flipped": db_side_T_flipped(action, side),
                    "side_T_plus_F_inverted": db_side_T_plus_F_inverted(action, side),
                    "side_quote_rule": side_quote,
                    "side_T_native_with_quote_fallback": side_native if side_native != 0 else side_quote,
                }
            )

        if action == "R":
            clear_book()
            return
        if action == "T":
            return
        if action == "A":
            if side == "B":
                key = -price
                bid_levels[key] = bid_levels.get(key, 0.0) + size
                orders[order_id] = ("B", key, size)
            elif side == "A":
                ask_levels[price] = ask_levels.get(price, 0.0) + size
                orders[order_id] = ("A", price, size)
            return
        if action == "C":
            if order_id in orders:
                old_side, old_key, old_size = orders.pop(order_id)
                levels = bid_levels if old_side == "B" else ask_levels
                new_value = levels.get(old_key, 0.0) - old_size
                if new_value <= 0.0:
                    if old_key in levels:
                        del levels[old_key]
                else:
                    levels[old_key] = new_value
            return
        if action == "F":
            if order_id in orders:
                old_side, old_key, old_size = orders[order_id]
                levels = bid_levels if old_side == "B" else ask_levels
                new_value = levels.get(old_key, 0.0) - size
                if new_value <= 0.0:
                    if old_key in levels:
                        del levels[old_key]
                else:
                    levels[old_key] = new_value
                remaining = old_size - size
                if remaining <= 0.0:
                    del orders[order_id]
                else:
                    orders[order_id] = (old_side, old_key, remaining)
            return
        if action == "M":
            if order_id in orders:
                old_side, old_key, old_size = orders[order_id]
                levels = bid_levels if old_side == "B" else ask_levels
                new_value = levels.get(old_key, 0.0) - old_size
                if new_value <= 0.0:
                    if old_key in levels:
                        del levels[old_key]
                else:
                    levels[old_key] = new_value
                use_side = old_side if side == "N" else side
            else:
                use_side = "B" if side == "N" else side
            new_key = -price if use_side == "B" else price
            levels = bid_levels if use_side == "B" else ask_levels
            levels[new_key] = levels.get(new_key, 0.0) + size
            orders[order_id] = (use_side, new_key, size)

    store = db.DBNStore.from_file(str(input_path))
    try:
        store.replay(cb)
    except StopIteration:
        pass

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["ts_recv_ns", "ts_event_ns"], kind="mergesort").reset_index(drop=True)


def finalize_db_candidate(frame: pd.DataFrame, side_column: str) -> pd.DataFrame:
    out = frame[["action", "ts_event_ns", "ts_recv_ns", "price", "size", "best_bid", "best_ask", side_column]].copy()
    out = out.rename(columns={side_column: "side"})
    out = out[out["side"] != 0].copy()
    out["mid"] = (out["best_bid"] + out["best_ask"]) / 2.0
    out["effective_spread"] = 2.0 * out["side"] * (out["price"] - out["mid"])
    return out.reset_index(drop=True)


def finalize_rithmic_trade_quotes(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["mid"] = (out["best_bid"] + out["best_ask"]) / 2.0
    out["effective_spread"] = 2.0 * out["side"] * (out["price"] - out["mid"])
    return out.sort_values(["ts_recv_ns", "ts_event_ns"], kind="mergesort").reset_index(drop=True)


def summarize_trade_flow(frame: pd.DataFrame, bin_size: str = "1s") -> pd.DataFrame:
    out = frame.copy()
    out["timestamp"] = pd.to_datetime(out["ts_recv_ns"], utc=True, unit="ns").dt.floor(bin_size)
    out["buy_volume"] = out["size"].where(out["side"] > 0, 0.0)
    out["sell_volume"] = out["size"].where(out["side"] < 0, 0.0)
    out["signed_volume"] = out["buy_volume"] - out["sell_volume"]
    grouped = (
        out.groupby("timestamp", as_index=False)
        .agg(
            trade_count=("size", "size"),
            buy_volume=("buy_volume", "sum"),
            sell_volume=("sell_volume", "sum"),
            signed_volume=("signed_volume", "sum"),
            effective_spread=("effective_spread", "mean"),
        )
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    grouped["delta_5s"] = grouped["signed_volume"].rolling(5, min_periods=1).sum()
    grouped["delta_30s"] = grouped["signed_volume"].rolling(30, min_periods=1).sum()
    return grouped


def _safe_corr(left: pd.Series, right: pd.Series) -> float:
    if left.empty or right.empty:
        return 0.0
    if left.nunique(dropna=False) <= 1 and right.nunique(dropna=False) <= 1:
        return 1.0 if left.equals(right) else 0.0
    corr = left.corr(right)
    if corr is None or math.isnan(corr):
        return 0.0
    return round(float(corr), 6)


def compare_trade_flows(left: pd.DataFrame, right: pd.DataFrame) -> dict[str, float | int]:
    merged = left.merge(right, on="timestamp", suffixes=("_left", "_right"))
    if merged.empty:
        return {
            "rows_compared": 0,
            "signed_volume_corr": 0.0,
            "delta_5s_corr": 0.0,
            "delta_30s_corr": 0.0,
            "effective_spread_corr": 0.0,
            "buy_volume_corr": 0.0,
            "sell_volume_corr": 0.0,
        }
    return {
        "rows_compared": int(len(merged)),
        "signed_volume_corr": _safe_corr(merged["signed_volume_left"], merged["signed_volume_right"]),
        "delta_5s_corr": _safe_corr(merged["delta_5s_left"], merged["delta_5s_right"]),
        "delta_30s_corr": _safe_corr(merged["delta_30s_left"], merged["delta_30s_right"]),
        "effective_spread_corr": _safe_corr(merged["effective_spread_left"], merged["effective_spread_right"]),
        "buy_volume_corr": _safe_corr(merged["buy_volume_left"], merged["buy_volume_right"]),
        "sell_volume_corr": _safe_corr(merged["sell_volume_left"], merged["sell_volume_right"]),
    }


def match_trade_rows(left: pd.DataFrame, right: pd.DataFrame, tolerance_ms: int) -> pd.DataFrame:
    left_sorted = left.sort_values("ts_recv_ns", kind="mergesort").reset_index(drop=True)
    right_sorted = right.sort_values("ts_recv_ns", kind="mergesort").reset_index(drop=True)
    merged = pd.merge_asof(
        left_sorted,
        right_sorted,
        on="ts_recv_ns",
        suffixes=("_left", "_right"),
        direction="nearest",
        tolerance=tolerance_ms * 1_000_000,
    )
    merged = merged.dropna(subset=["price_right", "side_right"]).copy()
    merged = merged[merged["price_left"] == merged["price_right"]].copy()
    return merged.reset_index(drop=True)


def bucket_group_trade_rows(frame: pd.DataFrame, bucket_ms: int) -> pd.DataFrame:
    out = frame.copy()
    bucket_ns = bucket_ms * 1_000_000
    out["bucket_ns"] = (out["ts_recv_ns"] // bucket_ns) * bucket_ns
    out["signed_size"] = out["size"] * out["side"]
    grouped = (
        out.groupby(["bucket_ns", "price"], as_index=False)
        .agg(
            size=("size", "sum"),
            signed_size=("signed_size", "sum"),
            effective_spread=("effective_spread", "mean"),
        )
        .sort_values(["bucket_ns", "price"])
        .reset_index(drop=True)
    )
    grouped["side"] = grouped["signed_size"].apply(lambda x: 0 if x == 0 else (1 if x > 0 else -1))
    grouped["ts_recv_ns"] = grouped["bucket_ns"]
    return grouped


def match_bucketed_trade_rows(left: pd.DataFrame, right: pd.DataFrame, bucket_ms: int) -> pd.DataFrame:
    left_grouped = bucket_group_trade_rows(left, bucket_ms)
    right_grouped = bucket_group_trade_rows(right, bucket_ms)
    merged = left_grouped.merge(
        right_grouped,
        on=["ts_recv_ns", "price"],
        suffixes=("_left", "_right"),
    )
    return merged.reset_index(drop=True)


def compare_row_matches(matched: pd.DataFrame, total_left_rows: int) -> dict[str, float | int]:
    if matched.empty:
        return {
            "matched_rows": 0,
            "side_match": 0.0,
            "side_match_excluding_N": 0.0,
            "unknown_side_rate": 1.0,
        }
    side_left = matched["side_left"].astype(int)
    side_right = matched["side_right"].astype(int)
    known = (side_left != 0) & (side_right != 0)
    return {
        "matched_rows": int(len(matched)),
        "side_match": round(float((side_left == side_right).mean()), 6),
        "side_match_excluding_N": round(float((side_left[known] == side_right[known]).mean()), 6) if known.any() else 0.0,
        "unknown_side_rate": round(1.0 - (len(matched) / max(total_left_rows, 1)), 6),
    }
