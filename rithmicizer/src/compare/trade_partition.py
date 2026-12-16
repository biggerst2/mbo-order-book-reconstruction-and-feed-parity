from __future__ import annotations

import math

import pandas as pd


TICK_SIZE = 0.25


def build_time_price_side_grid(frame: pd.DataFrame, bucket_ms: int) -> pd.DataFrame:
    out = frame.copy()
    bucket_ns = bucket_ms * 1_000_000
    out["bucket_ns"] = (out["ts_recv_ns"] // bucket_ns) * bucket_ns
    out["notional"] = out["price"] * out["size"]
    grouped = (
        out.groupby(["bucket_ns", "price", "side"], as_index=False)
        .agg(
            volume=("size", "sum"),
            trade_count=("size", "size"),
            notional=("notional", "sum"),
        )
        .sort_values(["bucket_ns", "price", "side"])
        .reset_index(drop=True)
    )
    grouped["vwap"] = grouped["notional"] / grouped["volume"]
    return grouped[["bucket_ns", "price", "side", "volume", "trade_count", "vwap"]]


def compare_time_price_side_grids(left: pd.DataFrame, right: pd.DataFrame) -> dict[str, float | int]:
    merged = left.merge(right, on=["bucket_ns", "price", "side"], suffixes=("_left", "_right"))
    if merged.empty:
        return {
            "matched_cells": 0,
            "volume_overlap": 0.0,
            "vwap_diff_ticks": math.inf,
            "vwap_similarity": 0.0,
        }
    overlap_num = float(merged[["volume_left", "volume_right"]].min(axis=1).sum())
    overlap_den = float(merged[["volume_left", "volume_right"]].max(axis=1).sum())
    vwap_diff_ticks = float(((merged["vwap_left"] - merged["vwap_right"]).abs() / TICK_SIZE).mean())
    return {
        "matched_cells": int(len(merged)),
        "volume_overlap": 0.0 if overlap_den == 0 else round(overlap_num / overlap_den, 6),
        "vwap_diff_ticks": round(vwap_diff_ticks, 6),
        "vwap_similarity": round(max(0.0, 1.0 - (vwap_diff_ticks / 2.0)), 6),
    }


def _price_rule_ok(price_rule: str, episode_side: int, price: float, last_price: float, start_price: float) -> bool:
    if price_rule == "same_price":
        return price == last_price
    if price_rule == "adjacent_ticks":
        return abs(price - last_price) <= TICK_SIZE + 1e-9
    if price_rule == "price_walk":
        if episode_side > 0:
            return price >= last_price - 1e-9
        return price <= last_price + 1e-9
    raise ValueError(f"Unknown price_rule: {price_rule}")


def _episode_price(vwap_rule: str, start_price: float, last_price: float, notional: float, total_volume: float) -> float:
    if vwap_rule == "first_price":
        return start_price
    if vwap_rule == "last_price":
        return last_price
    if vwap_rule == "volume_weighted":
        return notional / total_volume
    raise ValueError(f"Unknown vwap_rule: {vwap_rule}")


def partition_trades_to_episodes(
    frame: pd.DataFrame,
    window_ms: int,
    max_gap_ms: int,
    price_rule: str,
    vwap_rule: str,
) -> pd.DataFrame:
    trades = frame.sort_values("ts_recv_ns", kind="mergesort").reset_index(drop=True)
    if trades.empty:
        return pd.DataFrame(
            columns=[
                "start_time_ns",
                "end_time_ns",
                "side",
                "total_volume",
                "episode_vwap",
                "episode_price",
                "start_price",
                "end_price",
                "min_price",
                "max_price",
                "levels_crossed",
                "duration_ms",
                "mid_before_episode",
                "episode_effective_spread",
                "trade_count",
            ]
        )

    window_ns = window_ms * 1_000_000
    gap_ns = max_gap_ms * 1_000_000
    rows: list[dict[str, float | int]] = []
    current = None

    def flush_episode(ep: dict[str, float | int]) -> None:
        total_volume = float(ep["total_volume"])
        episode_vwap = float(ep["notional"]) / total_volume
        episode_price = _episode_price(
            vwap_rule=vwap_rule,
            start_price=float(ep["start_price"]),
            last_price=float(ep["end_price"]),
            notional=float(ep["notional"]),
            total_volume=total_volume,
        )
        levels_crossed = int(round((float(ep["max_price"]) - float(ep["min_price"])) / TICK_SIZE)) + 1
        duration_ms = (int(ep["end_time_ns"]) - int(ep["start_time_ns"])) / 1_000_000
        mid_before = float(ep["mid_before_episode"])
        episode_effective_spread = 2.0 * int(ep["side"]) * (episode_price - mid_before)
        rows.append(
            {
                "start_time_ns": int(ep["start_time_ns"]),
                "end_time_ns": int(ep["end_time_ns"]),
                "side": int(ep["side"]),
                "total_volume": total_volume,
                "episode_vwap": episode_vwap,
                "episode_price": episode_price,
                "start_price": float(ep["start_price"]),
                "end_price": float(ep["end_price"]),
                "min_price": float(ep["min_price"]),
                "max_price": float(ep["max_price"]),
                "levels_crossed": levels_crossed,
                "duration_ms": duration_ms,
                "mid_before_episode": mid_before,
                "episode_effective_spread": episode_effective_spread,
                "trade_count": int(ep["trade_count"]),
            }
        )

    for record in trades.to_dict("records"):
        ts = int(record["ts_recv_ns"])
        side = int(record["side"])
        price = float(record["price"])
        size = float(record["size"])
        mid = float(record["mid"])

        if current is None:
            current = {
                "start_time_ns": ts,
                "end_time_ns": ts,
                "side": side,
                "total_volume": size,
                "notional": price * size,
                "start_price": price,
                "end_price": price,
                "min_price": price,
                "max_price": price,
                "mid_before_episode": mid,
                "trade_count": 1,
            }
            continue

        can_join = True
        if side != int(current["side"]):
            can_join = False
        if ts - int(current["end_time_ns"]) > gap_ns:
            can_join = False
        if ts - int(current["start_time_ns"]) > window_ns:
            can_join = False
        if not _price_rule_ok(price_rule, int(current["side"]), price, float(current["end_price"]), float(current["start_price"])):
            can_join = False

        if can_join:
            current["end_time_ns"] = ts
            current["total_volume"] = float(current["total_volume"]) + size
            current["notional"] = float(current["notional"]) + price * size
            current["end_price"] = price
            current["min_price"] = min(float(current["min_price"]), price)
            current["max_price"] = max(float(current["max_price"]), price)
            current["trade_count"] = int(current["trade_count"]) + 1
        else:
            flush_episode(current)
            current = {
                "start_time_ns": ts,
                "end_time_ns": ts,
                "side": side,
                "total_volume": size,
                "notional": price * size,
                "start_price": price,
                "end_price": price,
                "min_price": price,
                "max_price": price,
                "mid_before_episode": mid,
                "trade_count": 1,
            }

    if current is not None:
        flush_episode(current)

    return pd.DataFrame(rows)


def build_episode_bucket_grid(episodes: pd.DataFrame, bucket_ms: int) -> pd.DataFrame:
    out = episodes.copy()
    bucket_ns = bucket_ms * 1_000_000
    out["bucket_ns"] = (out["start_time_ns"] // bucket_ns) * bucket_ns
    out["buy_volume"] = out["total_volume"].where(out["side"] > 0, 0.0)
    out["sell_volume"] = out["total_volume"].where(out["side"] < 0, 0.0)
    grouped = (
        out.groupby(["bucket_ns", "side"], as_index=False)
        .agg(
            total_volume=("total_volume", "sum"),
            buy_volume=("buy_volume", "sum"),
            sell_volume=("sell_volume", "sum"),
            episode_count=("total_volume", "size"),
            episode_notional=("episode_price", lambda s: 0.0),
            vwap_numerator=("episode_price", lambda s: 0.0),
            effective_spread=("episode_effective_spread", "mean"),
        )
    )
    # Replace placeholder VWAP numerator with weighted price sum.
    weighted = (
        out.assign(weighted_price=out["episode_price"] * out["total_volume"])
        .groupby(["bucket_ns", "side"], as_index=False)
        .agg(weighted_price=("weighted_price", "sum"))
    )
    grouped = grouped.drop(columns=["episode_notional", "vwap_numerator"]).merge(weighted, on=["bucket_ns", "side"], how="left")
    grouped["episode_vwap"] = grouped["weighted_price"] / grouped["total_volume"]
    return grouped.drop(columns=["weighted_price"]).sort_values(["bucket_ns", "side"]).reset_index(drop=True)


def compare_episode_buckets(left: pd.DataFrame, right: pd.DataFrame) -> dict[str, float | int]:
    merged = left.merge(right, on=["bucket_ns", "side"], suffixes=("_left", "_right"))
    if merged.empty:
        return {
            "matched_buckets": 0,
            "volume_overlap": 0.0,
            "buy_volume_corr": 0.0,
            "sell_volume_corr": 0.0,
            "vwap_similarity": 0.0,
            "vwap_diff_ticks": math.inf,
            "episode_count_similarity": 0.0,
            "effective_spread_corr": 0.0,
        }
    overlap_num = float(merged[["total_volume_left", "total_volume_right"]].min(axis=1).sum())
    overlap_den = float(merged[["total_volume_left", "total_volume_right"]].max(axis=1).sum())
    vwap_diff_ticks = float(((merged["episode_vwap_left"] - merged["episode_vwap_right"]).abs() / TICK_SIZE).mean())
    episode_count_similarity = 1.0 - float(
        (merged["episode_count_left"] - merged["episode_count_right"]).abs().sum()
        / max((merged["episode_count_left"] + merged["episode_count_right"]).sum(), 1.0)
    )
    return {
        "matched_buckets": int(len(merged)),
        "volume_overlap": 0.0 if overlap_den == 0 else round(overlap_num / overlap_den, 6),
        "buy_volume_corr": _safe_corr(merged["buy_volume_left"], merged["buy_volume_right"]),
        "sell_volume_corr": _safe_corr(merged["sell_volume_left"], merged["sell_volume_right"]),
        "vwap_similarity": round(max(0.0, 1.0 - (vwap_diff_ticks / 2.0)), 6),
        "vwap_diff_ticks": round(vwap_diff_ticks, 6),
        "episode_count_similarity": round(max(0.0, episode_count_similarity), 6),
        "effective_spread_corr": _safe_corr(merged["effective_spread_left"], merged["effective_spread_right"]),
    }


def compute_partition_score(metrics: dict[str, float]) -> float:
    return round(
        0.25 * metrics["volume_overlap"]
        + 0.20 * metrics["buy_volume_corr"]
        + 0.20 * metrics["sell_volume_corr"]
        + 0.15 * metrics["vwap_similarity"]
        + 0.10 * metrics["episode_count_similarity"]
        + 0.10 * metrics["effective_spread_corr"],
        6,
    )


def _safe_corr(left: pd.Series, right: pd.Series) -> float:
    if left.empty or right.empty:
        return 0.0
    if left.nunique(dropna=False) <= 1 and right.nunique(dropna=False) <= 1:
        return 1.0 if left.equals(right) else 0.0
    corr = left.corr(right)
    if corr is None or math.isnan(corr):
        return 0.0
    return round(float(corr), 6)
