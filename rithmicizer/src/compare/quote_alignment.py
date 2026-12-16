from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import yaml


DEFAULT_LAG_MS = [-10, -5, 0, 5, 10]


def compute_effective_spread(frame: pd.DataFrame, bid_col: str, ask_col: str) -> pd.Series:
    mid = (frame[bid_col] + frame[ask_col]) / 2.0
    return 2.0 * frame["side"] * (frame["price"] - mid)


def summarize_trade_metrics(frame: pd.DataFrame, bin_size: str = "100ms") -> pd.DataFrame:
    df = frame.copy()
    if "mid" not in df.columns:
        df["mid"] = (df["best_bid"] + df["best_ask"]) / 2.0
    if "spread" not in df.columns:
        df["spread"] = df["best_ask"] - df["best_bid"]
    if "effective_spread" not in df.columns:
        df["effective_spread"] = compute_effective_spread(df, "best_bid", "best_ask")
    df["timestamp"] = pd.to_datetime(df["timestamp_ns"], utc=True, unit="ns").dt.floor(bin_size)
    grouped = (
        df.groupby("timestamp", as_index=False)
        .agg(
            effective_spread=("effective_spread", "mean"),
            spread=("spread", "mean"),
            mid=("mid", "mean"),
            best_bid=("best_bid", "mean"),
            best_ask=("best_ask", "mean"),
            side_mean=("side", "mean"),
        )
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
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


def _side_match(left: pd.Series, right: pd.Series) -> float:
    left_sign = left.apply(lambda x: 0 if x == 0 else (1 if x > 0 else -1))
    right_sign = right.apply(lambda x: 0 if x == 0 else (1 if x > 0 else -1))
    return round(float((left_sign == right_sign).mean()), 6)


def compare_metric_frames(left: pd.DataFrame, right: pd.DataFrame) -> dict[str, float | int]:
    merged = left.merge(right, on="timestamp", suffixes=("_left", "_right"))
    if merged.empty:
        return {
            "rows_compared": 0,
            "effective_spread_corr": 0.0,
            "effective_spread_mae": 0.0,
            "spread_corr": 0.0,
            "mid_corr": 0.0,
            "bid_corr": 0.0,
            "ask_corr": 0.0,
            "side_match": 0.0,
        }
    return {
        "rows_compared": int(len(merged)),
        "effective_spread_corr": _safe_corr(merged["effective_spread_left"], merged["effective_spread_right"]),
        "effective_spread_mae": round(
            float((merged["effective_spread_left"] - merged["effective_spread_right"]).abs().mean()), 6
        ),
        "spread_corr": _safe_corr(merged["spread_left"], merged["spread_right"]),
        "mid_corr": _safe_corr(merged["mid_left"], merged["mid_right"]),
        "bid_corr": _safe_corr(merged["best_bid_left"], merged["best_bid_right"]),
        "ask_corr": _safe_corr(merged["best_ask_left"], merged["best_ask_right"]),
        "side_match": _side_match(merged["side_mean_left"], merged["side_mean_right"]),
    }


def build_variant_frame(
    db_trade_quotes: pd.DataFrame,
    db_quote_updates: pd.DataFrame,
    variant: str,
) -> pd.DataFrame:
    direct_map = {
        "pre_mid_ts_event": ("ts_event_ns", "pre"),
        "pre_mid_ts_recv": ("ts_recv_ns", "pre"),
        "post_mid_ts_event": ("ts_event_ns", "post"),
        "post_mid_ts_recv": ("ts_recv_ns", "post"),
    }
    if variant in direct_map:
        ts_col, phase = direct_map[variant]
        if phase == "pre":
            bid_col = "pre_best_bid" if "pre_best_bid" in db_trade_quotes.columns else "best_bid"
            ask_col = "pre_best_ask" if "pre_best_ask" in db_trade_quotes.columns else "best_ask"
            out = db_trade_quotes[[ts_col, "price", "size", "side", bid_col, ask_col]].rename(
                columns={ts_col: "timestamp_ns", bid_col: "best_bid", ask_col: "best_ask"}
            )
        elif "post_best_bid" in db_trade_quotes.columns and "post_best_ask" in db_trade_quotes.columns:
            out = db_trade_quotes[[ts_col, "price", "size", "side", "post_best_bid", "post_best_ask"]].rename(
                columns={ts_col: "timestamp_ns", "post_best_bid": "best_bid", "post_best_ask": "best_ask"}
            )
        else:
            trades = db_trade_quotes[[ts_col, "price", "size", "side"]].rename(columns={ts_col: "timestamp_ns"})
            quotes = db_quote_updates.rename(columns={ts_col: "timestamp_ns"}).sort_values("timestamp_ns", kind="mergesort")
            trades = trades.sort_values("timestamp_ns", kind="mergesort")
            merged = pd.merge_asof(
                trades,
                quotes[["timestamp_ns", "best_bid", "best_ask"]],
                on="timestamp_ns",
                direction="forward",
            ).dropna(subset=["best_bid", "best_ask"])
            out = merged
    else:
        trades = db_trade_quotes[["ts_event_ns", "ts_recv_ns", "price", "size", "side"]].copy()
        quotes = db_quote_updates.copy()
        join_ts = "ts_recv_ns"
        shifted_trades = trades.copy()
        direction = "nearest" if variant.startswith("nearest_mid_") else "backward"
        tolerance = None
        allow_exact_matches = True

        if variant == "eff_nearest_mid_1ms":
            tolerance = 1_000_000
        elif variant == "eff_nearest_mid_5ms":
            tolerance = 5_000_000
        elif variant.startswith("eff_lag_"):
            lag_ms = int(variant.removeprefix("eff_lag_").removesuffix("ms"))
            shifted_trades[join_ts] = shifted_trades[join_ts] + lag_ms * 1_000_000
        else:
            raise ValueError(f"Unknown variant: {variant}")

        shifted_trades = shifted_trades.sort_values(join_ts, kind="mergesort").reset_index(drop=True)
        quotes = quotes.sort_values(join_ts, kind="mergesort").reset_index(drop=True)
        merged = pd.merge_asof(
            shifted_trades,
            quotes[[join_ts, "best_bid", "best_ask"]],
            on=join_ts,
            direction=direction,
            tolerance=tolerance,
            allow_exact_matches=allow_exact_matches,
        ).dropna(subset=["best_bid", "best_ask"])
        out = merged.rename(columns={"ts_recv_ns": "timestamp_ns"})
        out = out[["timestamp_ns", "price", "size", "side", "best_bid", "best_ask"]]

    out["mid"] = (out["best_bid"] + out["best_ask"]) / 2.0
    out["spread"] = out["best_ask"] - out["best_bid"]
    out["effective_spread"] = compute_effective_spread(out, "best_bid", "best_ask")
    return out.sort_values("timestamp_ns", kind="mergesort").reset_index(drop=True)


def build_rithmic_target_frame(rith_trade_quotes: pd.DataFrame) -> pd.DataFrame:
    out = rith_trade_quotes.rename(columns={"ts_recv_ns": "timestamp_ns"}).copy()
    out["mid"] = (out["best_bid"] + out["best_ask"]) / 2.0
    out["spread"] = out["best_ask"] - out["best_bid"]
    out["effective_spread"] = compute_effective_spread(out, "best_bid", "best_ask")
    return out[["timestamp_ns", "price", "size", "side", "best_bid", "best_ask", "mid", "spread", "effective_spread"]]


def load_sessions(config_path: str | Path) -> dict[str, tuple[str, str]]:
    with open(config_path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)["sessions"]
    sessions: dict[str, tuple[str, str]] = {}
    for name, config in raw.items():
        if "start" in config and "end" in config:
            sessions[name] = (config["start"], config["end"])
    return sessions


def filter_session(frame: pd.DataFrame, session_name: str, session_window: tuple[str, str]) -> pd.DataFrame:
    if session_name == "rth":
        return frame
    start, end = session_window
    if "timestamp_ns" in frame.columns:
        ts = pd.to_datetime(frame["timestamp_ns"], utc=True, unit="ns").dt.tz_convert("America/New_York")
    else:
        ts = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert("America/New_York")
    wall = ts.dt.strftime("%H:%M:%S")
    mask = (wall >= start) & (wall < end)
    return frame.loc[mask].reset_index(drop=True)
