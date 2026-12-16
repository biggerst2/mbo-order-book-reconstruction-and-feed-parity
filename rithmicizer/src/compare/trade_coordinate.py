from __future__ import annotations

import math
from datetime import timezone

import pandas as pd


def _safe_corr(left: pd.Series, right: pd.Series) -> float:
    if left.empty or right.empty:
        return 0.0
    if left.nunique(dropna=False) <= 1 and right.nunique(dropna=False) <= 1:
        return 1.0 if left.equals(right) else 0.0
    corr = left.corr(right)
    if corr is None or math.isnan(corr):
        return 0.0
    return round(float(corr), 6)


def metadata_sanity(frame: pd.DataFrame, label: str, tick_size: float) -> dict[str, object]:
    ts = pd.to_datetime(frame["ts_recv_ns"], utc=True, unit="ns")
    ticks = (frame["price"] / tick_size).round().astype("int64")
    return {
        "label": label,
        "rows": int(len(frame)),
        "min_ts_utc": ts.min().isoformat() if len(ts) else None,
        "max_ts_utc": ts.max().isoformat() if len(ts) else None,
        "min_ts_et": ts.dt.tz_convert("America/New_York").min().isoformat() if len(ts) else None,
        "max_ts_et": ts.dt.tz_convert("America/New_York").max().isoformat() if len(ts) else None,
        "min_price": round(float(frame["price"].min()), 6) if len(frame) else None,
        "max_price": round(float(frame["price"].max()), 6) if len(frame) else None,
        "min_tick": int(ticks.min()) if len(ticks) else None,
        "max_tick": int(ticks.max()) if len(ticks) else None,
        "total_volume": round(float(frame["size"].sum()), 6),
    }


def _build_time_bucket_series(frame: pd.DataFrame, bucket_ms: int, lag_ms: int = 0) -> pd.DataFrame:
    out = frame.copy()
    bucket_ns = bucket_ms * 1_000_000
    lag_ns = lag_ms * 1_000_000
    out["bucket_ns"] = ((out["ts_recv_ns"] + lag_ns) // bucket_ns) * bucket_ns
    out["signed_size"] = out["size"] * out["side"]
    grouped = (
        out.groupby("bucket_ns", as_index=False)
        .agg(
            total_volume=("size", "sum"),
            trade_count=("size", "size"),
            signed_volume=("signed_size", "sum"),
        )
        .sort_values("bucket_ns")
        .reset_index(drop=True)
    )
    return grouped


def build_time_only_lag_sweep(left: pd.DataFrame, right: pd.DataFrame, bucket_ms: int, lags_ms: list[int]) -> pd.DataFrame:
    right_bucketed = _build_time_bucket_series(right, bucket_ms=bucket_ms, lag_ms=0)
    rows = []
    for lag_ms in lags_ms:
        left_bucketed = _build_time_bucket_series(left, bucket_ms=bucket_ms, lag_ms=lag_ms)
        merged = left_bucketed.merge(right_bucketed, on="bucket_ns", suffixes=("_left", "_right"))
        if merged.empty:
            rows.append(
                {
                    "lag_ms": lag_ms,
                    "matched_buckets": 0,
                    "total_volume_corr": 0.0,
                    "trade_count_corr": 0.0,
                    "signed_volume_corr": 0.0,
                }
            )
            continue
        rows.append(
            {
                "lag_ms": lag_ms,
                "matched_buckets": int(len(merged)),
                "total_volume_corr": _safe_corr(merged["total_volume_left"], merged["total_volume_right"]),
                "trade_count_corr": _safe_corr(merged["trade_count_left"], merged["trade_count_right"]),
                "signed_volume_corr": _safe_corr(merged["signed_volume_left"], merged["signed_volume_right"]),
            }
        )
    return pd.DataFrame(rows)


def build_lag_drift_by_bucket(
    left: pd.DataFrame,
    right: pd.DataFrame,
    slice_ms: int,
    inner_bucket_ms: int,
    lags_ms: list[int],
    start_ts_ns: int | None = None,
    end_ts_ns: int | None = None,
) -> pd.DataFrame:
    """Per-slice best-lag sweep.

    Splits the time range [start_ts_ns, end_ts_ns) into slices of ``slice_ms``
    milliseconds. For each slice, runs ``build_time_only_lag_sweep`` with
    ``bucket_ms=inner_bucket_ms`` and picks the lag that maximises
    total_volume_corr (ties broken by trade_count_corr then signed_volume_corr).
    Rows without a valid best lag (empty slice on either side) are emitted with
    NaN metrics so the caller can see coverage.
    """
    if start_ts_ns is None:
        start_ts_ns = int(min(left["ts_recv_ns"].min(), right["ts_recv_ns"].min()))
    if end_ts_ns is None:
        end_ts_ns = int(max(left["ts_recv_ns"].max(), right["ts_recv_ns"].max()))

    slice_ns = slice_ms * 1_000_000
    rows: list[dict[str, object]] = []
    slice_start = (start_ts_ns // slice_ns) * slice_ns
    while slice_start < end_ts_ns:
        slice_end = slice_start + slice_ns
        left_slice = left[(left["ts_recv_ns"] >= slice_start) & (left["ts_recv_ns"] < slice_end)]
        right_slice = right[(right["ts_recv_ns"] >= slice_start) & (right["ts_recv_ns"] < slice_end)]
        base = {
            "slice_start_ns": int(slice_start),
            "slice_end_ns": int(slice_end),
            "slice_ms": int(slice_ms),
            "inner_bucket_ms": int(inner_bucket_ms),
            "left_rows": int(len(left_slice)),
            "right_rows": int(len(right_slice)),
        }
        if left_slice.empty or right_slice.empty:
            rows.append({**base, "best_lag_ms": None, "best_total_volume_corr": None,
                         "best_trade_count_corr": None, "best_signed_volume_corr": None,
                         "matched_buckets": 0})
            slice_start = slice_end
            continue
        sweep = build_time_only_lag_sweep(
            left_slice, right_slice, bucket_ms=inner_bucket_ms, lags_ms=lags_ms
        )
        best = sweep.sort_values(
            ["total_volume_corr", "trade_count_corr", "signed_volume_corr"],
            ascending=[False, False, False],
        ).iloc[0]
        rows.append(
            {
                **base,
                "best_lag_ms": int(best["lag_ms"]),
                "best_total_volume_corr": float(best["total_volume_corr"]),
                "best_trade_count_corr": float(best["trade_count_corr"]),
                "best_signed_volume_corr": float(best["signed_volume_corr"]),
                "matched_buckets": int(best["matched_buckets"]),
            }
        )
        slice_start = slice_end

    return pd.DataFrame(rows)


def summarise_lag_policy(lag_drift_df: pd.DataFrame, static_lag_ms: int, tolerance_ms: int) -> dict[str, object]:
    """Decide static-vs-adaptive lag policy based on per-slice best_lag_ms stats."""
    valid = lag_drift_df.dropna(subset=["best_lag_ms"]).copy()
    if valid.empty:
        return {
            "policy": "unknown",
            "reason": "no valid slices",
            "slices_total": int(len(lag_drift_df)),
            "slices_valid": 0,
        }
    best_lags = valid["best_lag_ms"].astype(float)
    mean_lag = float(best_lags.mean())
    median_lag = float(best_lags.median())
    std_lag = float(best_lags.std(ddof=0))
    min_lag = float(best_lags.min())
    max_lag = float(best_lags.max())
    within_tol = float(((best_lags - static_lag_ms).abs() <= tolerance_ms).mean())
    stable = (abs(mean_lag - static_lag_ms) <= tolerance_ms) and (std_lag <= tolerance_ms) and (within_tol >= 0.80)
    return {
        "policy": "static" if stable else "adaptive",
        "static_lag_ms": int(static_lag_ms),
        "tolerance_ms": int(tolerance_ms),
        "mean_best_lag_ms": round(mean_lag, 3),
        "median_best_lag_ms": round(median_lag, 3),
        "std_best_lag_ms": round(std_lag, 3),
        "min_best_lag_ms": round(min_lag, 3),
        "max_best_lag_ms": round(max_lag, 3),
        "frac_within_tolerance": round(within_tol, 6),
        "slices_total": int(len(lag_drift_df)),
        "slices_valid": int(len(valid)),
    }


def build_price_only_overlap(left: pd.DataFrame, right: pd.DataFrame, tick_size: float) -> dict[str, float | int]:
    left_ticks = left.copy()
    right_ticks = right.copy()
    left_ticks["price_tick"] = (left_ticks["price"] / tick_size).round().astype("int64")
    right_ticks["price_tick"] = (right_ticks["price"] / tick_size).round().astype("int64")

    left_grouped = left_ticks.groupby("price_tick", as_index=False).agg(volume=("size", "sum"), trade_count=("size", "size"))
    right_grouped = right_ticks.groupby("price_tick", as_index=False).agg(volume=("size", "sum"), trade_count=("size", "size"))
    merged = left_grouped.merge(right_grouped, on="price_tick", suffixes=("_left", "_right"))
    if merged.empty:
        return {
            "matched_ticks": 0,
            "volume_overlap": 0.0,
            "trade_count_overlap": 0.0,
            "price_distribution_overlap": 0.0,
            "tick_mod_error": 0.0,
        }

    vol_num = float(merged[["volume_left", "volume_right"]].min(axis=1).sum())
    vol_den = float(merged[["volume_left", "volume_right"]].max(axis=1).sum())
    cnt_num = float(merged[["trade_count_left", "trade_count_right"]].min(axis=1).sum())
    cnt_den = float(merged[["trade_count_left", "trade_count_right"]].max(axis=1).sum())
    return {
        "matched_ticks": int(len(merged)),
        "volume_overlap": round(vol_num / vol_den, 6) if vol_den else 0.0,
        "trade_count_overlap": round(cnt_num / cnt_den, 6) if cnt_den else 0.0,
        "price_distribution_overlap": round(vol_num / vol_den, 6) if vol_den else 0.0,
        "tick_mod_error": 0.0,
    }


def build_time_price_grid_overlap(
    left: pd.DataFrame,
    right: pd.DataFrame,
    bucket_ms: int,
    tick_size: float,
    include_side: bool,
) -> dict[str, float | int]:
    bucket_ns = bucket_ms * 1_000_000
    def bucketize(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out["bucket_ns"] = (out["ts_recv_ns"] // bucket_ns) * bucket_ns
        out["price_tick"] = (out["price"] / tick_size).round().astype("int64")
        keys = ["bucket_ns", "price_tick"]
        if include_side:
            keys.append("side")
        return out.groupby(keys, as_index=False).agg(volume=("size", "sum"))

    left_b = bucketize(left)
    right_b = bucketize(right)
    join_keys = ["bucket_ns", "price_tick"] + (["side"] if include_side else [])
    merged = left_b.merge(right_b, on=join_keys, suffixes=("_left", "_right"))
    if merged.empty:
        return {
            "matched_cells": 0,
            "volume_overlap": 0.0,
        }
    num = float(merged[["volume_left", "volume_right"]].min(axis=1).sum())
    den = float(merged[["volume_left", "volume_right"]].max(axis=1).sum())
    return {
        "matched_cells": int(len(merged)),
        "volume_overlap": round(num / den, 6) if den else 0.0,
    }
