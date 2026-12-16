from __future__ import annotations

import math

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


def _bucket_es(
    frame: pd.DataFrame,
    *,
    ts_col: str,
    price_col: str,
    side_col: str,
    mid_col: str,
    bucket_ms: int,
) -> pd.DataFrame:
    df = frame.copy()
    df = df[df[mid_col].astype(float) > 0].copy()
    df["es"] = 2.0 * df[side_col].astype(float) * (df[price_col].astype(float) - df[mid_col].astype(float))
    bucket_ns = bucket_ms * 1_000_000
    df["bucket_ns"] = (pd.to_numeric(df[ts_col], errors="coerce").astype("int64") // bucket_ns) * bucket_ns
    return (
        df.groupby("bucket_ns", as_index=False)
        .agg(es=("es", "mean"), count=("es", "size"))
        .sort_values("bucket_ns", kind="mergesort")
        .reset_index(drop=True)
    )


def compare_es_variants(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    reference_mid_cols: list[str],
    candidate_mid_cols: list[str],
    reference_ts_col: str = "event_ts_ns",
    reference_price_col: str = "trade_price",
    reference_side_col: str = "aggressor_side",
    candidate_ts_col: str = "trade_ts_ns",
    candidate_price_col: str = "price",
    candidate_side_col: str = "side",
    bucket_ms: int = 1000,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for reference_mid_col in reference_mid_cols:
        ref_b = _bucket_es(
            reference,
            ts_col=reference_ts_col,
            price_col=reference_price_col,
            side_col=reference_side_col,
            mid_col=reference_mid_col,
            bucket_ms=bucket_ms,
        )
        for candidate_mid_col in candidate_mid_cols:
            cand_b = _bucket_es(
                candidate,
                ts_col=candidate_ts_col,
                price_col=candidate_price_col,
                side_col=candidate_side_col,
                mid_col=candidate_mid_col,
                bucket_ms=bucket_ms,
            )
            merged = ref_b.merge(cand_b, on="bucket_ns", suffixes=("_ref", "_cand"))
            if merged.empty:
                corr = 0.0
                mae = 0.0
                ratio = math.nan
            else:
                corr = _safe_corr(merged["es_ref"], merged["es_cand"])
                mae = round(float((merged["es_ref"] - merged["es_cand"]).abs().mean()), 6)
                mean_ref = float(merged["es_ref"].mean())
                mean_cand = float(merged["es_cand"].mean())
                ratio = round(mean_ref / mean_cand, 6) if mean_cand not in {0.0, -0.0} else math.nan
            rows.append(
                {
                    "reference_mid_col": reference_mid_col,
                    "candidate_mid_col": candidate_mid_col,
                    "matched_buckets": int(len(merged)),
                    "effective_spread_corr": corr,
                    "effective_spread_mae": mae,
                    "mean_ratio_ref_over_cand": ratio,
                }
            )
    return pd.DataFrame(rows)
