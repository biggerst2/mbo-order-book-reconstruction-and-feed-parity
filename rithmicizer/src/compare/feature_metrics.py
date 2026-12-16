import math

import pandas as pd


FEATURES = [
    "trade_count",
    "avg_trade_size",
    "signed_volume",
    "delta_30s",
    "trade_sign_acf_1",
    "trade_sign_acf_2",
    "effective_spread",
    "sweep_levels",
]


def _safe_corr(left: pd.Series, right: pd.Series) -> float:
    if left.nunique(dropna=False) <= 1 and right.nunique(dropna=False) <= 1:
        return 1.0 if left.equals(right) else 0.0
    corr = left.corr(right)
    if corr is None or math.isnan(corr):
        return 0.0
    return round(float(corr), 6)


def compare_feature_frames(left: pd.DataFrame, right: pd.DataFrame) -> dict:
    merged = left.merge(right, on="timestamp", suffixes=("_left", "_right"))
    metrics = {"rows_compared": int(len(merged))}
    corrs = []
    for feature in FEATURES:
        corr = _safe_corr(merged[f"{feature}_left"], merged[f"{feature}_right"])
        metrics[f"{feature}_corr"] = corr
        corrs.append(corr)
    sweep_left = merged["sweep_levels_left"] > 0
    sweep_right = merged["sweep_levels_right"] > 0
    union = int((sweep_left | sweep_right).sum())
    overlap = int((sweep_left & sweep_right).sum())
    metrics["sweep_overlap"] = 1.0 if union == 0 else round(overlap / union, 6)
    metrics["feature_corr_mean"] = round(sum(corrs) / len(corrs), 6)
    return metrics
