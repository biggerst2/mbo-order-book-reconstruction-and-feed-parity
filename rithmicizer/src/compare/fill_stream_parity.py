"""Consolidated fill-stream parity metrics for Databento vs Rithmic.

Given two per-second feature frames (as emitted by
``src.features.feature_runner.generate_feature_frame``) this module computes
per-session and per-day parity metrics:

* ``trade_count`` / ``avg_trade_size`` correlation
* ``signed_volume`` / ``delta_30s`` correlation
* ``trade_sign_acf_1`` / ``_2`` correlation
* ``effective_spread`` correlation
* ``sweep_levels`` correlation and ``sweep_overlap``
* derived ``volume_overlap`` and ``total_volume_ratio`` computed from
  ``trade_count * avg_trade_size``

Plus a per-feature PASS/FAIL verdict against caller-supplied live-readiness
thresholds so the resulting markdown/CSV can be used to show which features
are safe to ship today and which still need work.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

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


DEFAULT_LIVE_READY_THRESHOLDS: dict[str, float] = {
    "trade_count_corr": 0.80,
    "avg_trade_size_corr": 0.70,
    "signed_volume_corr": 0.80,
    "delta_30s_corr": 0.90,
    "trade_sign_acf_1_corr": 0.70,
    "trade_sign_acf_2_corr": 0.70,
    "effective_spread_corr": 0.50,
    "sweep_levels_corr": 0.80,
    "volume_overlap": 0.90,
    "total_volume_ratio_lo": 0.95,
    "total_volume_ratio_hi": 1.05,
}


def _safe_corr(left: pd.Series, right: pd.Series) -> float:
    if left.empty or right.empty:
        return 0.0
    if left.nunique(dropna=False) <= 1 and right.nunique(dropna=False) <= 1:
        return 1.0 if left.equals(right) else 0.0
    corr = left.corr(right)
    if corr is None or math.isnan(corr):
        return 0.0
    return round(float(corr), 6)


def _add_total_volume(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "total_volume" not in out.columns:
        out["total_volume"] = out["trade_count"].astype(float) * out["avg_trade_size"].astype(float)
    return out


def _restrict_to_session(frame: pd.DataFrame, session_name: str, session_window: tuple[str, str]) -> pd.DataFrame:
    if session_name == "rth":
        return frame
    start, end = session_window
    ts = frame["timestamp"]
    if not pd.api.types.is_datetime64_any_dtype(ts):
        ts = pd.to_datetime(ts, utc=True)
    wall = ts.dt.tz_convert("America/New_York").dt.strftime("%H:%M:%S")
    mask = (wall >= start) & (wall < end)
    return frame.loc[mask].reset_index(drop=True)


def compute_session_metrics(
    left: pd.DataFrame,
    right: pd.DataFrame,
) -> dict[str, float | int]:
    """Compute parity metrics for a single (date, session, mode) cell.

    ``left`` and ``right`` are feature frames already restricted to the
    session window. Returns a dict of metric name → value. Returns zeros if
    the intersection is empty.
    """
    left = _add_total_volume(left)
    right = _add_total_volume(right)
    merged = left.merge(right, on="timestamp", suffixes=("_left", "_right"))
    metrics: dict[str, float | int] = {
        "rows_compared": int(len(merged)),
        "left_rows": int(len(left)),
        "right_rows": int(len(right)),
    }
    if merged.empty:
        for feature in FEATURES:
            metrics[f"{feature}_corr"] = 0.0
        metrics.update(
            {
                "sweep_overlap": 0.0,
                "volume_overlap": 0.0,
                "total_volume_left": 0.0,
                "total_volume_right": 0.0,
                "total_volume_ratio": 0.0,
                "feature_corr_mean": 0.0,
            }
        )
        return metrics

    corrs: list[float] = []
    for feature in FEATURES:
        corr = _safe_corr(merged[f"{feature}_left"], merged[f"{feature}_right"])
        metrics[f"{feature}_corr"] = corr
        corrs.append(corr)

    sweep_left = merged["sweep_levels_left"] > 0
    sweep_right = merged["sweep_levels_right"] > 0
    union = int((sweep_left | sweep_right).sum())
    overlap = int((sweep_left & sweep_right).sum())
    metrics["sweep_overlap"] = 1.0 if union == 0 else round(overlap / union, 6)

    vol_left = merged["total_volume_left"].astype(float)
    vol_right = merged["total_volume_right"].astype(float)
    min_sum = float(pd.concat([vol_left, vol_right], axis=1).min(axis=1).sum())
    max_sum = float(pd.concat([vol_left, vol_right], axis=1).max(axis=1).sum())
    metrics["volume_overlap"] = 0.0 if max_sum == 0 else round(min_sum / max_sum, 6)
    total_left = float(vol_left.sum())
    total_right = float(vol_right.sum())
    metrics["total_volume_left"] = round(total_left, 3)
    metrics["total_volume_right"] = round(total_right, 3)
    metrics["total_volume_ratio"] = (
        round(total_left / total_right, 6) if total_right else 0.0
    )
    metrics["feature_corr_mean"] = round(sum(corrs) / len(corrs), 6)
    return metrics


def compute_day_session_rows(
    db_features: pd.DataFrame,
    rith_features: pd.DataFrame,
    date_label: str,
    sessions: dict[str, tuple[str, str]],
    mode: str,
) -> list[dict[str, object]]:
    """Expand metrics across each session window for a single (date, mode)."""
    rows: list[dict[str, object]] = []
    db_ready = db_features.copy()
    rith_ready = rith_features.copy()
    for session_name, window in sessions.items():
        db_session = _restrict_to_session(db_ready, session_name, window)
        rith_session = _restrict_to_session(rith_ready, session_name, window)
        metrics = compute_session_metrics(db_session, rith_session)
        rows.append(
            {
                "date": date_label,
                "mode": mode,
                "session": session_name,
                "session_start": window[0],
                "session_end": window[1],
                **metrics,
            }
        )
    return rows


def apply_live_readiness(
    metrics: dict[str, float],
    thresholds: dict[str, float] | None = None,
) -> dict[str, object]:
    """Return {metric_flag_name: bool} gating per feature vs thresholds."""
    if thresholds is None:
        thresholds = DEFAULT_LIVE_READY_THRESHOLDS
    verdict: dict[str, object] = {}
    for key, floor in thresholds.items():
        if key == "total_volume_ratio_lo":
            continue
        if key == "total_volume_ratio_hi":
            lo = thresholds.get("total_volume_ratio_lo", 0.0)
            hi = floor
            ratio = float(metrics.get("total_volume_ratio", 0.0))
            verdict["total_volume_ratio_pass"] = bool(lo <= ratio <= hi)
            continue
        metric_name = key
        pass_name = key.replace("_corr", "_pass") if key.endswith("_corr") else f"{key}_pass"
        if key == "volume_overlap":
            pass_name = "volume_overlap_pass"
        value = float(metrics.get(metric_name, 0.0))
        verdict[pass_name] = bool(value >= floor)

    pass_keys = [k for k in verdict.keys() if k.endswith("_pass")]
    verdict["day_pass"] = bool(all(verdict[k] for k in pass_keys)) if pass_keys else False
    verdict["pass_count"] = int(sum(1 for k in pass_keys if verdict[k]))
    verdict["check_count"] = int(len(pass_keys))
    return verdict


def build_parity_frame(
    day_rows: Iterable[dict[str, object]],
    thresholds: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Stitch per-day-per-session rows and attach pass/fail verdicts."""
    rows = list(day_rows)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    verdicts: list[dict[str, object]] = []
    for _, r in df.iterrows():
        verdicts.append(apply_live_readiness(r.to_dict(), thresholds))
    v = pd.DataFrame(verdicts)
    out = pd.concat([df.reset_index(drop=True), v.reset_index(drop=True)], axis=1)
    return out


def rollup_by_mode(parity_df: pd.DataFrame, session: str = "rth") -> pd.DataFrame:
    """Aggregate metrics across days for a given session (mean + min)."""
    if parity_df.empty:
        return parity_df
    subset = parity_df[parity_df["session"] == session].copy()
    if subset.empty:
        return subset
    numeric_cols = [c for c in subset.columns if c.endswith("_corr") or c in {
        "volume_overlap", "total_volume_ratio", "sweep_overlap", "feature_corr_mean"
    }]
    group = subset.groupby("mode", as_index=False)
    agg: dict[str, tuple[str, str]] = {}
    for c in numeric_cols:
        agg[f"{c}_mean"] = (c, "mean")
        agg[f"{c}_min"] = (c, "min")
    agg["days"] = ("date", "nunique")
    agg["pass_count_mean"] = ("pass_count", "mean")
    agg["day_pass_rate"] = ("day_pass", "mean")
    rollup = group.agg(**agg).round(6).reset_index(drop=True)
    return rollup


def format_parity_markdown(
    parity_df: pd.DataFrame,
    rollup_df: pd.DataFrame,
    thresholds: dict[str, float] | None = None,
) -> str:
    """Produce a human-readable markdown report."""
    if thresholds is None:
        thresholds = DEFAULT_LIVE_READY_THRESHOLDS
    if parity_df.empty:
        return "# Fill-stream parity audit\n\nNo data.\n"

    days = sorted(parity_df["date"].unique())
    modes = sorted(parity_df["mode"].unique())
    sessions = list(parity_df["session"].unique())

    parts: list[str] = []
    parts.append("# Fill-stream parity audit\n")
    parts.append(
        f"**Days covered:** {len(days)} "
        f"({', '.join(days)})  \n"
        f"**Modes:** {', '.join(modes)}  \n"
        f"**Sessions:** {', '.join(sessions)}\n"
    )

    parts.append("## Live-readiness thresholds\n")
    parts.append(
        "| metric | floor |\n|---|---|\n"
        + "\n".join(
            f"| `{k}` | {v} |"
            for k, v in thresholds.items()
        )
        + "\n"
    )

    parts.append("## Per-day / per-session RTH summary (mode=raw)\n")
    raw_rth = parity_df[(parity_df["mode"] == "raw") & (parity_df["session"] == "rth")].copy()
    if not raw_rth.empty:
        cols = [
            "date", "rows_compared", "trade_count_corr", "avg_trade_size_corr",
            "signed_volume_corr", "delta_30s_corr", "effective_spread_corr",
            "volume_overlap", "total_volume_ratio", "pass_count", "check_count", "day_pass",
        ]
        parts.append(raw_rth[cols].to_markdown(index=False, floatfmt=".4f") + "\n")

    parts.append("## Per-mode rollup (RTH, all days)\n")
    if not rollup_df.empty:
        parts.append(rollup_df.to_markdown(index=False, floatfmt=".4f") + "\n")

    parts.append("## Per-mode / per-session detail\n")
    for mode in modes:
        parts.append(f"### mode = `{mode}`\n")
        sub = parity_df[parity_df["mode"] == mode].copy()
        cols = [
            "date", "session", "rows_compared", "trade_count_corr",
            "signed_volume_corr", "delta_30s_corr", "effective_spread_corr",
            "volume_overlap", "total_volume_ratio", "pass_count", "check_count", "day_pass",
        ]
        parts.append(sub[cols].to_markdown(index=False, floatfmt=".4f") + "\n")

    parts.append("## Verdict\n")
    pass_rate = float(parity_df["day_pass"].mean())
    feature_corr_mean = float(parity_df["feature_corr_mean"].mean())
    parts.append(
        f"* Day-pass rate across (date × mode × session): **{pass_rate:.2%}**  \n"
        f"* Mean `feature_corr_mean`: **{feature_corr_mean:.4f}**  \n"
        f"* Total (date × mode × session) cells: **{len(parity_df)}**\n"
    )

    return "\n".join(parts)


def load_feature_frame(path: str | Path) -> pd.DataFrame:
    """Load a per-second feature parquet and ensure timestamp is tz-aware."""
    df = pd.read_parquet(path)
    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    elif df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize("UTC")
    return df
