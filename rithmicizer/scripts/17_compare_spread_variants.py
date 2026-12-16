"""Compare three effective-spread candidates on canonical v4 against Rithmic.

Canonical v4 carries three mid snapshots per execution:
  * pre_mid          — BBO at the record itself (fill-level)
  * cluster_pre_mid  — BBO captured at the start of the F_LAST cluster
  * stable_mid       — post-BBO of the previous cluster's last record

The hypothesis from the architecture review: Rithmic's trade prints usually
carry a quote snapshot aligned with *cluster-start* or the quiet *stable*
quote just before the event, not the jittery per-record fill-level BBO.

This script computes effective_spread = 2 * aggressor_side * (trade_price - X)
for each of the three mid candidates, bucket-means at 1s on event_ts, and
correlates against the ``effective_spread`` column in the Rithmic feature
parquet (which is already a 1s bucket mean).

Emits:
  * spread_variant_comparison.csv — per-candidate corr + stats
  * spread_variant_comparison.md  — human-readable summary

Usage:
    python scripts/17_compare_spread_variants.py \\
        --canonical-v4 data/canonical/db_20260415_rth_v4.parquet \\
        --rith-features data/mode_features/rith_20260415_rth/raw.parquet \\
        --date-label 2026-04-15 \\
        --output-dir reports/spread_variants_20260415
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd


TICK_SIZE = 0.25


def _safe_corr(left: pd.Series, right: pd.Series) -> float:
    if left.empty or right.empty:
        return 0.0
    if left.nunique(dropna=False) <= 1 and right.nunique(dropna=False) <= 1:
        return 1.0 if left.equals(right) else 0.0
    c = left.corr(right)
    if c is None or math.isnan(c):
        return 0.0
    return round(float(c), 6)


def _valid_mid(series: pd.Series) -> pd.Series:
    return series.where(series > 0, math.nan)


def bucket_mean(frame: pd.DataFrame, mid_col: str, bucket_ms: int = 1000) -> pd.DataFrame:
    """Compute per-bucket mean effective_spread using ``mid_col`` as pre-mid."""
    df = frame.copy()
    df = df[df["book_valid"] | df["book_valid"].isna()].copy()
    df["mid_use"] = _valid_mid(df[mid_col].astype(float))
    df = df.dropna(subset=["mid_use"]).copy()
    df["effective_spread_per_fill"] = 2.0 * df["aggressor_side"].astype(float) * (
        df["trade_price"].astype(float) - df["mid_use"]
    )
    bucket_ns = bucket_ms * 1_000_000
    df["bucket_ns"] = (df["event_ts_ns"].astype("int64") // bucket_ns) * bucket_ns
    grouped = (
        df.groupby("bucket_ns", as_index=False)
        .agg(effective_spread=("effective_spread_per_fill", "mean"),
             count=("effective_spread_per_fill", "size"))
        .sort_values("bucket_ns")
        .reset_index(drop=True)
    )
    grouped["timestamp"] = pd.to_datetime(grouped["bucket_ns"], utc=True, unit="ns")
    return grouped[["timestamp", "effective_spread", "count"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--canonical-v4", required=True)
    parser.add_argument("--rith-features", required=True)
    parser.add_argument("--date-label", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bucket-ms", type=int, default=1000)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    v4 = pd.read_parquet(args.canonical_v4)
    rith = pd.read_parquet(args.rith_features)
    if not pd.api.types.is_datetime64_any_dtype(rith["timestamp"]):
        rith["timestamp"] = pd.to_datetime(rith["timestamp"], utc=True)
    elif rith["timestamp"].dt.tz is None:
        rith["timestamp"] = rith["timestamp"].dt.tz_localize("UTC")

    # Also synthesise a few derived candidates so we can see the whole
    # pre/post/cluster spectrum on one table.
    v4["mid_pre_post_avg"] = (v4["pre_mid"].astype(float) + v4["post_mid"].astype(float)) / 2.0
    variants = {
        "pre_mid": "pre_mid",
        "post_mid": "post_mid",
        "pre_post_avg_mid": "mid_pre_post_avg",
        "cluster_pre_mid": "cluster_pre_mid",
        "stable_mid": "stable_mid",
    }

    rows = []
    rith_subset = rith[["timestamp", "effective_spread"]].rename(
        columns={"effective_spread": "effective_spread_rith"}
    )
    for label, mid_col in variants.items():
        b = bucket_mean(v4, mid_col, bucket_ms=args.bucket_ms).rename(
            columns={"effective_spread": "effective_spread_db"}
        )
        merged = b.merge(rith_subset, on="timestamp")
        corr = _safe_corr(merged["effective_spread_db"], merged["effective_spread_rith"])
        mae = float((merged["effective_spread_db"] - merged["effective_spread_rith"]).abs().mean()) if len(merged) else float("nan")
        mean_db = float(merged["effective_spread_db"].mean()) if len(merged) else float("nan")
        mean_rith = float(merged["effective_spread_rith"].mean()) if len(merged) else float("nan")
        rows.append({
            "date": args.date_label,
            "variant": label,
            "mid_column": mid_col,
            "bucket_ms": args.bucket_ms,
            "matched_buckets": int(len(merged)),
            "db_rows": int(len(b)),
            "rith_rows": int(len(rith)),
            "effective_spread_corr": corr,
            "mae": round(mae, 6),
            "mean_db": round(mean_db, 6),
            "mean_rith": round(mean_rith, 6),
        })

    df = pd.DataFrame(rows)
    csv_path = out_dir / "spread_variant_comparison.csv"
    md_path = out_dir / "spread_variant_comparison.md"
    df.to_csv(csv_path, index=False)

    lines = [f"# Spread variant comparison — {args.date_label}\n"]
    lines.append(f"**Bucket:** {args.bucket_ms}ms on `event_ts_ns`\n")
    lines.append(df.to_markdown(index=False, floatfmt=".6f"))
    lines.append("")
    winner = df.sort_values("effective_spread_corr", ascending=False).iloc[0]
    lines.append(
        f"\n**Best candidate:** `{winner['variant']}` with corr "
        f"**{winner['effective_spread_corr']:.4f}** "
        f"(MAE {winner['mae']:.4f}, db-mean {winner['mean_db']:.4f} vs "
        f"rith-mean {winner['mean_rith']:.4f}).\n"
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(df.to_string(index=False))
    print(f"\nwrote {csv_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
