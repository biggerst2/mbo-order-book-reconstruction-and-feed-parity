"""Feed-neutral effective-spread comparison on canonical v4.

Both DB (F rows only) and Rithmic (T rows) produce the same 38-column
canonical schema with pre/cluster/stable mid snapshots. This script bins
each side's per-execution effective_spread at 1s on event_ts and computes
the cross-feed correlation for each mid candidate. Unlike scripts/17 which
compared against Rithmic's *legacy* feature_runner ES, here both sides use
the same ES definition and only the mid snapshot varies.

Usage:
    python scripts/20_feed_neutral_es_compare.py \\
        --db-v4   data/canonical/db_20260415_rth_v4.parquet \\
        --rith-v4 data/canonical/rith_20260415_rth_v4.parquet \\
        --date-label 2026-04-15 \\
        --output-dir reports/feed_neutral_es_20260415
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd


def _safe_corr(left: pd.Series, right: pd.Series) -> float:
    if left.empty or right.empty:
        return 0.0
    if left.nunique(dropna=False) <= 1 and right.nunique(dropna=False) <= 1:
        return 1.0 if left.equals(right) else 0.0
    c = left.corr(right)
    if c is None or math.isnan(c):
        return 0.0
    return round(float(c), 6)


def _bucket_es(frame: pd.DataFrame, mid_col: str, bucket_ms: int) -> pd.DataFrame:
    df = frame.copy()
    df = df[df["book_valid"].astype(bool)]
    mid = df[mid_col].astype(float).where(df[mid_col].astype(float) > 0)
    df = df.assign(mid_use=mid).dropna(subset=["mid_use"])
    df["es"] = 2.0 * df["aggressor_side"].astype(float) * (df["trade_price"].astype(float) - df["mid_use"])
    bucket_ns = bucket_ms * 1_000_000
    df["bucket_ns"] = (df["event_ts_ns"].astype("int64") // bucket_ns) * bucket_ns
    grouped = (
        df.groupby("bucket_ns", as_index=False)
        .agg(es=("es", "mean"), count=("es", "size"))
        .sort_values("bucket_ns")
        .reset_index(drop=True)
    )
    grouped["timestamp"] = pd.to_datetime(grouped["bucket_ns"], utc=True, unit="ns")
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-v4", required=True)
    parser.add_argument("--rith-v4", required=True)
    parser.add_argument("--date-label", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bucket-ms", type=int, default=1000)
    parser.add_argument("--db-rows", choices=["F", "T", "all"], default="F",
                        help="Which DB rows to use. F=atomic fills (matches Rithmic print "
                             "granularity). T=aggregate prints. all=both.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    db = pd.read_parquet(args.db_v4)
    if args.db_rows != "all":
        db = db[db["action"] == args.db_rows].reset_index(drop=True)
    rith = pd.read_parquet(args.rith_v4)
    # Rithmic is T-only by construction.

    variants = ["pre_mid", "cluster_pre_mid", "stable_mid"]
    rows = []
    for v in variants:
        db_b = _bucket_es(db, v, args.bucket_ms)
        rith_b = _bucket_es(rith, v, args.bucket_ms)
        merged = db_b.merge(rith_b, on="timestamp", suffixes=("_db", "_rith"))
        corr = _safe_corr(merged["es_db"], merged["es_rith"])
        mae = float((merged["es_db"] - merged["es_rith"]).abs().mean()) if len(merged) else float("nan")
        mean_db = float(merged["es_db"].mean()) if len(merged) else float("nan")
        mean_rith = float(merged["es_rith"].mean()) if len(merged) else float("nan")
        rows.append({
            "date": args.date_label,
            "mid_variant": v,
            "bucket_ms": args.bucket_ms,
            "db_rows_used": args.db_rows,
            "matched_buckets": int(len(merged)),
            "db_1s_rows": int(len(db_b)),
            "rith_1s_rows": int(len(rith_b)),
            "effective_spread_corr": corr,
            "mae": round(mae, 6),
            "mean_db": round(mean_db, 6),
            "mean_rith": round(mean_rith, 6),
            "mean_ratio_db_over_rith": round(mean_db / mean_rith, 6) if mean_rith else float("nan"),
        })

    df = pd.DataFrame(rows)
    csv_path = out_dir / "feed_neutral_es_comparison.csv"
    md_path = out_dir / "feed_neutral_es_comparison.md"
    df.to_csv(csv_path, index=False)

    winner = df.sort_values("effective_spread_corr", ascending=False).iloc[0]
    lines = [f"# Feed-neutral ES comparison — {args.date_label}\n"]
    lines.append(
        f"Both DB and Rithmic canonical v4 use identical ES definition "
        f"`2 * aggressor_side * (trade_price - <mid>)`. Only the mid snapshot "
        f"varies. DB rows filtered to: `{args.db_rows}`. Bucket: {args.bucket_ms}ms "
        f"on `event_ts_ns`.\n"
    )
    lines.append(df.to_markdown(index=False, floatfmt=".6f"))
    lines.append(
        f"\n\n**Best mid variant:** `{winner['mid_variant']}` corr "
        f"**{winner['effective_spread_corr']:.4f}** "
        f"(DB mean {winner['mean_db']:.4f} / Rith mean {winner['mean_rith']:.4f}, "
        f"ratio {winner['mean_ratio_db_over_rith']:.4f}, MAE {winner['mae']:.4f}).\n"
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(df.to_string(index=False))
    print(f"\nwrote {csv_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
