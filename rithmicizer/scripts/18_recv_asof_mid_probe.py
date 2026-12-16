"""Probe: what if DB trades used Rithmic's quote-asof strategy?

Rithmic pairs each trade print with the LAST BBO observed at or before the
trade's ``ts_recv`` via ``pd.merge_asof(direction='backward')``. In contrast
the canonical v4 builder snapshots BBO at ``ts_event`` — the moment the
matching engine emitted the record.

If Rithmic's per-trade BBO systematically lags by ~N ms vs event time, that
would show up as a lower measured effective spread for a fill-pre_mid
definition, and a higher (post-quote-lag) measured spread for a
recv-asof-backward definition. This script builds a DB quote-update stream
from the DBN and joins it back onto v4 trade rows to measure that directly.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd

from rithmicizer_io import build_databento_quote_updates, load_databento_mbo_file


def _safe_corr(left: pd.Series, right: pd.Series) -> float:
    if left.empty or right.empty:
        return 0.0
    if left.nunique(dropna=False) <= 1 and right.nunique(dropna=False) <= 1:
        return 1.0 if left.equals(right) else 0.0
    c = left.corr(right)
    if c is None or math.isnan(c):
        return 0.0
    return round(float(c), 6)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dbn-input", required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--canonical-v4", required=True)
    parser.add_argument("--rith-features", required=True)
    parser.add_argument("--date-label", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bucket-ms", type=int, default=1000)
    parser.add_argument("--end-ts")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build the DB quote-update stream (book-changing events with best bid/ask).
    raw = load_databento_mbo_file(args.dbn_input, symbol=args.symbol, end_ts=args.end_ts)
    quotes = build_databento_quote_updates(raw)
    quotes = quotes.rename(columns={"best_bid": "q_bid", "best_ask": "q_ask"})
    quotes = quotes[(quotes["q_bid"] > 0) & (quotes["q_ask"] > 0)].copy()
    quotes = quotes.sort_values("ts_recv_ns", kind="mergesort").reset_index(drop=True)

    v4 = pd.read_parquet(args.canonical_v4)
    v4 = v4.sort_values("recv_ts_ns", kind="mergesort").reset_index(drop=True)

    merged = pd.merge_asof(
        v4[["event_ts_ns", "recv_ts_ns", "aggressor_side", "trade_price", "pre_mid", "cluster_pre_mid", "stable_mid"]],
        quotes[["ts_recv_ns", "q_bid", "q_ask"]],
        left_on="recv_ts_ns",
        right_on="ts_recv_ns",
        direction="backward",
    )
    merged["asof_mid"] = (merged["q_bid"] + merged["q_ask"]) / 2.0
    merged["asof_mid"] = merged["asof_mid"].where(merged["asof_mid"] > 0)

    rith = pd.read_parquet(args.rith_features)
    if not pd.api.types.is_datetime64_any_dtype(rith["timestamp"]):
        rith["timestamp"] = pd.to_datetime(rith["timestamp"], utc=True)
    elif rith["timestamp"].dt.tz is None:
        rith["timestamp"] = rith["timestamp"].dt.tz_localize("UTC")
    rith = rith[["timestamp", "effective_spread"]].rename(
        columns={"effective_spread": "effective_spread_rith"}
    )

    variants = {
        "pre_mid":         "pre_mid",
        "cluster_pre_mid": "cluster_pre_mid",
        "stable_mid":      "stable_mid",
        "recv_asof_mid":   "asof_mid",
    }
    bucket_ns = args.bucket_ms * 1_000_000
    merged["bucket_ns"] = (merged["event_ts_ns"].astype("int64") // bucket_ns) * bucket_ns

    rows = []
    for label, mid_col in variants.items():
        mid_series = merged[mid_col].astype(float).where(merged[mid_col].astype(float) > 0)
        side_series = merged["aggressor_side"].astype(float)
        price_series = merged["trade_price"].astype(float)
        es_per_fill = 2.0 * side_series * (price_series - mid_series)
        df = pd.DataFrame({"bucket_ns": merged["bucket_ns"], "es": es_per_fill}).dropna()
        g = df.groupby("bucket_ns", as_index=False).agg(es_db=("es", "mean"))
        g["timestamp"] = pd.to_datetime(g["bucket_ns"], utc=True, unit="ns")
        m = g.merge(rith, on="timestamp")
        corr = _safe_corr(m["es_db"], m["effective_spread_rith"])
        mae = float((m["es_db"] - m["effective_spread_rith"]).abs().mean()) if len(m) else float("nan")
        mean_db = float(m["es_db"].mean()) if len(m) else float("nan")
        mean_rith = float(m["effective_spread_rith"].mean()) if len(m) else float("nan")
        rows.append({
            "date": args.date_label,
            "variant": label,
            "mid_column": mid_col,
            "bucket_ms": args.bucket_ms,
            "matched_buckets": int(len(m)),
            "effective_spread_corr": corr,
            "mae": round(mae, 6),
            "mean_db": round(mean_db, 6),
            "mean_rith": round(mean_rith, 6),
        })

    df_out = pd.DataFrame(rows)
    csv_path = out_dir / "recv_asof_mid_probe.csv"
    md_path = out_dir / "recv_asof_mid_probe.md"
    df_out.to_csv(csv_path, index=False)

    lines = [f"# recv_asof mid probe — {args.date_label}\n"]
    lines.append(f"Compares four DB-side pre-mid definitions against Rithmic's per-1s "
                 f"effective_spread. If `recv_asof_mid` wins, Rithmic's feature "
                 f"definition is using a capture-time BBO, not an event-time BBO.\n")
    lines.append(df_out.to_markdown(index=False, floatfmt=".6f"))
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(df_out.to_string(index=False))
    print(f"\nwrote {csv_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
