from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from compare.order_event_parity import (
    build_databento_bucket_features,
    build_rithmic_canonical_v5_bucket_features,
    build_rithmic_shadow_bucket_features,
    compare_bucket_features,
    load_databento_action_frame,
    load_rithmic_shadow_frames,
)


def _parse_bucket_values(bucket_values: str) -> list[int]:
    return [int(part.strip()) for part in bucket_values.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-input", required=True)
    parser.add_argument("--db-symbol")
    parser.add_argument("--rith-input", required=True)
    parser.add_argument("--rith-format", choices=["shadow_mbo", "canonical_v5"], default="shadow_mbo")
    parser.add_argument("--rith-trades")
    parser.add_argument("--start-ts")
    parser.add_argument("--end-ts")
    parser.add_argument("--coordinate-fix-json")
    parser.add_argument("--bucket-ms", default="1000,5000,30000")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lag_ms = 0
    if args.coordinate_fix_json:
        lag_ms = int(json.loads(Path(args.coordinate_fix_json).read_text(encoding="utf-8")).get("lag_ms", 0))

    db_frame = load_databento_action_frame(
        args.db_input,
        symbol=args.db_symbol,
        start_ts=args.start_ts,
        end_ts=args.end_ts,
    )

    if args.rith_format == "shadow_mbo":
        rith_mbo, rith_trades = load_rithmic_shadow_frames(
            args.rith_input,
            args.rith_trades,
            start_ts=args.start_ts,
            end_ts=args.end_ts,
        )
    else:
        rith_canonical = pd.read_parquet(args.rith_input)
        if args.start_ts or args.end_ts:
            timestamps = pd.to_datetime(pd.to_numeric(rith_canonical["event_ts_ns"], errors="coerce").fillna(0).astype("int64"), utc=True, unit="ns")
            if args.start_ts:
                rith_canonical = rith_canonical[timestamps >= pd.Timestamp(args.start_ts, tz="UTC")]
                timestamps = timestamps.loc[rith_canonical.index]
            if args.end_ts:
                rith_canonical = rith_canonical[timestamps < pd.Timestamp(args.end_ts, tz="UTC")]
        rith_mbo = None
        rith_trades = None

    summary_rows: list[dict[str, float]] = []
    for bucket_ms in _parse_bucket_values(args.bucket_ms):
        db_bucketed = build_databento_bucket_features(db_frame, bucket_ms=bucket_ms, lag_ms=lag_ms)
        if args.rith_format == "shadow_mbo":
            rith_bucketed = build_rithmic_shadow_bucket_features(rith_mbo, rith_trades, bucket_ms=bucket_ms)
        else:
            rith_bucketed = build_rithmic_canonical_v5_bucket_features(rith_canonical, bucket_ms=bucket_ms)

        merged = db_bucketed.merge(rith_bucketed, on="timestamp", how="outer", suffixes=("_db", "_rith")).sort_values("timestamp").fillna(0.0)
        merged.to_csv(out_dir / f"order_event_parity_{bucket_ms}ms_buckets.csv", index=False)
        summary_rows.append(compare_bucket_features(db_bucketed, rith_bucketed, bucket_ms=bucket_ms))

    summary = pd.DataFrame(summary_rows).sort_values("bucket_ms").reset_index(drop=True)
    summary_path = out_dir / "order_event_parity_summary.csv"
    summary.to_csv(summary_path, index=False)

    print(summary.to_string(index=False))
    print(f"\nwrote {summary_path}")


if __name__ == "__main__":
    main()
