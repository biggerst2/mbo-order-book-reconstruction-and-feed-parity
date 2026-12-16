import argparse
import json
from pathlib import Path
import sys

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from compare.trade_coordinate import (
    build_lag_drift_by_bucket,
    summarise_lag_policy,
)


DEFAULT_LAGS_MS = [-5_000, -2_000, -1_000, -500, -250, -100, -50, -10, 0,
                   10, 50, 100, 250, 500, 750, 900, 1_000, 1_100, 1_250,
                   1_500, 2_000, 5_000]
DEFAULT_SLICE_WINDOWS_MIN = [5, 15, 30]
DEFAULT_INNER_BUCKET_MS = 1000
DEFAULT_STATIC_LAG_MS = 1000
DEFAULT_TOLERANCE_MS = 250


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-parquet", required=True,
                        help="Path to cached DB frame (db_t_native.parquet)")
    parser.add_argument("--rith-parquet", required=True,
                        help="Path to cached Rithmic frame (rith_native.parquet)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--start-ts", help="Optional UTC start timestamp to clip the audit")
    parser.add_argument("--end-ts", help="Optional UTC end timestamp to clip the audit")
    parser.add_argument("--slice-windows-min", nargs="*", type=int,
                        default=DEFAULT_SLICE_WINDOWS_MIN,
                        help="Slice widths in minutes (default 5 15 30)")
    parser.add_argument("--inner-bucket-ms", type=int, default=DEFAULT_INNER_BUCKET_MS,
                        help="Inner time bucket for the lag sweep (default 1000ms)")
    parser.add_argument("--lags-ms", nargs="*", type=int, default=DEFAULT_LAGS_MS,
                        help="Lags (ms) to sweep per slice")
    parser.add_argument("--static-lag-ms", type=int, default=DEFAULT_STATIC_LAG_MS,
                        help="Static lag candidate to test stability against (default 1000ms)")
    parser.add_argument("--tolerance-ms", type=int, default=DEFAULT_TOLERANCE_MS,
                        help="Tolerance around static lag for stability gate (default 250ms)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    db = pd.read_parquet(args.db_parquet)
    rith = pd.read_parquet(args.rith_parquet)

    start_ts_ns = (
        pd.Timestamp(args.start_ts, tz="UTC").value if args.start_ts else None
    )
    end_ts_ns = (
        pd.Timestamp(args.end_ts, tz="UTC").value if args.end_ts else None
    )

    all_rows = []
    policy_by_window = {}
    for slice_min in args.slice_windows_min:
        slice_ms = slice_min * 60_000
        lag_df = build_lag_drift_by_bucket(
            db,
            rith,
            slice_ms=slice_ms,
            inner_bucket_ms=args.inner_bucket_ms,
            lags_ms=args.lags_ms,
            start_ts_ns=start_ts_ns,
            end_ts_ns=end_ts_ns,
        )
        lag_df["slice_window_min"] = slice_min
        all_rows.append(lag_df)
        policy_by_window[str(slice_min)] = summarise_lag_policy(
            lag_df,
            static_lag_ms=args.static_lag_ms,
            tolerance_ms=args.tolerance_ms,
        )

    drift_df = pd.concat(all_rows, ignore_index=True)
    # Attach wall-clock for easy inspection in ET.
    drift_df["slice_start_et"] = (
        pd.to_datetime(drift_df["slice_start_ns"], utc=True, unit="ns")
        .dt.tz_convert("America/New_York")
        .dt.strftime("%Y-%m-%d %H:%M:%S")
    )
    drift_df["slice_end_et"] = (
        pd.to_datetime(drift_df["slice_end_ns"], utc=True, unit="ns")
        .dt.tz_convert("America/New_York")
        .dt.strftime("%Y-%m-%d %H:%M:%S")
    )
    ordered_cols = [
        "slice_window_min", "slice_start_ns", "slice_end_ns",
        "slice_start_et", "slice_end_et", "slice_ms", "inner_bucket_ms",
        "left_rows", "right_rows", "matched_buckets",
        "best_lag_ms", "best_total_volume_corr",
        "best_trade_count_corr", "best_signed_volume_corr",
    ]
    drift_df = drift_df[[c for c in ordered_cols if c in drift_df.columns]]
    drift_path = output_dir / "lag_drift_by_bucket.csv"
    drift_df.to_csv(drift_path, index=False)

    # Pick the finest stable window, otherwise the coarsest valid one.
    chosen_window = None
    for slice_min in sorted(args.slice_windows_min):
        if policy_by_window[str(slice_min)].get("policy") == "static":
            chosen_window = slice_min
            break
    if chosen_window is None:
        chosen_window = max(args.slice_windows_min)

    chosen = policy_by_window[str(chosen_window)]
    selected = {
        "chosen_slice_window_min": chosen_window,
        "policy": chosen.get("policy"),
        "static_lag_ms": args.static_lag_ms,
        "tolerance_ms": args.tolerance_ms,
        "summary_by_window": policy_by_window,
    }
    selected_path = output_dir / "selected_lag_policy.json"
    selected_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")

    print(json.dumps(selected, indent=2))
    print(f"wrote {drift_path}")
    print(f"wrote {selected_path}")


if __name__ == "__main__":
    main()
