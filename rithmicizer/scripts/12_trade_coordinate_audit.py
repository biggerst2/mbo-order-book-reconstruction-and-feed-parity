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
    build_price_only_overlap,
    build_time_only_lag_sweep,
    build_time_price_grid_overlap,
    metadata_sanity,
)


LAGS_MS = [-14_400_000, -3_600_000, -60_000, -5_000, -1_000, -500, -100, -50, -10, 0, 10, 50, 100, 500, 1_000, 5_000, 60_000, 3_600_000, 14_400_000]
TIME_BUCKETS_MS = [100, 250, 500, 1000, 5000, 30000]
GRID_BUCKETS_MS = [1000, 5000, 30000]
TICK_SIZE = 0.25


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-parquet", required=True)
    parser.add_argument("--rith-parquet", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    db = pd.read_parquet(args.db_parquet)
    rith = pd.read_parquet(args.rith_parquet)

    metadata = {
        "db": metadata_sanity(db, label="db", tick_size=TICK_SIZE),
        "rith": metadata_sanity(rith, label="rith", tick_size=TICK_SIZE),
    }
    (output_dir / "metadata_sanity.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    time_rows = []
    for bucket_ms in TIME_BUCKETS_MS:
        sweep = build_time_only_lag_sweep(db, rith, bucket_ms=bucket_ms, lags_ms=LAGS_MS)
        sweep["bucket_ms"] = bucket_ms
        time_rows.append(sweep)
    time_df = pd.concat(time_rows, ignore_index=True)
    time_path = output_dir / "time_only_lag_sweep.csv"
    time_df.to_csv(time_path, index=False)

    price_only = build_price_only_overlap(db, rith, tick_size=TICK_SIZE)
    price_path = output_dir / "price_only_overlap.csv"
    pd.DataFrame([price_only]).to_csv(price_path, index=False)

    grid_rows = []
    side_grid_rows = []
    for bucket_ms in GRID_BUCKETS_MS:
        grid_rows.append({"bucket_ms": bucket_ms, **build_time_price_grid_overlap(db, rith, bucket_ms=bucket_ms, tick_size=TICK_SIZE, include_side=False)})
        side_grid_rows.append({"bucket_ms": bucket_ms, **build_time_price_grid_overlap(db, rith, bucket_ms=bucket_ms, tick_size=TICK_SIZE, include_side=True)})
    time_price_path = output_dir / "time_price_grid_overlap.csv"
    time_price_side_path = output_dir / "time_price_side_grid_overlap.csv"
    pd.DataFrame(grid_rows).to_csv(time_price_path, index=False)
    pd.DataFrame(side_grid_rows).to_csv(time_price_side_path, index=False)

    best_time = time_df.sort_values(["total_volume_corr", "trade_count_corr", "signed_volume_corr"], ascending=[False, False, False]).iloc[0].to_dict()
    selected = {
        "timestamp_source": "ts_recv",
        "timezone_fix": "none",
        "lag_ms": int(best_time["lag_ms"]),
        "bucket_ms": int(best_time["bucket_ms"]),
        "price_unit": "float_points",
        "price_key": "integer_ticks",
        "side": "T_native",
        "time_only_total_volume_corr": float(best_time["total_volume_corr"]),
        "price_only_overlap": float(price_only["volume_overlap"]),
        "time_price_overlap_best": max(row["volume_overlap"] for row in grid_rows),
    }
    (output_dir / "selected_coordinate_fix.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")

    print(json.dumps(selected, indent=2))
    print(f"wrote {time_path}")
    print(f"wrote {price_path}")
    print(f"wrote {time_price_path}")
    print(f"wrote {time_price_side_path}")


if __name__ == "__main__":
    main()
