from __future__ import annotations

import os
import argparse
from pathlib import Path
import sys

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from canonical.rithmic_dbo_event_builder import (
    build_canonical_v5_from_dataframes,
    parse_rithmic_pb_stream_to_dataframes,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--proto-dir", default=os.environ.get("RITHMIC_PROTO_SRC_DIR", "vendor_proto_src"))
    parser.add_argument("--proto-out-dir", default="data/tmp/proto_gen")
    parser.add_argument("--reports-dir", required=True)
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    dbo, trades, unknown = parse_rithmic_pb_stream_to_dataframes(
        args.input,
        proto_dir=args.proto_dir,
        proto_out_dir=args.proto_out_dir,
        max_frames=args.max_frames,
    )
    canonical = build_canonical_v5_from_dataframes(dbo, trades)
    canonical.to_parquet(out_path, index=False)

    if not dbo.empty:
        dbo = dbo.copy()
        dbo["canonical_event_type"] = dbo["update_type"].map({1: "ADD", 2: "MODIFY", 3: "DELETE"}).fillna("UNKNOWN")
        matrix = (
            dbo.groupby(["update_type", "transaction_type", "canonical_event_type"], as_index=False)
            .size()
            .rename(columns={"size": "count"})
            .sort_values(["update_type", "transaction_type", "canonical_event_type"])
        )
        matrix.to_csv(reports_dir / "update_type_transaction_matrix.csv", index=False)
    else:
        pd.DataFrame(columns=["update_type", "transaction_type", "canonical_event_type", "count"]).to_csv(
            reports_dir / "update_type_transaction_matrix.csv", index=False
        )

    unknown.to_csv(reports_dir / "unknown_event_types.csv", index=False)
    canonical["canonical_event_type"].value_counts().rename_axis("canonical_event_type").reset_index(name="count").to_csv(
        reports_dir / "canonical_event_counts.csv",
        index=False,
    )

    print(f"wrote {out_path} ({len(canonical)} rows)")


if __name__ == "__main__":
    main()
