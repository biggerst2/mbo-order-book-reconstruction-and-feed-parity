"""Build canonical v4 from Rithmic shadow trades + BBO.

Parallel to ``scripts/16_build_canonical_v4.py`` for the Databento side.
Emits the same 38-column canonical schema so feature code can treat both
feeds identically.

Usage:
    python scripts/19_build_rithmic_canonical_v4.py \\
        --trades data/raw/trades_20260415.parquet \\
        --bbo    data/raw/bbo_20260415.parquet \\
        --output data/canonical/rith_20260415_rth_v4.parquet \\
        --instrument-key NQM6 \\
        --start-ts 2026-04-15T13:30:00Z \\
        --end-ts   2026-04-15T20:00:00Z
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from canonical.rithmic_builder import build_canonical_from_rithmic_files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trades", required=True)
    parser.add_argument("--bbo", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--instrument-key", required=True)
    parser.add_argument("--instrument-id", type=int, default=0)
    parser.add_argument("--start-ts")
    parser.add_argument("--end-ts")
    parser.add_argument("--tick-size", type=float, default=0.25)
    parser.add_argument("--cluster-gap-ms", type=int, default=2)
    parser.add_argument("--cluster-max-tick-gap", type=int, default=1)
    args = parser.parse_args()

    frame = build_canonical_from_rithmic_files(
        trades_path=args.trades,
        bbo_path=args.bbo,
        instrument_key=args.instrument_key,
        instrument_id=args.instrument_id,
        start_ts=args.start_ts,
        end_ts=args.end_ts,
        tick_size=args.tick_size,
        cluster_gap_ms=args.cluster_gap_ms,
        cluster_max_tick_gap=args.cluster_max_tick_gap,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    print(f"wrote {out} ({len(frame)} rows, {len(frame.columns)} cols)")


if __name__ == "__main__":
    main()
