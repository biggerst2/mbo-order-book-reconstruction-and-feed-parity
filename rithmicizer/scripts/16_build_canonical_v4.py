"""Build a canonical v4 parquet from a Databento MBO DBN.

This is a parallel, opt-in build path to ``01_build_db_mbo_canonical.py``.
Output is the full 38-column canonical v4 schema (see canonical.schema) —
intentionally NOT a drop-in for the v3 pipeline; v3 downstream code does not
yet know about cluster_pre_* / stable_* / book_valid / etc.

Usage:
    python scripts/16_build_canonical_v4.py \\
        --input data/raw/NQ_MBO_2026-04-15.dbn.zst \\
        --output data/canonical/db_20260415_rth_v4.parquet \\
        --symbol NQM6 \\
        --start-ts 2026-04-15T13:30:00Z \\
        --end-ts 2026-04-15T20:00:00Z
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from canonical.databento_builder import build_canonical_from_dbn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--start-ts")
    parser.add_argument("--end-ts")
    parser.add_argument("--tick-size", type=float, default=0.25)
    args = parser.parse_args()

    frame = build_canonical_from_dbn(
        input_path=args.input,
        symbol=args.symbol,
        start_ts=args.start_ts,
        end_ts=args.end_ts,
        tick_size=args.tick_size,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    print(f"wrote {out} ({len(frame)} rows, {len(frame.columns)} cols)")


if __name__ == "__main__":
    main()
