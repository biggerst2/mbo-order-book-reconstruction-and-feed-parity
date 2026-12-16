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

from compare.rithmic_raw_book import normalize_rithmic_raw_book, reconstruct_bbo_from_updates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mbo", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gap-ms", type=int, default=2)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_parquet(args.mbo)
    normalized = normalize_rithmic_raw_book(raw, gap_ms=args.gap_ms)
    local_bbo = reconstruct_bbo_from_updates(normalized)

    normalized.to_parquet(out_dir / "normalized_book.parquet", index=False)
    local_bbo.to_parquet(out_dir / "reconstructed_bbo.parquet", index=False)

    summary = {
        "rows": int(len(normalized)),
        "boundary_rows": int(normalized["event_boundary"].sum()),
        "set_rows": int((normalized["update_action"] == "set").sum()),
        "delete_rows": int((normalized["update_action"] == "delete").sum()),
        "min_book_ts_ns": int(normalized["book_ts_ns"].min()) if len(normalized) else None,
        "max_book_ts_ns": int(normalized["book_ts_ns"].max()) if len(normalized) else None,
        "valid_bbo_rows": int(((local_bbo["best_bid"] > 0) & (local_bbo["best_ask"] > 0)).sum()) if len(local_bbo) else 0,
    }
    (out_dir / "raw_book_diagnostic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
