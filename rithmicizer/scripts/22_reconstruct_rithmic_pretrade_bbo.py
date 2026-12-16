from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from compare.pretrade_bbo import normalize_rithmic_trades, resolve_pretrade_bbo_from_book
from compare.rithmic_raw_book import normalize_rithmic_raw_book, reconstruct_bbo_from_updates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trades", required=True)
    parser.add_argument("--mbo", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-wait-ms", type=int, default=5)
    args = parser.parse_args()

    trades = normalize_rithmic_trades(pd.read_parquet(args.trades))

    raw_book = pd.read_parquet(args.mbo)
    normalized = normalize_rithmic_raw_book(raw_book)
    local_bbo = reconstruct_bbo_from_updates(normalized)
    quotes = local_bbo[["book_ts_ns", "best_bid", "best_ask", "event_boundary"]].copy()
    joined = resolve_pretrade_bbo_from_book(trades, quotes, max_wait_ms=args.max_wait_ms)

    joined["vendor_pre_mid"] = pd.NA
    joined["local_pre_mid"] = (joined["local_pre_bid"] + joined["local_pre_ask"]) / 2.0
    joined["local_post_mid"] = (joined["local_post_bid"] + joined["local_post_ask"]) / 2.0

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    joined.to_parquet(out, index=False)
    print(f"wrote {out} ({len(joined)} rows)")


if __name__ == "__main__":
    main()
