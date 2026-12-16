import argparse
import json
from pathlib import Path
import sys

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from compare.quote_alignment import (
    DEFAULT_LAG_MS,
    build_rithmic_target_frame,
    build_variant_frame,
    compare_metric_frames,
    filter_session,
    load_sessions,
    summarize_trade_metrics,
)
from rithmicizer_io import (
    build_databento_quote_updates,
    build_databento_trade_quote_frame,
    build_rithmic_trade_quote_frame,
    load_databento_mbo_file,
    load_databento_mbo,
    load_rithmic_shadow_file,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-input", required=True)
    parser.add_argument("--db-symbol", required=True)
    parser.add_argument("--db-canonical")
    parser.add_argument("--db-topbook-ms")
    parser.add_argument("--rith-trades", required=True)
    parser.add_argument("--rith-bbo", required=True)
    parser.add_argument("--start-ts", required=True)
    parser.add_argument("--end-ts", required=True)
    parser.add_argument("--sessions-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bin-size", default="100ms")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    start_ns = pd.Timestamp(args.start_ts, tz="UTC").value
    if args.db_canonical and args.db_topbook_ms:
        db_trade_quotes = load_databento_mbo(args.db_canonical).rename(
            columns={"best_bid": "pre_best_bid", "best_ask": "pre_best_ask"}
        )
        db_quote_updates = pd.read_parquet(args.db_topbook_ms)[["ts_ms", "bb_px_0", "ba_px_0"]].rename(
            columns={"ts_ms": "ts_recv_ns", "bb_px_0": "best_bid", "ba_px_0": "best_ask"}
        )
        db_quote_updates["ts_recv_ns"] = db_quote_updates["ts_recv_ns"].astype("int64") * 1_000_000
        db_quote_updates["ts_event_ns"] = db_quote_updates["ts_recv_ns"]
    else:
        db_raw = load_databento_mbo_file(args.db_input, symbol=args.db_symbol, end_ts=args.end_ts)
        db_trade_quotes = build_databento_trade_quote_frame(db_raw)
        db_quote_updates = build_databento_quote_updates(db_raw)

    db_trade_quotes = db_trade_quotes[db_trade_quotes["ts_recv_ns"] >= start_ns].reset_index(drop=True)
    db_quote_updates = db_quote_updates[db_quote_updates["ts_recv_ns"] >= start_ns].reset_index(drop=True)

    rith_trades, rith_bbo = load_rithmic_shadow_file(
        args.rith_trades,
        args.rith_bbo,
        start_ts=args.start_ts,
        end_ts=args.end_ts,
    )
    rith_trade_quotes = build_rithmic_trade_quote_frame(rith_trades, rith_bbo)
    rith_target = build_rithmic_target_frame(rith_trade_quotes)
    rith_metrics = summarize_trade_metrics(rith_target, bin_size=args.bin_size)

    variants = [
        "pre_mid_ts_event",
        "pre_mid_ts_recv",
        "post_mid_ts_event",
        "post_mid_ts_recv",
        "eff_nearest_mid_1ms",
        "eff_nearest_mid_5ms",
        *[f"eff_lag_{lag}ms" for lag in DEFAULT_LAG_MS],
    ]
    sessions = load_sessions(args.sessions_config)
    if "rth" not in sessions:
        sessions = {"rth": ("09:30:00", "16:00:00"), **sessions}

    rows = []
    variant_frames: dict[str, pd.DataFrame] = {}
    for variant in variants:
        variant_frame = build_variant_frame(db_trade_quotes, db_quote_updates, variant)
        variant_frames[variant] = variant_frame
        variant_metrics = summarize_trade_metrics(variant_frame, bin_size=args.bin_size)
        for session_name, session_window in sessions.items():
            left = filter_session(variant_metrics, session_name, session_window)
            right = filter_session(rith_metrics, session_name, session_window)
            metrics = compare_metric_frames(left, right)
            metrics["date"] = args.start_ts[:10]
            metrics["session"] = session_name
            metrics["variant"] = variant
            metrics["pass"] = (
                metrics["effective_spread_corr"] > 0.70
                and metrics["spread_corr"] > 0.80
                and metrics["mid_corr"] > 0.95
            )
            rows.append(metrics)

    summary = pd.DataFrame(rows)
    summary = summary.sort_values(
        ["session", "effective_spread_corr", "spread_corr", "mid_corr", "rows_compared"],
        ascending=[True, False, False, False, False],
    ).reset_index(drop=True)

    summary_path = output_dir / "quote_alignment_summary.csv"
    summary.to_csv(summary_path, index=False)

    selected = (
        summary[summary["session"] == "rth"]
        .sort_values(["effective_spread_corr", "spread_corr", "mid_corr"], ascending=[False, False, False])
        .iloc[0]
        .to_dict()
    )
    (output_dir / "quote_alignment_selected.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    (output_dir / "quote_alignment_summary.md").write_text(summary.to_csv(index=False), encoding="utf-8")

    for variant, frame in variant_frames.items():
        frame.head(10000).to_parquet(output_dir / f"{variant}_sample.parquet", index=False)

    print(summary.to_string(index=False))
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
