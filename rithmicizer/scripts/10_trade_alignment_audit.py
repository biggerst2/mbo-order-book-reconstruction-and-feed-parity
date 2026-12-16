import argparse
import json
from pathlib import Path
import sys

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from compare.quote_alignment import filter_session, load_sessions
from compare.trade_alignment import (
    build_databento_trade_alignment_from_dbn,
    build_databento_trade_alignment_frame,
    compare_row_matches,
    compare_trade_flows,
    finalize_db_candidate,
    finalize_rithmic_trade_quotes,
    match_bucketed_trade_rows,
    match_trade_rows,
    summarize_trade_flow,
)
from rithmicizer_io import build_rithmic_trade_quote_frame, load_databento_mbo_file, load_rithmic_shadow_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-input", required=True)
    parser.add_argument("--db-symbol", required=True)
    parser.add_argument("--rith-trades", required=True)
    parser.add_argument("--rith-bbo", required=True)
    parser.add_argument("--start-ts", required=True)
    parser.add_argument("--end-ts", required=True)
    parser.add_argument("--sessions-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bin-size", default="1s")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if str(args.db_input).lower().endswith((".parquet", ".pq")):
        db_raw = load_databento_mbo_file(args.db_input, symbol=args.db_symbol, end_ts=args.end_ts)
        db_frame = build_databento_trade_alignment_frame(db_raw)
        start_ns = pd.Timestamp(args.start_ts, tz="UTC").value
        db_frame = db_frame[db_frame["ts_recv_ns"] >= start_ns].reset_index(drop=True)
    else:
        db_frame = build_databento_trade_alignment_from_dbn(args.db_input, args.start_ts, args.end_ts)

    rith_trades, rith_bbo = load_rithmic_shadow_file(
        args.rith_trades,
        args.rith_bbo,
        start_ts=args.start_ts,
        end_ts=args.end_ts,
    )
    rith_frame = finalize_rithmic_trade_quotes(build_rithmic_trade_quote_frame(rith_trades, rith_bbo))

    candidates = [
        "side_T_native",
        "side_T_flipped",
        "side_quote_rule",
        "side_T_native_with_quote_fallback",
        "side_T_plus_F_inverted",
    ]
    match_modes = {
        "nearest_price_1ms": 1,
        "nearest_price_5ms": 5,
        "nearest_price_10ms": 10,
        "nearest_price_25ms": 25,
        "bucket_price_5ms": 5,
        "bucket_price_25ms": 25,
    }
    sessions = load_sessions(args.sessions_config)
    if "rth" not in sessions:
        sessions = {"rth": ("09:30:00", "16:00:00"), **sessions}

    rows = []
    candidate_frames: dict[str, pd.DataFrame] = {}
    for candidate in candidates:
        candidate_frame = finalize_db_candidate(db_frame, candidate)
        candidate_frames[candidate] = candidate_frame
        candidate_flow = summarize_trade_flow(candidate_frame, bin_size=args.bin_size)
        rith_flow = summarize_trade_flow(rith_frame, bin_size=args.bin_size)

        for session_name, session_window in sessions.items():
            candidate_session = filter_session(candidate_frame.rename(columns={"ts_recv_ns": "timestamp_ns"}), session_name, session_window).rename(
                columns={"timestamp_ns": "ts_recv_ns"}
            )
            rith_session = filter_session(rith_frame.rename(columns={"ts_recv_ns": "timestamp_ns"}), session_name, session_window).rename(
                columns={"timestamp_ns": "ts_recv_ns"}
            )
            flow_left = filter_session(candidate_flow, session_name, session_window)
            flow_right = filter_session(rith_flow, session_name, session_window)
            flow_metrics = compare_trade_flows(flow_left, flow_right)

            for match_name, tolerance_ms in match_modes.items():
                if match_name.startswith("bucket_"):
                    matched = match_bucketed_trade_rows(candidate_session, rith_session, bucket_ms=tolerance_ms)
                else:
                    matched = match_trade_rows(candidate_session, rith_session, tolerance_ms=tolerance_ms)
                row_metrics = compare_row_matches(matched, total_left_rows=len(candidate_session))
                summary = {
                    "date": args.start_ts[:10],
                    "session": session_name,
                    "candidate": candidate,
                    "match_mode": match_name,
                    **row_metrics,
                    **flow_metrics,
                }
                summary["pass"] = (
                    summary["side_match_excluding_N"] > 0.80
                    and summary["delta_30s_corr"] > 0.95
                    and summary["effective_spread_corr"] > 0.65
                    and summary["buy_volume_corr"] > 0.90
                    and summary["sell_volume_corr"] > 0.90
                )
                rows.append(summary)

    summary_df = pd.DataFrame(rows).sort_values(
        ["session", "delta_30s_corr", "side_match_excluding_N", "effective_spread_corr"],
        ascending=[True, False, False, False],
    ).reset_index(drop=True)

    summary_path = output_dir / "trade_alignment_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    selected = (
        summary_df[summary_df["session"] == "rth"]
        .sort_values(["delta_30s_corr", "side_match_excluding_N", "effective_spread_corr"], ascending=[False, False, False])
        .iloc[0]
        .to_dict()
    )
    (output_dir / "trade_alignment_selected.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    (output_dir / "trade_alignment_summary.md").write_text(summary_df.to_csv(index=False), encoding="utf-8")

    for candidate, frame in candidate_frames.items():
        frame.head(10000).to_parquet(output_dir / f"{candidate}_sample.parquet", index=False)

    print(summary_df.to_string(index=False))
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
