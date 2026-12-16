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
    finalize_db_candidate,
    finalize_rithmic_trade_quotes,
)
from compare.trade_partition import (
    build_episode_bucket_grid,
    build_time_price_side_grid,
    compare_episode_buckets,
    compare_time_price_side_grids,
    compute_partition_score,
    partition_trades_to_episodes,
)
from rithmicizer_io import build_rithmic_trade_quote_frame, load_rithmic_shadow_file


GRID_BUCKETS_MS = [100, 250, 500, 1000, 5000, 30000]
WINDOWS_MS = [5, 25, 50]
MAX_GAPS_MS = [1, 5]
PRICE_RULES = ["adjacent_ticks", "price_walk"]
VWAP_RULES = ["last_price", "volume_weighted"]
EPISODE_BUCKET_MS = 250
TICK_SIZE = 0.25


def _load_or_build_db_t_native(cache_path: Path, db_input: str, start_ts: str, end_ts: str) -> pd.DataFrame:
    if cache_path.exists():
        return pd.read_parquet(cache_path)
    db_frame = build_databento_trade_alignment_from_dbn(db_input, start_ts, end_ts)
    db_t = db_frame[db_frame["action"] == "T"].reset_index(drop=True)
    db_t_native = finalize_db_candidate(db_t, "side_T_native")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    db_t_native.to_parquet(cache_path, index=False)
    return db_t_native


def _load_or_build_rithmic_native(cache_path: Path, trades_path: str, bbo_path: str, start_ts: str, end_ts: str) -> pd.DataFrame:
    if cache_path.exists():
        return pd.read_parquet(cache_path)
    rith_trades, rith_bbo = load_rithmic_shadow_file(trades_path, bbo_path, start_ts=start_ts, end_ts=end_ts)
    rith_native = finalize_rithmic_trade_quotes(build_rithmic_trade_quote_frame(rith_trades, rith_bbo))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    rith_native.to_parquet(cache_path, index=False)
    return rith_native


def _apply_coordinate_fix(
    db_frame: pd.DataFrame,
    rith_frame: pd.DataFrame,
    fix: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Apply the coordinate fix to DB (shift timestamps, snap prices to ticks)."""
    lag_ms = int(fix.get("lag_ms", 0))
    lag_ns = lag_ms * 1_000_000
    price_key = fix.get("price_key", "integer_ticks")
    side_choice = fix.get("side", "T_native")

    if side_choice != "T_native":
        raise ValueError(
            f"Coordinate fix side={side_choice!r} not supported. "
            "Script enforces side=T_native on the DB finalization path."
        )

    db_out = db_frame.copy()
    rith_out = rith_frame.copy()

    if lag_ns != 0:
        db_out["ts_recv_ns"] = db_out["ts_recv_ns"].astype("int64") + lag_ns
        if "ts_event_ns" in db_out.columns:
            db_out["ts_event_ns"] = db_out["ts_event_ns"].astype("int64") + lag_ns

    if price_key == "integer_ticks":
        # Snap prices and book-derived mids to the 0.25 tick grid so float drift
        # cannot silently break equality joins downstream.
        for col in ("price", "best_bid", "best_ask", "mid"):
            if col in db_out.columns:
                db_out[col] = (db_out[col] / TICK_SIZE).round() * TICK_SIZE
            if col in rith_out.columns:
                rith_out[col] = (rith_out[col] / TICK_SIZE).round() * TICK_SIZE

    # Re-sort DB after shift to preserve ts_recv monotonicity expected downstream.
    db_out = db_out.sort_values(
        [c for c in ["ts_recv_ns", "ts_event_ns"] if c in db_out.columns],
        kind="mergesort",
    ).reset_index(drop=True)

    applied = {
        "lag_ms": lag_ms,
        "price_key": price_key,
        "side": side_choice,
        "db_rows": int(len(db_out)),
        "rith_rows": int(len(rith_out)),
    }
    return db_out, rith_out, applied


def _build_grid_overlap_rows(db_frame: pd.DataFrame, rith_frame: pd.DataFrame) -> list[dict[str, float | int]]:
    rows = []
    for bucket_ms in GRID_BUCKETS_MS:
        db_grid = build_time_price_side_grid(db_frame, bucket_ms=bucket_ms)
        rith_grid = build_time_price_side_grid(rith_frame, bucket_ms=bucket_ms)
        metrics = compare_time_price_side_grids(db_grid, rith_grid)
        rows.append({"bucket_ms": bucket_ms, **metrics})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-input", required=True)
    parser.add_argument("--rith-trades", required=True)
    parser.add_argument("--rith-bbo", required=True)
    parser.add_argument("--start-ts", required=True)
    parser.add_argument("--end-ts", required=True)
    parser.add_argument("--sessions-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--coordinate-fix-json",
        help=(
            "Path to selected_coordinate_fix.json. If provided, the script applies "
            "lag_ms to DB timestamps, snaps prices to the tick grid, and enforces "
            "side=T_native / action=T."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        help="Optional cache dir. Defaults to <output-dir>/cache but can be pointed "
        "at a prior run's cache to avoid re-ingesting the DBN.",
    )
    parser.add_argument("--session-filter", nargs="*")
    parser.add_argument("--windows-ms", nargs="*", type=int)
    parser.add_argument("--max-gaps-ms", nargs="*", type=int)
    parser.add_argument("--price-rules", nargs="*")
    parser.add_argument("--vwap-rules", nargs="*")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (output_dir / "cache")

    db_t_native = _load_or_build_db_t_native(
        cache_dir / "db_t_native.parquet",
        db_input=args.db_input,
        start_ts=args.start_ts,
        end_ts=args.end_ts,
    )
    rith_native = _load_or_build_rithmic_native(
        cache_dir / "rith_native.parquet",
        trades_path=args.rith_trades,
        bbo_path=args.rith_bbo,
        start_ts=args.start_ts,
        end_ts=args.end_ts,
    )

    coordinate_fix_applied: dict | None = None
    if args.coordinate_fix_json:
        fix_path = Path(args.coordinate_fix_json)
        fix = json.loads(fix_path.read_text(encoding="utf-8"))
        db_t_native, rith_native, coordinate_fix_applied = _apply_coordinate_fix(
            db_t_native, rith_native, fix
        )
        coordinate_fix_applied["source"] = str(fix_path)
        (output_dir / "coordinate_fix_applied.json").write_text(
            json.dumps({"fix": fix, "applied": coordinate_fix_applied}, indent=2),
            encoding="utf-8",
        )

    sessions = load_sessions(args.sessions_config)
    if "rth" not in sessions:
        sessions = {"rth": ("09:30:00", "16:00:00"), **sessions}
    if args.session_filter:
        sessions = {name: sessions[name] for name in args.session_filter if name in sessions}

    windows_ms = args.windows_ms or WINDOWS_MS
    max_gaps_ms = args.max_gaps_ms or MAX_GAPS_MS
    price_rules = args.price_rules or PRICE_RULES
    vwap_rules = args.vwap_rules or VWAP_RULES

    grid_rows = _build_grid_overlap_rows(db_t_native, rith_native)
    grid_df = pd.DataFrame(grid_rows)
    grid_path = output_dir / "grid_overlap.csv"
    grid_df.to_csv(grid_path, index=False)

    summary_rows = []
    best_row = None
    best_match_frame = None

    for session_name, session_window in sessions.items():
        db_session = filter_session(
            db_t_native.rename(columns={"ts_recv_ns": "timestamp_ns"}),
            session_name,
            session_window,
        ).rename(columns={"timestamp_ns": "ts_recv_ns"})
        rith_session = filter_session(
            rith_native.rename(columns={"ts_recv_ns": "timestamp_ns"}),
            session_name,
            session_window,
        ).rename(columns={"timestamp_ns": "ts_recv_ns"})
        if db_session.empty or rith_session.empty:
            continue

        for window_ms in windows_ms:
            for max_gap_ms in max_gaps_ms:
                if max_gap_ms > window_ms:
                    continue
                for price_rule in price_rules:
                    for vwap_rule in vwap_rules:
                        db_episodes = partition_trades_to_episodes(
                            db_session,
                            window_ms=window_ms,
                            max_gap_ms=max_gap_ms,
                            price_rule=price_rule,
                            vwap_rule=vwap_rule,
                        )
                        rith_episodes = partition_trades_to_episodes(
                            rith_session,
                            window_ms=window_ms,
                            max_gap_ms=max_gap_ms,
                            price_rule=price_rule,
                            vwap_rule=vwap_rule,
                        )
                        db_bucket = build_episode_bucket_grid(db_episodes, bucket_ms=EPISODE_BUCKET_MS)
                        rith_bucket = build_episode_bucket_grid(rith_episodes, bucket_ms=EPISODE_BUCKET_MS)
                        metrics = compare_episode_buckets(db_bucket, rith_bucket)
                        metrics["partition_score"] = compute_partition_score(metrics)
                        summary = {
                            "date": args.start_ts[:10],
                            "session": session_name,
                            "direction": "neutral_both",
                            "window_ms": window_ms,
                            "max_gap_ms": max_gap_ms,
                            "price_rule": price_rule,
                            "vwap_rule": vwap_rule,
                            **metrics,
                        }
                        summary["hard_fail"] = (
                            summary["volume_overlap"] < 0.80
                            or summary["buy_volume_corr"] < 0.80
                            or summary["sell_volume_corr"] < 0.80
                            or summary["vwap_diff_ticks"] > 0.5
                        )
                        summary_rows.append(summary)

                        if session_name == "rth" and (best_row is None or summary["partition_score"] > best_row["partition_score"]):
                            best_row = summary
                            best_match_frame = db_bucket.merge(
                                rith_bucket,
                                on=["bucket_ns", "side"],
                                suffixes=("_db", "_rith"),
                            )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["session", "partition_score", "volume_overlap", "buy_volume_corr", "sell_volume_corr"],
        ascending=[True, False, False, False, False],
    ).reset_index(drop=True)
    summary_path = output_dir / "partition_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    selected_path = output_dir / "selected_partition.json"
    selected_payload = {
        "coordinate_fix": coordinate_fix_applied,
        "best": best_row,
    } if coordinate_fix_applied is not None else best_row
    selected_path.write_text(json.dumps(selected_payload, indent=2), encoding="utf-8")

    matches_path = output_dir / "episode_matches.csv"
    if best_match_frame is not None:
        best_match_frame.to_csv(matches_path, index=False)
    else:
        pd.DataFrame().to_csv(matches_path, index=False)

    print(summary_df.head(40).to_string(index=False))
    print(f"wrote {summary_path}")
    print(f"wrote {grid_path}")
    print(f"wrote {selected_path}")
    print(f"wrote {matches_path}")


if __name__ == "__main__":
    main()
