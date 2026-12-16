"""Consolidated fill-stream parity audit across days / sessions / modes.

Reads per-second feature parquets (as produced by scripts/04_generate_mode_features.py)
for Databento and Rithmic and emits:

* ``fill_stream_parity_by_day_session.csv`` — per (date × mode × session)
* ``fill_stream_parity_rollup.csv`` — per-mode rollup for RTH
* ``fill_stream_parity.md`` — human-readable report with thresholds + verdicts
* ``fill_stream_parity_thresholds.json`` — the thresholds used in this run

Usage (single day):
    python scripts/14_fill_stream_parity_audit.py \\
      --db-features-dir data/mode_features/db_20260415_rth_v2 \\
      --rith-features-dir data/mode_features/rith_20260415_rth \\
      --date-label 2026-04-15 \\
      --sessions-config config/sessions.yaml \\
      --output-dir reports/fill_stream_parity_20260415

Multi-day (repeat ``--day`` once per date):
    python scripts/14_fill_stream_parity_audit.py \\
      --day 2026-04-15:data/mode_features/db_20260415_rth_v2:data/mode_features/rith_20260415_rth \\
      --day 2026-04-16:data/mode_features/db_20260416_rth_v2:data/mode_features/rith_20260416_rth \\
      --sessions-config config/sessions.yaml \\
      --output-dir reports/fill_stream_parity_rollup
"""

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

from compare.quote_alignment import load_sessions
from compare.fill_stream_parity import (
    DEFAULT_LIVE_READY_THRESHOLDS,
    build_parity_frame,
    compute_day_session_rows,
    format_parity_markdown,
    load_feature_frame,
    rollup_by_mode,
)


def _parse_day_spec(spec: str) -> tuple[str, Path, Path]:
    parts = spec.split(":")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"--day requires format 'YYYY-MM-DD:db_dir:rith_dir', got {spec!r}"
        )
    date_label, db_dir, rith_dir = parts
    return date_label, Path(db_dir), Path(rith_dir)


def _discover_modes(db_dir: Path, rith_dir: Path) -> list[str]:
    db_modes = {p.stem for p in db_dir.glob("*.parquet")}
    rith_modes = {p.stem for p in rith_dir.glob("*.parquet")}
    return sorted(db_modes & rith_modes)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fill-stream parity audit across days, modes, and sessions."
    )
    parser.add_argument(
        "--day",
        action="append",
        default=[],
        type=_parse_day_spec,
        help="Add a day spec 'YYYY-MM-DD:db_features_dir:rith_features_dir'. "
             "Repeat for multi-day audits.",
    )
    parser.add_argument("--db-features-dir", help="Convenience: single-day DB dir")
    parser.add_argument("--rith-features-dir", help="Convenience: single-day Rithmic dir")
    parser.add_argument("--date-label", help="Label for the single-day mode")
    parser.add_argument("--sessions-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--modes",
        nargs="*",
        help="Restrict to these modes (default: auto-discover intersection)",
    )
    parser.add_argument(
        "--thresholds-json",
        help="JSON file overriding DEFAULT_LIVE_READY_THRESHOLDS. "
             "Use to tune live-readiness gates per strategy.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    day_specs: list[tuple[str, Path, Path]] = list(args.day)
    if args.db_features_dir and args.rith_features_dir:
        label = args.date_label or Path(args.db_features_dir).name
        day_specs.append((label, Path(args.db_features_dir), Path(args.rith_features_dir)))
    if not day_specs:
        parser.error("Provide at least --day or (--db-features-dir and --rith-features-dir)")

    sessions = load_sessions(args.sessions_config)
    if "rth" not in sessions:
        sessions = {"rth": ("09:30:00", "16:00:00"), **sessions}

    thresholds = dict(DEFAULT_LIVE_READY_THRESHOLDS)
    if args.thresholds_json:
        overrides = json.loads(Path(args.thresholds_json).read_text(encoding="utf-8"))
        thresholds.update(overrides)

    all_rows: list[dict[str, object]] = []
    for date_label, db_dir, rith_dir in day_specs:
        modes = args.modes or _discover_modes(db_dir, rith_dir)
        for mode in modes:
            db_path = db_dir / f"{mode}.parquet"
            rith_path = rith_dir / f"{mode}.parquet"
            if not db_path.exists() or not rith_path.exists():
                continue
            db_features = load_feature_frame(db_path)
            rith_features = load_feature_frame(rith_path)
            rows = compute_day_session_rows(
                db_features=db_features,
                rith_features=rith_features,
                date_label=date_label,
                sessions=sessions,
                mode=mode,
            )
            all_rows.extend(rows)

    parity_df = build_parity_frame(all_rows, thresholds=thresholds)
    rollup_df = rollup_by_mode(parity_df, session="rth") if not parity_df.empty else pd.DataFrame()

    parity_csv = output_dir / "fill_stream_parity_by_day_session.csv"
    rollup_csv = output_dir / "fill_stream_parity_rollup.csv"
    md_path = output_dir / "fill_stream_parity.md"
    thresholds_path = output_dir / "fill_stream_parity_thresholds.json"

    parity_df.to_csv(parity_csv, index=False)
    rollup_df.to_csv(rollup_csv, index=False)
    md_path.write_text(
        format_parity_markdown(parity_df, rollup_df, thresholds=thresholds),
        encoding="utf-8",
    )
    thresholds_path.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")

    print(f"wrote {parity_csv}")
    print(f"wrote {rollup_csv}")
    print(f"wrote {md_path}")
    print(f"wrote {thresholds_path}")
    if not parity_df.empty:
        preview_cols = [
            "date", "mode", "session", "rows_compared",
            "trade_count_corr", "signed_volume_corr", "effective_spread_corr",
            "volume_overlap", "total_volume_ratio", "day_pass",
        ]
        print()
        print(parity_df[preview_cols].to_string(index=False))


if __name__ == "__main__":
    main()
