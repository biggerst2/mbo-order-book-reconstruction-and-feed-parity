"""
Feed parity audit: Databento MBO vs Rithmic MBO on 2026-04-15 RTH (13:30-20:00 UTC).

Both feeds give MBO events (Add / Modify / Cancel / Fill).
We reconstruct a full-depth running book on each, snapshot top-5 both sides at the
end of every millisecond that has at least one event, then join on ms (±1 ms tolerance).

Matches the algorithm in scripts/validate_running_book_databento.py but adapted for
(a) top-5 not just BBO and (b) millisecond snapshots not 1-Hz.

Rithmic has no distinct 'F' action: fills and cancels both arrive as update_type=3
(DELETE). That is a legitimate feed-level difference we measure, not correct.

Outputs next to this script:
  - db_top5_ms.parquet        Databento per-ms top-5 state (RTH)
  - rith_top5_ms.parquet      Rithmic per-ms top-5 state (RTH)
  - parity_joined.parquet     Inner-joined per-ms comparison
  - parity_report.json        All metrics
  - parity_summary.txt        Human-readable summary
"""
from __future__ import annotations
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import databento as db
from pathlib import Path

OUTDIR   = Path(__file__).resolve().parent
OUTDIR.mkdir(parents=True, exist_ok=True)

DB_FILE    = r"data\raw\NQ_MBO_2026-04-15.dbn.zst"
RITH_FILE  = r"data\raw\mbo_20260415.parquet"
FRONT      = "NQM6"

RTH_START_SEC = 1776259800  # 2026-04-15 13:30:00 UTC = 09:30 EDT
RTH_END_SEC   = 1776283200  # 2026-04-15 20:00:00 UTC = 16:00 EDT

RTH_START_MS = RTH_START_SEC * 1000
RTH_END_MS   = RTH_END_SEC * 1000

TOP_K = 5
PRICE_TICK = 0.25  # NQ tick size

# --------------------------- reconstruction core ---------------------------

def reconstruct_top5_ms(df, label, snap_start_ms=None, snap_end_ms=None):
    """
    df columns expected: ts_ms (int64, unix ms UTC), action (char U1), side (char U1),
    price (f8), size (f8), order_id (int64).

    action semantics:
      A = Add resting order          (requires side B/A)
      M = Modify price/size
      C = Cancel (full removal)
      F = Fill (Databento only; partial possible -- subtract fill size)
      R = Reset/Clear
      T = Trade print (no book change)
      side=N legal on C/F/M (Databento); for these, trust STORED side.

    Process the FULL event stream so the book is correctly warm, but only emit
    snapshots within [snap_start_ms, snap_end_ms). If both are None, emit for all ms.
    """
    orders     = {}           # order_id -> (side_char, price, size)
    bid_levels = {}           # price -> total size
    ask_levels = {}           # price -> total size

    ts_ms   = df["ts_ms"].values.astype(np.int64)
    act     = df["action"].values
    side    = df["side"].values
    price   = df["price"].values.astype(np.float64)
    size    = df["size"].values.astype(np.float64)
    oid_arr = df["order_id"].values.astype(np.int64)

    n = len(df)
    print(f"  [{label}] processing {n:,} events")

    # Per-ms state collector. We only snapshot at the END of each ms (after all events
    # with ts_ms == m have been applied), which matches "matched timestamps".
    snap_ts     = []
    snap_bb_px  = []   # (n, TOP_K)
    snap_bb_sz  = []
    snap_ba_px  = []
    snap_ba_sz  = []

    prev_ms = -1
    dirty = False

    in_snap_window = lambda m: (
        (snap_start_ms is None or m >= snap_start_ms) and
        (snap_end_ms   is None or m <  snap_end_ms)
    )

    def flush_snapshot(m):
        if not in_snap_window(m):
            return
        bids = sorted(bid_levels.items(), key=lambda kv: -kv[0])[:TOP_K]
        asks = sorted(ask_levels.items(), key=lambda kv: kv[0])[:TOP_K]
        bb_px = [bids[i][0] if i < len(bids) else 0.0 for i in range(TOP_K)]
        bb_sz = [bids[i][1] if i < len(bids) else 0.0 for i in range(TOP_K)]
        ba_px = [asks[i][0] if i < len(asks) else 0.0 for i in range(TOP_K)]
        ba_sz = [asks[i][1] if i < len(asks) else 0.0 for i in range(TOP_K)]
        snap_ts.append(m)
        snap_bb_px.append(bb_px); snap_bb_sz.append(bb_sz)
        snap_ba_px.append(ba_px); snap_ba_sz.append(ba_sz)

    partial_F = 0; full_F = 0
    phantom_M = 0; phantom_C = 0; phantom_F = 0

    t0 = time.time()
    for i in range(n):
        m = ts_ms[i]
        # Emit snapshot at the end of the previous ms once its events are all applied.
        if m != prev_ms:
            if dirty and prev_ms >= 0:
                flush_snapshot(prev_ms)
            prev_ms = m
            dirty = False

        a = act[i]; s = side[i]; p = price[i]; z = size[i]; o = int(oid_arr[i])

        if a == 'R':
            orders.clear(); bid_levels.clear(); ask_levels.clear()
            dirty = True; continue
        if a == 'T':
            continue

        if a == 'A':
            if s == 'N': continue
            orders[o] = (s, p, z)
            lv = bid_levels if s == 'B' else ask_levels
            lv[p] = lv.get(p, 0.0) + z
            dirty = True

        elif a == 'C':
            if o in orders:
                os_, op_, oz_ = orders.pop(o)
                lv = bid_levels if os_ == 'B' else ask_levels
                lv[op_] = lv.get(op_, 0.0) - oz_
                if lv[op_] <= 0: del lv[op_]
                dirty = True
            else:
                phantom_C += 1

        elif a == 'F':
            if o in orders:
                os_, op_, oz_ = orders[o]
                lv = bid_levels if os_ == 'B' else ask_levels
                lv[op_] = lv.get(op_, 0.0) - z
                if lv[op_] <= 0: del lv[op_]
                new_z = oz_ - z
                if new_z <= 0:
                    del orders[o]; full_F += 1
                else:
                    orders[o] = (os_, op_, new_z); partial_F += 1
                dirty = True
            else:
                phantom_F += 1

        elif a == 'M':
            use_side = s
            if o in orders:
                os_, op_, oz_ = orders[o]
                lv = bid_levels if os_ == 'B' else ask_levels
                lv[op_] = lv.get(op_, 0.0) - oz_
                if lv[op_] <= 0: del lv[op_]
                if use_side == 'N': use_side = os_
            else:
                phantom_M += 1
                if use_side == 'N':
                    continue
            orders[o] = (use_side, p, z)
            lv = bid_levels if use_side == 'B' else ask_levels
            lv[p] = lv.get(p, 0.0) + z
            dirty = True

        if (i & 0x1FFFFF) == 0 and i > 0:
            dt = time.time() - t0
            rate = i / max(dt, 1e-6)
            eta = (n - i) / max(rate, 1.0)
            print(f"    [{label}] {i:,}/{n:,}  ord={len(orders):,}  "
                  f"rate={rate/1e6:.2f} M/s  eta={eta:.0f}s")

    # Final ms
    if dirty and prev_ms >= 0:
        flush_snapshot(prev_ms)

    print(f"  [{label}] done.  snapshots={len(snap_ts):,}  "
          f"phantom C/F/M = {phantom_C:,} / {phantom_F:,} / {phantom_M:,}  "
          f"F full/partial = {full_F:,}/{partial_F:,}")

    bb_px = np.asarray(snap_bb_px, dtype=np.float32)
    bb_sz = np.asarray(snap_bb_sz, dtype=np.float32)
    ba_px = np.asarray(snap_ba_px, dtype=np.float32)
    ba_sz = np.asarray(snap_ba_sz, dtype=np.float32)
    out = pd.DataFrame({"ts_ms": np.asarray(snap_ts, dtype=np.int64)})
    for k in range(TOP_K):
        out[f"bb_px_{k}"] = bb_px[:, k]
        out[f"bb_sz_{k}"] = bb_sz[:, k]
        out[f"ba_px_{k}"] = ba_px[:, k]
        out[f"ba_sz_{k}"] = ba_sz[:, k]
    return out


# --------------------------- feed loaders ---------------------------

def load_databento():
    print(f"[db] loading {DB_FILE}")
    s = db.DBNStore.from_file(DB_FILE)
    df = s.to_df()
    print(f"[db] total events: {len(df):,}")
    df = df[df.symbol == FRONT].copy()
    print(f"[db] {FRONT} events: {len(df):,}")
    df = df.reset_index()
    if not df["ts_recv"].is_monotonic_increasing:
        df = df.sort_values("ts_recv", kind="mergesort").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
    df["ts_ms"] = df["ts_recv"].astype("int64") // 1_000_000
    # Keep events from start of file through RTH end so the book is warm at 13:30.
    cutoff = df["ts_ms"] < RTH_END_MS
    df = df.loc[cutoff, ["ts_ms", "action", "side", "price", "size", "order_id"]].reset_index(drop=True)
    df["action"] = df["action"].astype("U1")
    df["side"]   = df["side"].astype("U1")
    df["price"]  = df["price"].astype(np.float64)
    df["size"]   = df["size"].astype(np.float64)
    df["order_id"] = df["order_id"].astype(np.int64)
    print(f"[db] events up to RTH end: {len(df):,}  (ts_ms {df.ts_ms.min()} .. {df.ts_ms.max()})")
    return df


def load_rithmic():
    print(f"[rith] loading {RITH_FILE}")
    df = pd.read_parquet(RITH_FILE)
    print(f"[rith] total events: {len(df):,}  cols={list(df.columns)}")

    # Timestamp: float epoch seconds -> ms int
    ts_sec = df["recv_ts"].values.astype(np.float64)
    ts_ms  = np.floor(ts_sec * 1000.0 + 0.5).astype(np.int64)
    df["ts_ms"] = ts_ms

    # update_type 1=NEW -> A, 2=CHANGE -> M, 3=DELETE -> C (no distinct Fill)
    ut = df["update_type"].astype(np.int64).values
    action = np.where(ut == 1, 'A', np.where(ut == 2, 'M', np.where(ut == 3, 'C', 'N')))
    df["action"] = action

    # side 1=BID -> B, 2=ASK -> A
    sd = df["side"].astype(np.int64).values
    sd_c = np.where(sd == 1, 'B', np.where(sd == 2, 'A', 'N'))
    df["_side_c"] = sd_c
    df["price"]   = df["price"].astype(np.float64)
    df["size"]    = df["size"].astype(np.float64)

    # order_id may be string
    if df["order_id"].dtype == object:
        try:
            df["order_id"] = df["order_id"].astype(np.int64)
        except Exception:
            df["order_id"] = pd.Categorical(df["order_id"]).codes.astype(np.int64)
    else:
        df["order_id"] = df["order_id"].astype(np.int64)

    df = df[["ts_ms", "action", "_side_c", "price", "size", "order_id"]].rename(
        columns={"_side_c": "side"}
    )

    if not pd.Series(df["ts_ms"].values).is_monotonic_increasing:
        df = df.sort_values("ts_ms", kind="mergesort").reset_index(drop=True)

    # Keep all events up to RTH end (so the book is warm).
    cutoff = df["ts_ms"] < RTH_END_MS
    df = df.loc[cutoff].reset_index(drop=True)
    df["action"] = df["action"].astype("U1")
    df["side"]   = df["side"].astype("U1")
    print(f"[rith] events up to RTH end: {len(df):,}  (ts_ms {df.ts_ms.min()} .. {df.ts_ms.max()})")
    return df


# --------------------------- comparison ---------------------------

def compare(db_snap, rith_snap, tol_ms=1):
    """
    Inner join on ts_ms with +-tol_ms tolerance using merge_asof(direction='nearest').
    For each joined row, compute top-5 price-match, size-match, and overall exact.
    """
    print(f"\n[compare] db snapshots: {len(db_snap):,}")
    print(f"[compare] rith snapshots: {len(rith_snap):,}")

    # Both sides sorted on ts_ms already; merge_asof with tolerance ±tol_ms
    db_s   = db_snap.sort_values("ts_ms").reset_index(drop=True)
    rith_s = rith_snap.sort_values("ts_ms").reset_index(drop=True)
    joined = pd.merge_asof(
        db_s.rename(columns={c: f"db_{c}" for c in db_s.columns if c != "ts_ms"}),
        rith_s.rename(columns={c: f"r_{c}" for c in rith_s.columns if c != "ts_ms"}),
        on="ts_ms",
        direction="nearest",
        tolerance=tol_ms,
    )
    joined = joined.dropna(subset=[f"r_bb_px_0"]).reset_index(drop=True)
    print(f"[compare] joined rows (within ±{tol_ms} ms): {len(joined):,}")
    print(f"[compare] db snaps with no r-match: {len(db_s) - len(joined):,}")

    # Build match flags per level
    price_match_cols = []
    size_match_cols  = []
    for side_prefix in ["bb", "ba"]:
        for k in range(TOP_K):
            dbp = joined[f"db_{side_prefix}_px_{k}"].values
            rp  = joined[f"r_{side_prefix}_px_{k}"].values
            dbs = joined[f"db_{side_prefix}_sz_{k}"].values
            rs_ = joined[f"r_{side_prefix}_sz_{k}"].values
            # Treat 0-priced "empty slot" as exact-match only if both are 0.
            pmatch = (np.abs(dbp - rp) < (PRICE_TICK * 0.5))
            smatch = (np.abs(dbs - rs_) < 0.5)   # sizes are integer-ish
            col_p = f"pmatch_{side_prefix}_{k}"
            col_s = f"smatch_{side_prefix}_{k}"
            joined[col_p] = pmatch
            joined[col_s] = smatch
            price_match_cols.append(col_p)
            size_match_cols.append(col_s)

    all_price_match = joined[price_match_cols].all(axis=1).values
    all_size_match  = joined[size_match_cols].all(axis=1).values
    all_match       = all_price_match & all_size_match
    joined["all_price_match"] = all_price_match
    joined["all_size_match"]  = all_size_match
    joined["all_match"]       = all_match

    total = len(joined)
    price_exact_pct = 100.0 * all_price_match.mean()
    size_exact_pct  = 100.0 * all_size_match.mean()
    overall_pct     = 100.0 * all_match.mean()

    # Per-level match rates
    per_level_price = {}
    per_level_size  = {}
    for side_prefix in ["bb", "ba"]:
        for k in range(TOP_K):
            per_level_price[f"{side_prefix}_{k}"] = 100.0 * joined[f"pmatch_{side_prefix}_{k}"].mean()
            per_level_size[f"{side_prefix}_{k}"]  = 100.0 * joined[f"smatch_{side_prefix}_{k}"].mean()

    # Hourly breakdown
    joined["hour"] = pd.to_datetime(joined["ts_ms"], unit="ms", utc=True).dt.strftime("%H:%M")
    hour_bins = pd.to_datetime(joined["ts_ms"], unit="ms", utc=True).dt.floor("30min").dt.strftime("%H:%M").values
    joined["hour_bin"] = hour_bins
    hourly = joined.groupby("hour_bin").agg(
        n=("all_match", "size"),
        price_exact_pct=("all_price_match", lambda x: 100.0 * x.mean()),
        size_exact_pct=("all_size_match", lambda x: 100.0 * x.mean()),
        overall_pct=("all_match", lambda x: 100.0 * x.mean()),
    ).reset_index().sort_values("hour_bin")

    # Mismatch distribution
    mis_all = ~all_match
    mis_price_only = (~all_price_match) & all_size_match
    mis_size_only  = all_price_match & (~all_size_match)
    mis_both       = (~all_price_match) & (~all_size_match)
    mismatch_dist = {
        "total_snapshots": int(total),
        "total_mismatches": int(mis_all.sum()),
        "mismatch_pct": 100.0 * mis_all.mean(),
        "price_only_count": int(mis_price_only.sum()),
        "price_only_pct":   100.0 * mis_price_only.mean(),
        "size_only_count":  int(mis_size_only.sum()),
        "size_only_pct":    100.0 * mis_size_only.mean(),
        "both_count":       int(mis_both.sum()),
        "both_pct":         100.0 * mis_both.mean(),
    }

    # Cluster analysis: 13:30-14:00 (RTH open), last 30min (19:30-20:00),
    # and "after trade burst" proxy via event-density-above-99th-pct ms windows.
    ts = joined["ts_ms"].values
    open_mask  = (ts >= RTH_START_MS) & (ts < RTH_START_MS + 30*60*1000)
    close_mask = (ts >= RTH_END_MS - 30*60*1000) & (ts < RTH_END_MS)
    clusters = {
        "open_13_30_14_00": {
            "n": int(open_mask.sum()),
            "overall_pct": 100.0 * all_match[open_mask].mean() if open_mask.any() else None,
            "mismatch_share_vs_whole": (
                100.0 * mis_all[open_mask].sum() / max(int(mis_all.sum()), 1)
            ),
        },
        "close_19_30_20_00": {
            "n": int(close_mask.sum()),
            "overall_pct": 100.0 * all_match[close_mask].mean() if close_mask.any() else None,
            "mismatch_share_vs_whole": (
                100.0 * mis_all[close_mask].sum() / max(int(mis_all.sum()), 1)
            ),
        },
    }

    # Transient size=0 at BBO
    db_bbo_zero = ((joined["db_bb_sz_0"].values == 0) | (joined["db_ba_sz_0"].values == 0))
    r_bbo_zero  = ((joined["r_bb_sz_0"].values == 0)  | (joined["r_ba_sz_0"].values == 0))
    transient = {
        "db_bbo_size_zero_count":   int(db_bbo_zero.sum()),
        "db_bbo_size_zero_pct":     100.0 * db_bbo_zero.mean(),
        "rith_bbo_size_zero_count": int(r_bbo_zero.sum()),
        "rith_bbo_size_zero_pct":   100.0 * r_bbo_zero.mean(),
        "both_zero_same_ms":        int((db_bbo_zero & r_bbo_zero).sum()),
        "db_only_zero":             int((db_bbo_zero & ~r_bbo_zero).sum()),
        "rith_only_zero":           int((~db_bbo_zero & r_bbo_zero).sum()),
    }

    return {
        "joined": joined,
        "summary": {
            "joined_rows": int(total),
            "top5_price_exact_pct": price_exact_pct,
            "top5_size_exact_pct":  size_exact_pct,
            "top5_overall_exact_pct": overall_pct,
            "per_level_price_match_pct": per_level_price,
            "per_level_size_match_pct":  per_level_size,
            "hourly": hourly.to_dict(orient="records"),
            "mismatch_distribution": mismatch_dist,
            "clusters": clusters,
            "transient_bbo_size_zero": transient,
            "db_snapshots_total": int(len(db_s)),
            "rith_snapshots_total": int(len(rith_s)),
            "db_snapshots_unmatched": int(len(db_s) - len(joined)),
            "tolerance_ms": 1,
        },
    }


# --------------------------- main ---------------------------

def main():
    t0 = time.time()

    db_cache = OUTDIR / "db_top5_ms.parquet"
    r_cache  = OUTDIR / "rith_top5_ms.parquet"

    if db_cache.exists() and os.environ.get("REBUILD") != "1":
        print(f"[cache] reusing {db_cache}")
        db_snap = pd.read_parquet(db_cache)
    else:
        db_df = load_databento()
        db_snap = reconstruct_top5_ms(db_df, "db",
                                      snap_start_ms=RTH_START_MS,
                                      snap_end_ms=RTH_END_MS)
        db_snap.to_parquet(db_cache)
        print(f"[cache] saved {db_cache}")

    if r_cache.exists() and os.environ.get("REBUILD") != "1":
        print(f"[cache] reusing {r_cache}")
        rith_snap = pd.read_parquet(r_cache)
    else:
        rith_df = load_rithmic()
        rith_snap = reconstruct_top5_ms(rith_df, "rith",
                                        snap_start_ms=RTH_START_MS,
                                        snap_end_ms=RTH_END_MS)
        rith_snap.to_parquet(r_cache)
        print(f"[cache] saved {r_cache}")

    res = compare(db_snap, rith_snap, tol_ms=1)

    # Save joined + report
    joined = res["joined"]
    joined_out = OUTDIR / "parity_joined.parquet"
    joined_small = joined[
        ["ts_ms", "all_price_match", "all_size_match", "all_match",
         "db_bb_px_0", "db_ba_px_0", "db_bb_sz_0", "db_ba_sz_0",
         "r_bb_px_0",  "r_ba_px_0",  "r_bb_sz_0",  "r_ba_sz_0"]
    ].copy()
    joined_small.to_parquet(joined_out)
    print(f"\n[out] wrote {joined_out}  ({len(joined_small):,} rows)")

    summary = res["summary"]

    # Diagnosis
    p = summary["top5_price_exact_pct"]
    s = summary["top5_size_exact_pct"]
    if p >= 95.0 and s >= 90.0:
        verdict = "PARITY_EQUIVALENT"
        diagnosis = (
            f"Both gates passed (price {p:.2f}% >= 95%, size {s:.2f}% >= 90%). "
            f"Feeds are parity-equivalent at top-5. Databento-trained backtest PF is a trustable "
            f"predictor of live Rithmic PnL at this depth."
        )
    elif p >= 95.0 and s < 90.0:
        verdict = "PRICE_OK_SIZE_DIVERGENT"
        diagnosis = (
            f"Price gate passed ({p:.2f}% >= 95%) but size gate FAILED ({s:.2f}% < 90%). "
            f"Prices align; size aggregation differs, likely because Rithmic collapses "
            f"fills into DELETE (update_type=3) so resting size reacts differently to trades. "
            f"Size-sensitive features (size imbalance, depth flow) will diverge between feeds. "
            f"Backtest PF is directionally trustable but size-dependent features need calibration on the live feed."
        )
    else:
        verdict = "FEED_DIVERGENT"
        diagnosis = (
            f"Price gate FAILED ({p:.2f}% < 95%). Feed-level divergence explains the Apr 15 parity gap. "
            f"Backtest PF is an UNRELIABLE predictor of live PnL until either "
            f"(a) features are aligned to live feed characteristics, or "
            f"(b) model uncertainty is widened to cover the divergence."
        )
    summary["verdict"] = verdict
    summary["diagnosis"] = diagnosis

    # Write JSON (numpy types -> python)
    def _clean(obj):
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean(x) for x in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        if isinstance(obj, (pd.Timestamp,)):
            return obj.isoformat()
        return obj

    rep_json = OUTDIR / "parity_report.json"
    with open(rep_json, "w") as f:
        json.dump(_clean(summary), f, indent=2)
    print(f"[out] wrote {rep_json}")

    # Human-readable summary
    lines = []
    lines.append("=" * 70)
    lines.append("FEED PARITY AUDIT — NQ 2026-04-15 RTH 13:30-20:00 UTC")
    lines.append("Databento MBO  vs  Rithmic MBO   (Top-5 book state, ±1 ms join)")
    lines.append("=" * 70)
    lines.append("")
    lines.append(f"Joined snapshots:          {summary['joined_rows']:,}")
    lines.append(f"Databento unique-ms snaps: {summary['db_snapshots_total']:,}  "
                 f"(unmatched: {summary['db_snapshots_unmatched']:,})")
    lines.append(f"Rithmic   unique-ms snaps: {summary['rith_snapshots_total']:,}")
    lines.append("")
    lines.append("---- headline numbers ----")
    lines.append(f"Top-5 PRICE   exact match: {p:.3f}%   (gate >=95%)  "
                 f"{'PASS' if p>=95 else 'FAIL'}")
    lines.append(f"Top-5 SIZE    exact match: {s:.3f}%   (gate >=90%)  "
                 f"{'PASS' if s>=90 else 'FAIL'}")
    lines.append(f"Top-5 OVERALL exact match: {summary['top5_overall_exact_pct']:.3f}%")
    lines.append("")
    lines.append(f"VERDICT: {verdict}")
    lines.append(diagnosis)
    lines.append("")
    lines.append("---- per-level breakdown ----")
    lines.append("Level    Price%    Size%")
    for side_prefix, lbl in [("bb", "bid"), ("ba", "ask")]:
        for k in range(TOP_K):
            pp = summary["per_level_price_match_pct"][f"{side_prefix}_{k}"]
            ss = summary["per_level_size_match_pct"][f"{side_prefix}_{k}"]
            lines.append(f"{lbl}[{k}]   {pp:6.2f}   {ss:6.2f}")
    lines.append("")
    lines.append("---- hourly breakdown (30-min bins) ----")
    lines.append(f"{'bin':<8}{'n':>10}  {'price%':>8}  {'size%':>8}  {'all%':>8}")
    for row in summary["hourly"]:
        lines.append(f"{row['hour_bin']:<8}{row['n']:>10,}  "
                     f"{row['price_exact_pct']:>8.3f}  "
                     f"{row['size_exact_pct']:>8.3f}  "
                     f"{row['overall_pct']:>8.3f}")
    lines.append("")
    lines.append("---- mismatch distribution ----")
    md = summary["mismatch_distribution"]
    lines.append(f"Total mismatches : {md['total_mismatches']:,} ({md['mismatch_pct']:.3f}%)")
    lines.append(f"  price-only     : {md['price_only_count']:,} ({md['price_only_pct']:.3f}%)")
    lines.append(f"  size-only      : {md['size_only_count']:,} ({md['size_only_pct']:.3f}%)")
    lines.append(f"  both           : {md['both_count']:,} ({md['both_pct']:.3f}%)")
    lines.append("")
    lines.append("---- cluster analysis ----")
    cl = summary["clusters"]
    for k, v in cl.items():
        opct = v['overall_pct']
        opct_s = f"{opct:.3f}" if opct is not None else "na"
        lines.append(f"{k}: n={v['n']:,}  overall_pct={opct_s}  "
                     f"share_of_all_mismatches={v['mismatch_share_vs_whole']:.2f}%")
    lines.append("")
    lines.append("---- transient BBO size=0 ----")
    tr = summary["transient_bbo_size_zero"]
    lines.append(f"DB  BBO size=0 ms:   {tr['db_bbo_size_zero_count']:,} "
                 f"({tr['db_bbo_size_zero_pct']:.3f}%)")
    lines.append(f"Rith BBO size=0 ms:  {tr['rith_bbo_size_zero_count']:,} "
                 f"({tr['rith_bbo_size_zero_pct']:.3f}%)")
    lines.append(f"Both zero same ms:   {tr['both_zero_same_ms']:,}")
    lines.append(f"DB only zero:        {tr['db_only_zero']:,}")
    lines.append(f"Rith only zero:      {tr['rith_only_zero']:,}")
    lines.append("")
    lines.append(f"Runtime: {time.time()-t0:.1f}s")
    lines.append("=" * 70)

    summary_txt = "\n".join(lines)
    print("\n" + summary_txt)
    (OUTDIR / "parity_summary.txt").write_text(summary_txt)
    print(f"[out] wrote {OUTDIR/'parity_summary.txt'}")


if __name__ == "__main__":
    main()
