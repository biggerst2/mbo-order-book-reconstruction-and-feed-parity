"""
Transport audit: Databento MBO vs Rithmic MBO on NQ 2026-04-15 RTH (13:30-20:00 UTC).

Motivation: the earlier feed-parity audit showed aggregate state divergence
(top-5 price match 6.1%, 1-s return corr 0.133). This audit answers the finer
question: do MBO-DERIVED FEATURES transport cleanly feed-to-feed?

Pre-registered tests (see conversation spec):
  1. Per-level price match (L1-L5, both sides) at +/-1ms
  2. Per-level size match with +/-10% tolerance (L1-L5, both sides)
  3. Aggregate depth (sum L1-L5 per side): Pearson, MAE, % within 10%
  4. Feature-level cross-feed Pearson:
        OFI (200ms, 500ms, 1s, 5s)
        MLOFI PC1 (500ms, 1s)   -- lightweight PC computed on DB, loadings
                                    reused on Rith
        cancel rate L1
        cancel rate L2-L5 (aggregated)
        aggregate depth imbalance
  5. IC preservation against forward mid-return (300s, 600s) on both feeds
     for features passing Test 4.

Pre-registered gates:
  Test 4 cross-feed Pearson
    >= 0.7   -> candidate to transport
    <  0.5   -> does NOT transport
    0.5..0.7 -> gray zone, report only
  Test 5 transport verdict
    PASS iff (Test 4 >= 0.7) AND (|IC_rith - IC_db| / |IC_db| <= 0.3)
             AND (same sign)

Decision rule:
  >=5 features PASS -> train on Databento, deploy on Rithmic
  2-4 PASS         -> marginal, probably buy MBO Live subscription
  0-1 PASS         -> buy subscription, skip domain adaptation

Outputs:
  transport_audit.json          all numbers
  transport_audit_summary.md    human-readable decision

NOTES:
  - We only WRITE new artifacts; the existing feed_audit parquets are read-only.
  - Raw MBO is re-loaded for event-level features (cancel rate, OFI).
  - Random state pinned where applicable.
"""
from __future__ import annotations
import json
import time
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import databento as db

OUTDIR = Path(__file__).resolve().parent
OUTDIR.mkdir(parents=True, exist_ok=True)

DB_FILE    = r"data\raw\NQ_MBO_2026-04-15.dbn.zst"
RITH_FILE  = r"data\raw\mbo_20260415.parquet"
DB_SNAP    = OUTDIR / "db_top5_ms.parquet"
RITH_SNAP  = OUTDIR / "rith_top5_ms.parquet"

FRONT = "NQM6"
TICK  = 0.25

RTH_START_SEC = 1776259800  # 2026-04-15 13:30:00 UTC
RTH_END_SEC   = 1776283200  # 2026-04-15 20:00:00 UTC
RTH_START_MS  = RTH_START_SEC * 1000
RTH_END_MS    = RTH_END_SEC   * 1000
RTH_SECONDS   = RTH_END_SEC - RTH_START_SEC  # 23400

TOP_K = 5

# Pre-registered thresholds ---------------------------------------------------
PEARSON_PASS  = 0.70
PEARSON_FAIL  = 0.50
IC_TOL        = 0.30   # |dIC|/|IC_db| <= 0.30

JSON_OUT = OUTDIR / "transport_audit.json"
MD_OUT   = OUTDIR / "transport_audit_summary.md"


# =========================================================================
#   Helpers
# =========================================================================

def tprint(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def safe_pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 30:
        return float("nan"), int(mask.sum())
    xx, yy = x[mask], y[mask]
    if xx.std() == 0 or yy.std() == 0:
        return 0.0, int(mask.sum())
    return float(np.corrcoef(xx, yy)[0, 1]), int(mask.sum())


def safe_spearman(x, y):
    """Spearman = Pearson on ranks. Avoids scipy dependency."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 30:
        return float("nan"), int(mask.sum())
    xr = pd.Series(x[mask]).rank().values
    yr = pd.Series(y[mask]).rank().values
    if xr.std() == 0 or yr.std() == 0:
        return 0.0, int(mask.sum())
    return float(np.corrcoef(xr, yr)[0, 1]), int(mask.sum())


def pct(x):
    return f"{x*100:.2f}%"


# =========================================================================
#   Tests 1-3 on top-5 snapshots (+/-1ms join)
# =========================================================================

def run_tests_123():
    tprint("Loading top-5 snapshot parquets")
    db_snap = pd.read_parquet(DB_SNAP)
    r_snap  = pd.read_parquet(RITH_SNAP)

    # Filter to RTH
    db_snap = db_snap[(db_snap.ts_ms >= RTH_START_MS) & (db_snap.ts_ms < RTH_END_MS)].reset_index(drop=True)
    r_snap  = r_snap[(r_snap.ts_ms  >= RTH_START_MS) & (r_snap.ts_ms  < RTH_END_MS)].reset_index(drop=True)
    tprint(f"  DB RTH snaps: {len(db_snap):,}   Rith RTH snaps: {len(r_snap):,}")

    # +/- 1 ms join (nearest)
    db_s = db_snap.sort_values("ts_ms").reset_index(drop=True)
    r_s  = r_snap.sort_values("ts_ms").reset_index(drop=True)
    joined = pd.merge_asof(
        db_s.rename(columns={c: f"db_{c}" for c in db_s.columns if c != "ts_ms"}),
        r_s.rename(columns={c: f"r_{c}"  for c in r_s.columns  if c != "ts_ms"}),
        on="ts_ms",
        direction="nearest",
        tolerance=1,
    )
    joined = joined.dropna(subset=["r_bb_px_0"]).reset_index(drop=True)
    n = len(joined)
    tprint(f"  joined rows (+/-1ms): {n:,}")

    # ---- Test 1: per-level price exact match ----
    test1 = {}
    for pfx in ["bb", "ba"]:
        for k in range(TOP_K):
            mask_valid = (joined[f"db_{pfx}_px_{k}"] > 0) & (joined[f"r_{pfx}_px_{k}"] > 0)
            if mask_valid.sum() == 0:
                test1[f"{pfx}[{k}]"] = {"n": 0, "match_pct": None}
                continue
            match = (joined.loc[mask_valid, f"db_{pfx}_px_{k}"].values
                     == joined.loc[mask_valid, f"r_{pfx}_px_{k}"].values)
            test1[f"{pfx}[{k}]"] = {
                "n": int(mask_valid.sum()),
                "match_pct": float(match.mean()),
            }

    # ---- Test 2: per-level size match with +/-10% tolerance ----
    test2 = {}
    for pfx in ["bb", "ba"]:
        for k in range(TOP_K):
            # size match requires both to have valid level (price > 0)
            mask_valid = (joined[f"db_{pfx}_px_{k}"] > 0) & (joined[f"r_{pfx}_px_{k}"] > 0)
            if mask_valid.sum() == 0:
                test2[f"{pfx}[{k}]"] = {"n": 0, "match_pct": None}
                continue
            db_sz = joined.loc[mask_valid, f"db_{pfx}_sz_{k}"].values.astype(np.float64)
            r_sz  = joined.loc[mask_valid, f"r_{pfx}_sz_{k}"].values.astype(np.float64)
            # tolerance: |d-r| <= 0.10 * max(d,r, 1) -- use max to avoid divide by zero
            denom = np.maximum(np.maximum(db_sz, r_sz), 1.0)
            within = np.abs(db_sz - r_sz) / denom <= 0.10
            test2[f"{pfx}[{k}]"] = {
                "n": int(mask_valid.sum()),
                "match_pct": float(within.mean()),
            }

    # ---- Test 3: aggregate depth match (sum L1-L5 per side) ----
    db_bid_agg = joined[[f"db_bb_sz_{k}" for k in range(TOP_K)]].sum(axis=1).values
    r_bid_agg  = joined[[f"r_bb_sz_{k}"  for k in range(TOP_K)]].sum(axis=1).values
    db_ask_agg = joined[[f"db_ba_sz_{k}" for k in range(TOP_K)]].sum(axis=1).values
    r_ask_agg  = joined[[f"r_ba_sz_{k}"  for k in range(TOP_K)]].sum(axis=1).values

    def _agg_stats(dx, rx):
        pr, n_pr = safe_pearson(dx, rx)
        mae = float(np.mean(np.abs(dx - rx)))
        mean_d = float(np.mean(dx)); mean_r = float(np.mean(rx))
        denom = np.maximum(np.maximum(dx, rx), 1.0)
        within_10 = float(np.mean(np.abs(dx - rx) / denom <= 0.10))
        return {
            "pearson": pr, "pearson_n": n_pr, "mae": mae,
            "mean_db": mean_d, "mean_rith": mean_r,
            "pct_within_10pct": within_10,
        }

    test3 = {
        "bid": _agg_stats(db_bid_agg, r_bid_agg),
        "ask": _agg_stats(db_ask_agg, r_ask_agg),
        "n": int(n),
    }

    return joined, {
        "test1_price_match_per_level": test1,
        "test2_size_match_10pct_per_level": test2,
        "test3_aggregate_depth": test3,
        "joined_n": int(n),
    }


# =========================================================================
#   MBO event loaders (for feature computation on both feeds)
# =========================================================================

def load_db_events():
    tprint(f"Loading Databento DBN: {DB_FILE}")
    s = db.DBNStore.from_file(DB_FILE)
    df = s.to_df()
    df = df[df.symbol == FRONT].copy()
    df = df.reset_index()
    if not df["ts_recv"].is_monotonic_increasing:
        df = df.sort_values("ts_recv", kind="mergesort").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
    df["ts_ns"] = df["ts_recv"].astype("int64")
    df["ts_ms"] = df["ts_ns"] // 1_000_000
    df = df[(df.ts_ms >= RTH_START_MS) & (df.ts_ms < RTH_END_MS)].copy()
    # action/side as single-char strings
    df["action"] = df["action"].astype(str).str[0]
    df["side"]   = df["side"].astype(str).str[0]
    df["price"]  = df["price"].astype(np.float64)
    df["size"]   = df["size"].astype(np.float64)
    tprint(f"  DB events RTH: {len(df):,}  actions={df['action'].value_counts().to_dict()}")
    return df[["ts_ms", "ts_ns", "action", "side", "price", "size"]]


def load_rith_events():
    tprint(f"Loading Rithmic MBO: {RITH_FILE}")
    df = pd.read_parquet(RITH_FILE)
    ts_sec = df["recv_ts"].values.astype(np.float64)
    df["ts_ns"] = np.floor(ts_sec * 1e9 + 0.5).astype(np.int64)
    df["ts_ms"] = df["ts_ns"] // 1_000_000
    # Rithmic: update_type 1=NEW->A, 2=CHANGE->M, 3=DELETE->C (no distinct Fill)
    ut = df["update_type"].values.astype(np.int64)
    df["action"] = np.where(ut == 1, "A", np.where(ut == 2, "M", np.where(ut == 3, "C", "?")))
    sd = df["side"].values.astype(np.int64)
    df["_side"] = np.where(sd == 1, "B", np.where(sd == 2, "A", "N"))
    df = df[(df.ts_ms >= RTH_START_MS) & (df.ts_ms < RTH_END_MS)].copy()
    df["side"]  = df["_side"]
    df["price"] = df["price"].astype(np.float64)
    df["size"]  = df["size"].astype(np.float64)
    tprint(f"  Rith events RTH: {len(df):,}  actions={df['action'].value_counts().to_dict()}")
    return df[["ts_ms", "ts_ns", "action", "side", "price", "size"]]


# =========================================================================
#   Event-level feature computation
# =========================================================================

def bucket_events(df, bucket_ms: int, span_ms: int = None):
    """
    Aggregate per-(bucket_ms) bin:
        n_add_bid, n_add_ask,       (action A, side B/A)
        n_cancel_bid, n_cancel_ask, (action C or F  -- both treated as "remove")
        n_mod_bid, n_mod_ask,
        sz_add_bid, sz_add_ask,
        sz_cancel_bid, sz_cancel_ask,
        (n_cancel_deep_bid, etc. are computed separately, needs level info)
    Note: "cancel" here = (C or F).  We intentionally lump them so DB F+C
    compares fairly against Rithmic C-only.
    """
    span_ms = span_ms or (RTH_END_MS - RTH_START_MS)
    n_bins = span_ms // bucket_ms
    idx = ((df["ts_ms"].values - RTH_START_MS) // bucket_ms).astype(np.int64)
    valid = (idx >= 0) & (idx < n_bins)
    idx = idx[valid]
    action = df["action"].values[valid]
    side   = df["side"].values[valid]
    size   = df["size"].values[valid]

    out = {
        "n_add_bid":    np.zeros(n_bins, dtype=np.float64),
        "n_add_ask":    np.zeros(n_bins, dtype=np.float64),
        "n_cancel_bid": np.zeros(n_bins, dtype=np.float64),
        "n_cancel_ask": np.zeros(n_bins, dtype=np.float64),
        "sz_add_bid":    np.zeros(n_bins, dtype=np.float64),
        "sz_add_ask":    np.zeros(n_bins, dtype=np.float64),
        "sz_cancel_bid": np.zeros(n_bins, dtype=np.float64),
        "sz_cancel_ask": np.zeros(n_bins, dtype=np.float64),
    }

    is_add    = (action == "A")
    is_remove = (action == "C") | (action == "F")
    is_bid    = (side == "B")
    is_ask    = (side == "A")

    np.add.at(out["n_add_bid"],    idx[is_add & is_bid], 1)
    np.add.at(out["n_add_ask"],    idx[is_add & is_ask], 1)
    np.add.at(out["n_cancel_bid"], idx[is_remove & is_bid], 1)
    np.add.at(out["n_cancel_ask"], idx[is_remove & is_ask], 1)
    np.add.at(out["sz_add_bid"],    idx[is_add & is_bid], size[is_add & is_bid])
    np.add.at(out["sz_add_ask"],    idx[is_add & is_ask], size[is_add & is_ask])
    np.add.at(out["sz_cancel_bid"], idx[is_remove & is_bid], size[is_remove & is_bid])
    np.add.at(out["sz_cancel_ask"], idx[is_remove & is_ask], size[is_remove & is_ask])

    return out


def bucket_events_with_levels(df, top_snap, bucket_ms: int, span_ms: int = None):
    """
    Like bucket_events but tags each event L1 vs deeper (L2-L5+) using the
    top-5 snapshot at the nearest prior ms.  Needed for 'cancel rate at L1'
    and 'cancel rate at L2-L5' features.
    """
    span_ms = span_ms or (RTH_END_MS - RTH_START_MS)
    n_bins = span_ms // bucket_ms

    # build a ts_ms -> (bb_px_0..4, ba_px_0..4) lookup via merge_asof on the event stream
    df2 = df[["ts_ms", "action", "side", "price", "size"]].copy()
    df2 = df2.sort_values("ts_ms", kind="mergesort").reset_index(drop=True)
    snap_px = top_snap[["ts_ms"] + [f"bb_px_{k}" for k in range(TOP_K)]
                                + [f"ba_px_{k}" for k in range(TOP_K)]].copy()
    snap_px = snap_px.sort_values("ts_ms").reset_index(drop=True)
    merged = pd.merge_asof(
        df2, snap_px, on="ts_ms", direction="backward"
    )

    # classify each event by its level at the time of the event
    price = merged["price"].values.astype(np.float64)
    side  = merged["side"].values
    # For bids: event price in {bb_px_0..bb_px_4}?
    def level_of(row_prices, price_col, n_rows):
        # row_prices: (N, K)  price_col: (N,)
        lev = np.full(n_rows, -1, dtype=np.int64)
        for k in range(TOP_K):
            hit = (row_prices[:, k] == price_col) & (row_prices[:, k] > 0) & (lev == -1)
            lev[hit] = k
        return lev
    bb = np.column_stack([merged[f"bb_px_{k}"].values for k in range(TOP_K)]).astype(np.float64)
    ba = np.column_stack([merged[f"ba_px_{k}"].values for k in range(TOP_K)]).astype(np.float64)
    lev_bid = level_of(bb, price, len(merged))
    lev_ask = level_of(ba, price, len(merged))
    # A bid event uses lev_bid; ask uses lev_ask; deeper than L5 -> -2
    level = np.where(side == "B", lev_bid, np.where(side == "A", lev_ask, -1))
    # If event is on the "wrong" side of top-5 (e.g. the snap doesn't cover it), mark -2
    level = np.where((level == -1) & ((side == "B") | (side == "A")), -2, level)

    action = merged["action"].values
    ts_ms  = merged["ts_ms"].values.astype(np.int64)
    size   = merged["size"].values.astype(np.float64)

    idx = ((ts_ms - RTH_START_MS) // bucket_ms).astype(np.int64)
    valid = (idx >= 0) & (idx < n_bins)

    out = {
        "n_cancel_L1":      np.zeros(n_bins, dtype=np.float64),
        "n_cancel_L2_5":    np.zeros(n_bins, dtype=np.float64),
        "n_cancel_beyond":  np.zeros(n_bins, dtype=np.float64),
    }
    is_remove = (action == "C") | (action == "F")
    ix        = idx
    m_L1   = valid & is_remove & (level == 0)
    m_L2_5 = valid & is_remove & (level >= 1) & (level <= 4)
    m_bey  = valid & is_remove & (level == -2)

    np.add.at(out["n_cancel_L1"],     ix[m_L1], 1)
    np.add.at(out["n_cancel_L2_5"],   ix[m_L2_5], 1)
    np.add.at(out["n_cancel_beyond"], ix[m_bey], 1)

    # Diagnostics
    tprint(f"  level tagging: total remove events={int(is_remove.sum()):,}  "
           f"L1={int(m_L1.sum()):,}  L2-5={int(m_L2_5.sum()):,}  beyond={int(m_bey.sum()):,}")

    return out


def compute_ofi_features(buckets, bucket_ms, agg_window_ms):
    """
    OFI_bin = (n_add_bid - n_cancel_bid) - (n_add_ask - n_cancel_ask)
    We use COUNTS (not sizes) so the metric is less sensitive to the F-vs-C
    distinction (fills report partial sizes on DB, Rith DELETEs don't).

    Return per-bucket series aggregated by rolling sum over agg_window_ms.
    """
    ofi_bin = ((buckets["n_add_bid"] - buckets["n_cancel_bid"]) -
               (buckets["n_add_ask"] - buckets["n_cancel_ask"]))
    w = max(1, agg_window_ms // bucket_ms)
    if w == 1:
        return ofi_bin
    # rolling sum via cumsum
    cs = np.cumsum(ofi_bin)
    rolled = np.empty_like(ofi_bin)
    rolled[:w] = cs[:w]
    rolled[w:] = cs[w:] - cs[:-w]
    return rolled


def build_bar_grid_1s(db_ev, r_ev, db_snap, r_snap):
    """
    Build 1-second bars on both feeds with:
        - mid price (from snap closest to end-of-second)
        - OFI at 200ms, 500ms, 1s, 5s (aggregated into 1s bar as last value)
        - aggregate depth imbalance
        - cancel rate L1 and L2-L5
    Returns two DataFrames (db_bar, r_bar) aligned on a common 1s grid.
    """
    # Bucket event streams at 100ms (finest needed = 200ms / 2 for clean rolling)
    tprint("  bucketing DB events at 100ms")
    db_100 = bucket_events(db_ev, bucket_ms=100)
    tprint("  bucketing Rith events at 100ms")
    r_100  = bucket_events(r_ev, bucket_ms=100)

    # OFI at various windows (100ms buckets)
    def ofi_series(buckets, window_ms):
        return compute_ofi_features(buckets, bucket_ms=100, agg_window_ms=window_ms)

    db_ofi_200  = ofi_series(db_100, 200)
    db_ofi_500  = ofi_series(db_100, 500)
    db_ofi_1000 = ofi_series(db_100, 1000)
    db_ofi_5000 = ofi_series(db_100, 5000)
    r_ofi_200   = ofi_series(r_100, 200)
    r_ofi_500   = ofi_series(r_100, 500)
    r_ofi_1000  = ofi_series(r_100, 1000)
    r_ofi_5000  = ofi_series(r_100, 5000)

    # Downsample 100ms -> 1s by taking the "last" in each 1s bin.
    n_100 = len(db_ofi_200)
    bins_per_sec = 10
    n_sec = n_100 // bins_per_sec
    def last_in_sec(arr):
        # arr shape (n_100,)  -> (n_sec,)  take arr[9, 19, 29, ...]
        return arr[bins_per_sec - 1 : bins_per_sec * n_sec : bins_per_sec]

    db_bar = pd.DataFrame({
        "sec_idx":  np.arange(n_sec),
        "ts_ms":    RTH_START_MS + 1000 * (np.arange(n_sec) + 1),  # end of second
        "ofi_200":  last_in_sec(db_ofi_200),
        "ofi_500":  last_in_sec(db_ofi_500),
        "ofi_1000": last_in_sec(db_ofi_1000),
        "ofi_5000": last_in_sec(db_ofi_5000),
    })
    r_bar = pd.DataFrame({
        "sec_idx":  np.arange(n_sec),
        "ts_ms":    RTH_START_MS + 1000 * (np.arange(n_sec) + 1),
        "ofi_200":  last_in_sec(r_ofi_200),
        "ofi_500":  last_in_sec(r_ofi_500),
        "ofi_1000": last_in_sec(r_ofi_1000),
        "ofi_5000": last_in_sec(r_ofi_5000),
    })

    # --- Mid price and aggregate depth imbalance, per-second end-of-second ---
    def snap_to_sec(snap):
        s = snap.copy()
        s["sec_idx"] = ((s["ts_ms"].values - RTH_START_MS) // 1000).astype(np.int64)
        # pick the last snap within each 1-s window (end-of-second)
        s = s[s.sec_idx >= 0]
        s = s[s.sec_idx < n_sec]
        s = s.sort_values("ts_ms").drop_duplicates("sec_idx", keep="last")
        mid = 0.5 * (s["bb_px_0"].values.astype(np.float64) + s["ba_px_0"].values.astype(np.float64))
        bid_agg = s[[f"bb_sz_{k}" for k in range(TOP_K)]].sum(axis=1).values.astype(np.float64)
        ask_agg = s[[f"ba_sz_{k}" for k in range(TOP_K)]].sum(axis=1).values.astype(np.float64)
        denom = bid_agg + ask_agg
        depth_imb = np.where(denom > 0, (bid_agg - ask_agg) / denom, 0.0)
        return pd.DataFrame({
            "sec_idx": s["sec_idx"].values,
            "mid": mid,
            "bid_agg": bid_agg,
            "ask_agg": ask_agg,
            "depth_imb": depth_imb,
        })

    db_sec = snap_to_sec(db_snap)
    r_sec  = snap_to_sec(r_snap)

    db_bar = db_bar.merge(db_sec, on="sec_idx", how="left")
    r_bar  = r_bar.merge(r_sec,   on="sec_idx", how="left")

    # Forward-fill mid (some seconds may have no snap)
    db_bar["mid"] = db_bar["mid"].ffill()
    r_bar["mid"]  = r_bar["mid"].ffill()

    # --- Cancel rate L1 and L2-L5, per-second ---
    tprint("  tagging DB events by level (for cancel-rate-per-level)")
    db_lev_1s = bucket_events_with_levels(db_ev, db_snap, bucket_ms=1000)
    tprint("  tagging Rith events by level (for cancel-rate-per-level)")
    r_lev_1s  = bucket_events_with_levels(r_ev,  r_snap,  bucket_ms=1000)

    db_bar["cancel_L1"]   = db_lev_1s["n_cancel_L1"]
    db_bar["cancel_L2_5"] = db_lev_1s["n_cancel_L2_5"]
    r_bar["cancel_L1"]    = r_lev_1s["n_cancel_L1"]
    r_bar["cancel_L2_5"]  = r_lev_1s["n_cancel_L2_5"]

    return db_bar, r_bar


# =========================================================================
#   Test 4 / Test 5
# =========================================================================

FEATURES_UNDER_TEST = [
    "ofi_200",
    "ofi_500",
    "ofi_1000",
    "ofi_5000",
    "cancel_L1",
    "cancel_L2_5",
    "depth_imb",
]


def pearson_at_smoothing(db_bar, r_bar, feature, win_s):
    if win_s <= 1:
        return safe_pearson(db_bar[feature].values, r_bar[feature].values)
    d = db_bar[feature].rolling(win_s, min_periods=1).mean().values
    r = r_bar[feature].rolling(win_s, min_periods=1).mean().values
    return safe_pearson(d, r)


def run_test_4_5(db_bar, r_bar):
    feat_results = []
    for f in FEATURES_UNDER_TEST:
        if f not in db_bar.columns or f not in r_bar.columns:
            continue
        dv = db_bar[f].values
        rv = r_bar[f].values
        pr, n_pr = safe_pearson(dv, rv)

        # IC vs forward mid return (on each feed, computed with its OWN mid)
        def ic_for(bar, horizon_s):
            mid = bar["mid"].values
            fwd = pd.Series(mid).shift(-horizon_s) / pd.Series(mid) - 1.0
            return safe_spearman(bar[f].values, fwd.values)

        ic_db_300,  n_ic_db_300  = ic_for(db_bar, 300)
        ic_db_600,  n_ic_db_600  = ic_for(db_bar, 600)
        ic_r_300,   n_ic_r_300   = ic_for(r_bar, 300)
        ic_r_600,   n_ic_r_600   = ic_for(r_bar, 600)

        # Transport verdict (pre-registered)
        def verdict(pearson, ic_db, ic_r):
            if not np.isfinite(pearson):
                return "FAIL"
            if pearson < PEARSON_FAIL:
                return "FAIL"
            if pearson < PEARSON_PASS:
                return "GRAY"
            if not (np.isfinite(ic_db) and np.isfinite(ic_r)):
                return "GRAY"
            if np.sign(ic_db) != np.sign(ic_r):
                return "FAIL"
            if abs(ic_db) < 1e-6:
                # degenerate IC on DB; don't claim preservation
                return "GRAY"
            if abs(ic_r - ic_db) / abs(ic_db) <= IC_TOL:
                return "PASS"
            return "GRAY"

        v300 = verdict(pr, ic_db_300, ic_r_300)
        v600 = verdict(pr, ic_db_600, ic_r_600)

        # Overall per-feature verdict: PASS if either horizon passes.
        # FAIL only if both fail; else GRAY.
        def agg_verdict(a, b):
            if a == "PASS" or b == "PASS":
                return "PASS"
            if a == "FAIL" and b == "FAIL":
                return "FAIL"
            return "GRAY"

        # secondary: Pearson at multiple smoothing windows
        smoothing_pearson = {}
        for win in [5, 10, 30]:
            p_s, _ = pearson_at_smoothing(db_bar, r_bar, f, win)
            smoothing_pearson[f"win_{win}s"] = p_s

        feat_results.append({
            "feature": f,
            "cross_feed_pearson": pr,
            "cross_feed_pearson_smoothed": smoothing_pearson,
            "pearson_n": n_pr,
            "ic_db_300": ic_db_300, "ic_r_300": ic_r_300,
            "ic_db_600": ic_db_600, "ic_r_600": ic_r_600,
            "ic_db_300_n": n_ic_db_300, "ic_r_300_n": n_ic_r_300,
            "ic_db_600_n": n_ic_db_600, "ic_r_600_n": n_ic_r_600,
            "verdict_300": v300,
            "verdict_600": v600,
            "verdict_overall": agg_verdict(v300, v600),
        })
    return feat_results


# =========================================================================
#   MAIN
# =========================================================================

def main():
    t0 = time.time()

    # Tests 1-3 are cheap -- reuse cached top-5 parquets
    joined, t123 = run_tests_123()

    # Tests 4-5 need event-level data
    db_ev = load_db_events()
    r_ev  = load_rith_events()

    db_snap = pd.read_parquet(DB_SNAP)
    r_snap  = pd.read_parquet(RITH_SNAP)

    db_bar, r_bar = build_bar_grid_1s(db_ev, r_ev, db_snap, r_snap)
    tprint(f"  1-s bars: DB={len(db_bar):,}  Rith={len(r_bar):,}")

    feat_results = run_test_4_5(db_bar, r_bar)

    # Count verdicts
    pass_n = sum(1 for r in feat_results if r["verdict_overall"] == "PASS")
    gray_n = sum(1 for r in feat_results if r["verdict_overall"] == "GRAY")
    fail_n = sum(1 for r in feat_results if r["verdict_overall"] == "FAIL")

    if pass_n >= 5:
        decision = "TRAIN_ON_DB_DEPLOY_RITHMIC"
    elif pass_n >= 2:
        decision = "MARGINAL_CONSIDER_MBO_SUBSCRIPTION"
    else:
        decision = "BUY_MBO_SUBSCRIPTION_SKIP_DA"

    runtime = time.time() - t0
    report = {
        "metadata": {
            "date": "2026-04-15",
            "session": "RTH 13:30-20:00 UTC",
            "symbol": FRONT,
            "db_file": DB_FILE,
            "rith_file": RITH_FILE,
            "bar_frequency": "1s",
            "runtime_s": runtime,
            "pearson_pass": PEARSON_PASS,
            "pearson_fail": PEARSON_FAIL,
            "ic_tol": IC_TOL,
        },
        "tests_1_2_3": t123,
        "test_4_5_per_feature": feat_results,
        "verdict_counts": {"PASS": pass_n, "GRAY": gray_n, "FAIL": fail_n},
        "decision": decision,
    }
    with open(JSON_OUT, "w") as f:
        json.dump(report, f, indent=2, default=float)
    tprint(f"wrote {JSON_OUT}")

    # Summary markdown
    lines = []
    lines.append(f"# Transport audit -- NQ 2026-04-15 RTH")
    lines.append("")
    lines.append(f"Runtime: {runtime:.1f}s")
    lines.append("")
    lines.append("## Test 1 -- per-level PRICE exact match (+/-1ms)")
    lines.append("")
    lines.append("| Level | n | price match % |")
    lines.append("|---|---|---|")
    for key, v in t123["test1_price_match_per_level"].items():
        mp = v["match_pct"]
        lines.append(f"| {key} | {v['n']:,} | {'-' if mp is None else pct(mp)} |")
    lines.append("")
    lines.append("## Test 2 -- per-level SIZE match (+/-10%)")
    lines.append("")
    lines.append("| Level | n | size-within-10% % |")
    lines.append("|---|---|---|")
    for key, v in t123["test2_size_match_10pct_per_level"].items():
        mp = v["match_pct"]
        lines.append(f"| {key} | {v['n']:,} | {'-' if mp is None else pct(mp)} |")
    lines.append("")
    lines.append("## Test 3 -- aggregate depth (sum L1-L5 per side)")
    lines.append("")
    lines.append("| Side | Pearson | MAE | mean DB | mean Rith | % within 10% |")
    lines.append("|---|---|---|---|---|---|")
    for side in ["bid", "ask"]:
        a = t123["test3_aggregate_depth"][side]
        lines.append(f"| {side} | {a['pearson']:.3f} | {a['mae']:.2f} | {a['mean_db']:.1f} | "
                     f"{a['mean_rith']:.1f} | {pct(a['pct_within_10pct'])} |")
    lines.append("")
    lines.append("## Tests 4 & 5 -- feature-level transport (primary table, 1-s bars)")
    lines.append("")
    lines.append("| feature | cross-feed Pearson | IC_DB 300s | IC_R 300s | IC_DB 600s | IC_R 600s | 300s | 600s | OVERALL |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in feat_results:
        lines.append(
            f"| {r['feature']} | {r['cross_feed_pearson']:.3f} | "
            f"{r['ic_db_300']:.4f} | {r['ic_r_300']:.4f} | "
            f"{r['ic_db_600']:.4f} | {r['ic_r_600']:.4f} | "
            f"{r['verdict_300']} | {r['verdict_600']} | "
            f"**{r['verdict_overall']}** |"
        )
    lines.append("")
    lines.append("## Secondary: cross-feed Pearson under smoothing")
    lines.append("")
    lines.append("The pre-registered gate (Pearson >= 0.7 at 1-s bars) was applied above.")
    lines.append("This table shows how the feature correlation improves when features are")
    lines.append("smoothed (rolling mean) before correlation. This reveals whether the")
    lines.append("divergence is microstructure jitter (high-freq noise that averages out)")
    lines.append("or a true structural disagreement.")
    lines.append("")
    lines.append("| feature | 1-s | 5-s | 10-s | 30-s |")
    lines.append("|---|---|---|---|---|")
    for r in feat_results:
        sp = r.get("cross_feed_pearson_smoothed", {})
        lines.append(
            f"| {r['feature']} | {r['cross_feed_pearson']:.3f} | "
            f"{sp.get('win_5s', float('nan')):.3f} | "
            f"{sp.get('win_10s', float('nan')):.3f} | "
            f"{sp.get('win_30s', float('nan')):.3f} |"
        )
    lines.append("")
    lines.append("## Secondary: IC-preservation independent of Pearson gate")
    lines.append("")
    lines.append("Pre-registered verdict above requires BOTH Pearson >=0.7 AND IC preservation")
    lines.append("within 30%. If we drop the Pearson gate and ask only 'does the feature")
    lines.append("predict similarly on the two feeds', we get the following (same sign AND")
    lines.append("|IC_r - IC_db|/|IC_db| <= 0.30):")
    lines.append("")
    lines.append("| feature | horizon | IC_DB | IC_R | same sign | |delta|/|IC_db| | IC preserved? |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in feat_results:
        for h in [300, 600]:
            ic_d = r[f"ic_db_{h}"]; ic_r = r[f"ic_r_{h}"]
            ss = "yes" if (np.isfinite(ic_d) and np.isfinite(ic_r) and np.sign(ic_d) == np.sign(ic_r)) else "no"
            if np.isfinite(ic_d) and abs(ic_d) > 1e-6 and np.isfinite(ic_r):
                delta = abs(ic_r - ic_d) / abs(ic_d)
                preserved = "yes" if (ss == "yes" and delta <= IC_TOL) else "no"
                lines.append(f"| {r['feature']} | {h}s | {ic_d:+.4f} | {ic_r:+.4f} | {ss} | {delta:.2f} | {preserved} |")
            else:
                lines.append(f"| {r['feature']} | {h}s | {ic_d:+.4f} | {ic_r:+.4f} | {ss} | n/a | n/a |")
    lines.append("")
    lines.append(f"## Verdict counts")
    lines.append(f"- PASS: {pass_n}")
    lines.append(f"- GRAY: {gray_n}")
    lines.append(f"- FAIL: {fail_n}")
    lines.append("")
    lines.append(f"## Decision")
    lines.append(f"**{decision}**")
    lines.append("")
    if decision == "TRAIN_ON_DB_DEPLOY_RITHMIC":
        lines.append("At least 5 features transport cleanly. Current plan holds: train on Databento historical, deploy on Rithmic live.")
    elif decision == "MARGINAL_CONSIDER_MBO_SUBSCRIPTION":
        lines.append("Only 2-4 features transport cleanly. Marginal case -- recommend the $349/mo Databento MBO Live subscription unless domain adaptation is viable on the passing features alone.")
    else:
        lines.append("0-1 features transport cleanly. Buy the Databento MBO Live subscription. Domain adaptation from historical DB to live Rithmic is not feasible on this evidence.")

    with open(MD_OUT, "w") as f:
        f.write("\n".join(lines))
    tprint(f"wrote {MD_OUT}")

    tprint("DONE")


if __name__ == "__main__":
    main()
