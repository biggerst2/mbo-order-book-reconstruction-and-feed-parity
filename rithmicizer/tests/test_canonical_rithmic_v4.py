"""Canonical v4 Rithmic adapter test matrix.

Covers: aggressor quality (native/inferred/unknown), event-cluster boundaries
(side flip, time gap, price gap), pre/post/cluster/stable BBO propagation,
and book_valid flags.
"""

from __future__ import annotations

import math

import pandas as pd

from canonical.rithmic_builder import build_canonical_from_rithmic
from canonical.schema import (
    AGGRESSOR_QUALITY_INFERRED,
    AGGRESSOR_QUALITY_NATIVE,
    AGGRESSOR_QUALITY_UNKNOWN,
    BOOK_INVALID_CROSSED,
    BOOK_INVALID_EMPTY_SIDE,
    CANONICAL_V4_COLUMNS,
)


def _trade(recv_ts: float, exch_ts: float, price: float, size: float, aggressor: int) -> dict:
    return {
        "recv_ts": recv_ts,
        "exch_ts": exch_ts,
        "price": price,
        "size": size,
        "aggressor": aggressor,
    }


def _bbo(recv_ts: float, bid: float, ask: float) -> dict:
    return {"recv_ts": recv_ts, "bid_price": bid, "ask_price": ask}


def test_rithmic_v4_emits_full_schema_columns():
    trades = pd.DataFrame([_trade(1_000.050, 1_000.000, 100.25, 1, 1)])
    bbo = pd.DataFrame([
        _bbo(999.900, 100.00, 100.25),
        _bbo(1_000.100, 100.25, 100.50),
    ])
    out = build_canonical_from_rithmic(trades, bbo, instrument_key="NQM6")
    assert list(out.columns) == list(CANONICAL_V4_COLUMNS)
    assert len(out) == 1


def test_native_aggressor_maps_correctly_and_quality_native():
    trades = pd.DataFrame([
        _trade(1_000.050, 1_000.000, 100.25, 1, 1),   # buyer
        _trade(1_001.050, 1_001.000, 100.00, 1, 2),   # seller
    ])
    bbo = pd.DataFrame([
        _bbo(999.900, 100.00, 100.25),
        _bbo(1_001.000, 100.00, 100.25),
    ])
    out = build_canonical_from_rithmic(trades, bbo, instrument_key="NQM6")
    assert list(out["aggressor_side"]) == [1, -1]
    assert (out["aggressor_side_quality"] == AGGRESSOR_QUALITY_NATIVE).all()


def test_missing_aggressor_triggers_tick_rule_inferred_quality():
    # aggressor=0 → must fall back to quote+tick rule.
    trades = pd.DataFrame([
        _trade(1_000.050, 1_000.000, 100.25, 1, 0),   # price==ask → buyer
        _trade(1_001.050, 1_001.000, 100.00, 1, 0),   # price==bid → seller
    ])
    bbo = pd.DataFrame([
        _bbo(999.900, 100.00, 100.25),
        _bbo(1_001.000, 100.00, 100.25),
    ])
    out = build_canonical_from_rithmic(trades, bbo, instrument_key="NQM6")
    assert list(out["aggressor_side"]) == [1, -1]
    assert (out["aggressor_side_quality"] == AGGRESSOR_QUALITY_INFERRED).all()


def test_unknown_when_aggressor_zero_and_price_at_mid_without_prior_tick():
    trades = pd.DataFrame([
        _trade(1_000.050, 1_000.000, 100.125, 1, 0),  # mid, no prior trade → unknown
    ])
    bbo = pd.DataFrame([_bbo(999.900, 100.00, 100.25)])
    out = build_canonical_from_rithmic(trades, bbo, instrument_key="NQM6")
    assert out.iloc[0]["aggressor_side"] == 0
    assert out.iloc[0]["aggressor_side_quality"] == AGGRESSOR_QUALITY_UNKNOWN


def test_cluster_boundary_on_side_flip():
    trades = pd.DataFrame([
        _trade(1_000.050, 1_000.000, 100.25, 1, 1),  # buy
        _trade(1_000.051, 1_000.001, 100.25, 1, 1),  # buy — same cluster
        _trade(1_000.052, 1_000.002, 100.00, 1, 2),  # sell — new cluster
    ])
    bbo = pd.DataFrame([_bbo(999.900, 100.00, 100.25)])
    out = build_canonical_from_rithmic(trades, bbo, instrument_key="NQM6")
    assert out["event_cluster_id"].nunique() == 2
    # First two share a cluster; third is alone.
    assert out.iloc[0]["event_cluster_id"] == out.iloc[1]["event_cluster_id"]
    assert out.iloc[2]["event_cluster_id"] != out.iloc[1]["event_cluster_id"]


def test_cluster_boundary_on_time_gap():
    trades = pd.DataFrame([
        _trade(1_000.050, 1_000.000000, 100.25, 1, 1),
        _trade(1_000.052, 1_000.005000, 100.25, 1, 1),  # +5 ms gap → new cluster (default 2ms)
    ])
    bbo = pd.DataFrame([_bbo(999.900, 100.00, 100.25)])
    out = build_canonical_from_rithmic(trades, bbo, instrument_key="NQM6", cluster_gap_ms=2)
    assert out["event_cluster_id"].nunique() == 2


def test_cluster_boundary_on_price_gap_beyond_max_tick_gap():
    trades = pd.DataFrame([
        _trade(1_000.050, 1_000.000, 100.25, 1, 1),
        _trade(1_000.051, 1_000.001, 100.75, 1, 1),  # +2 ticks → gap > 1 → new cluster
    ])
    bbo = pd.DataFrame([_bbo(999.900, 100.00, 100.25)])
    out = build_canonical_from_rithmic(trades, bbo, instrument_key="NQM6", cluster_max_tick_gap=1)
    assert out["event_cluster_id"].nunique() == 2


def test_same_side_walk_within_one_tick_stays_one_cluster():
    trades = pd.DataFrame([
        _trade(1_000.050, 1_000.000, 100.25, 1, 1),
        _trade(1_000.051, 1_000.001, 100.50, 1, 1),   # +1 tick ok
        _trade(1_000.052, 1_000.002, 100.75, 1, 1),   # +1 tick ok
    ])
    bbo = pd.DataFrame([_bbo(999.900, 100.00, 100.25)])
    out = build_canonical_from_rithmic(trades, bbo, instrument_key="NQM6")
    assert out["event_cluster_id"].nunique() == 1
    # Sweep aggregates: 3 ticks → levels_crossed = 3.
    assert (out["levels_crossed"] == 3).all()
    assert out["is_sweep"].all()
    # Cluster VWAP = (100.25+100.50+100.75)/3 = 100.5
    assert math.isclose(out["cluster_vwap"].iloc[0], 100.5)


def test_cluster_pre_bbo_snapshots_first_fill_pre_bbo():
    # The first fill's pre-BBO must become the whole cluster's cluster_pre_*.
    trades = pd.DataFrame([
        _trade(1_000.050, 1_000.000, 100.25, 1, 1),   # pre: 100.00/100.25
        _trade(1_000.051, 1_000.001, 100.50, 1, 1),   # pre: 100.25/100.50 (but cluster_pre stays 100.00/100.25)
    ])
    bbo = pd.DataFrame([
        _bbo(999.900, 100.00, 100.25),
        _bbo(1_000.0505, 100.25, 100.50),
    ])
    out = build_canonical_from_rithmic(trades, bbo, instrument_key="NQM6")
    assert out.iloc[0]["cluster_pre_bid"] == 100.00
    assert out.iloc[0]["cluster_pre_ask"] == 100.25
    assert out.iloc[1]["cluster_pre_bid"] == 100.00
    assert out.iloc[1]["cluster_pre_ask"] == 100.25


def test_stable_bbo_carries_post_bbo_of_previous_cluster_last_row():
    # Cluster 1 ends; cluster 2 must carry cluster-1's last post_bid/ask as stable.
    trades = pd.DataFrame([
        _trade(1_000.050, 1_000.000, 100.25, 1, 1),   # buyer, cluster 1
        _trade(1_001.050, 1_001.000, 100.00, 1, 2),   # seller, cluster 2
    ])
    bbo = pd.DataFrame([
        _bbo(999.900,   100.00, 100.25),  # pre-trade 1
        _bbo(1_000.100, 100.25, 100.50),  # post-trade 1 (will be "stable" for cluster 2)
        _bbo(1_001.100, 100.00, 100.25),  # post-trade 2
    ])
    out = build_canonical_from_rithmic(trades, bbo, instrument_key="NQM6")
    # Cluster 2's stable_* = Cluster 1's last-row post_*.
    c2 = out.iloc[1]
    assert c2["stable_bid"] == 100.25
    assert c2["stable_ask"] == 100.50


def test_book_valid_flags_empty_and_crossed_bbo():
    trades = pd.DataFrame([
        _trade(1_000.050, 1_000.000, 100.25, 1, 1),
        _trade(1_001.050, 1_001.000, 99.50, 1, 2),
    ])
    bbo = pd.DataFrame([
        # No BBO before trade 1 → merge_asof backward → empty BBO → book_valid=False.
        _bbo(1_000.100, 99.75, 99.50),  # crossed BBO for trade 2 — book_valid=False, reason=crossed.
    ])
    out = build_canonical_from_rithmic(trades, bbo, instrument_key="NQM6")
    row1 = out.iloc[0]
    assert not row1["book_valid"]
    assert row1["book_invalid_reason"] == BOOK_INVALID_EMPTY_SIDE
    row2 = out.iloc[1]
    assert not row2["book_valid"]
    assert row2["book_invalid_reason"] == BOOK_INVALID_CROSSED


def test_post_bbo_uses_next_strictly_later_bbo():
    trades = pd.DataFrame([_trade(1_000.050, 1_000.000, 100.25, 1, 1)])
    bbo = pd.DataFrame([
        _bbo(999.900,   100.00, 100.25),   # pre
        _bbo(1_000.050, 100.25, 100.50),   # exactly at trade — allow_exact_matches=False → skip
        _bbo(1_000.200, 100.50, 100.75),   # strictly after → this is post
    ])
    out = build_canonical_from_rithmic(trades, bbo, instrument_key="NQM6")
    row = out.iloc[0]
    assert row["post_bid"] == 100.50
    assert row["post_ask"] == 100.75


def test_empty_trades_returns_empty_schema_frame():
    out = build_canonical_from_rithmic(pd.DataFrame(columns=["recv_ts", "exch_ts", "price", "size", "aggressor"]),
                                       pd.DataFrame(columns=["recv_ts", "bid_price", "ask_price"]),
                                       instrument_key="NQM6")
    assert list(out.columns) == list(CANONICAL_V4_COLUMNS)
    assert out.empty
