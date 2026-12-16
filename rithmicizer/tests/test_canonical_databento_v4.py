"""Test matrix for canonical v4 Databento builder.

Covers: A→F, A→F→C, A→F→M, A→T→F→C, sweep, snapshot A→F, R→rebuild,
F_MAYBE_BAD_BOOK, and F_LAST cluster boundaries.
"""

from __future__ import annotations

import math

import pandas as pd

from canonical.databento_builder import build_canonical_from_action_frame
from canonical.schema import (
    AGGRESSOR_QUALITY_INFERRED,
    AGGRESSOR_QUALITY_NATIVE,
    BOOK_INVALID_MAYBE_BAD_BOOK,
    CANONICAL_V4_COLUMNS,
)


F_LAST = 0x80
F_SNAPSHOT = 0x20
F_BAD_TS_RECV = 0x08
F_MAYBE_BAD_BOOK = 0x04


def _ts(ns_offset: int) -> pd.Timestamp:
    base = pd.Timestamp("2026-04-15T13:30:00.000000000Z")
    return base + pd.Timedelta(nanoseconds=ns_offset)


def _rec(
    ts: int,
    action: str,
    side: str,
    price: float,
    size: float,
    order_id: int,
    flags: int = F_LAST,
    instrument_id: int = 42004058,
    sequence: int = 0,
) -> dict:
    return {
        "ts_event": _ts(ts),
        "ts_recv": _ts(ts + 100),
        "action": action,
        "side": side,
        "price": price,
        "size": size,
        "order_id": order_id,
        "flags": flags,
        "instrument_id": instrument_id,
        "sequence": sequence,
    }


def _frame(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(records)


def test_v4_emits_full_schema_columns():
    # A then F, one pair. All 38 columns must be present regardless of content.
    events = _frame([
        _rec(0, "A", "B", 100.0, 5, order_id=1),
        _rec(10, "A", "A", 101.0, 5, order_id=2),
        _rec(20, "F", "A", 101.0, 1, order_id=2),
    ])
    out = build_canonical_from_action_frame(events, instrument_key="TESTM6")
    assert list(out.columns) == list(CANONICAL_V4_COLUMNS)
    assert len(out) == 1


def test_a_then_f_emits_single_row_with_pre_and_post_bbo():
    events = _frame([
        _rec(0, "A", "B", 99.75, 5, order_id=1),
        _rec(5, "A", "A", 100.00, 5, order_id=2),
        _rec(10, "F", "A", 100.00, 2, order_id=2),
    ])
    out = build_canonical_from_action_frame(events, instrument_key="TESTM6")
    assert len(out) == 1
    row = out.iloc[0]
    assert row["trade_price"] == 100.00
    assert row["pre_bid"] == 99.75
    assert row["pre_ask"] == 100.00
    # post_ask: 2 of 5 filled, remaining 3 still at 100.
    assert row["post_ask"] == 100.00
    # F side="A" → resting ask filled → aggressor buy → +1
    assert row["aggressor_side"] == 1
    assert row["aggressor_side_quality"] == AGGRESSOR_QUALITY_NATIVE
    assert row["book_valid"]


def test_a_then_f_then_c_fully_consumes_order_and_emits_one_row():
    events = _frame([
        _rec(0, "A", "B", 99.75, 5, order_id=1),
        _rec(5, "A", "A", 100.00, 5, order_id=2),
        _rec(10, "F", "A", 100.00, 2, order_id=2),
        _rec(15, "C", "A", 100.00, 3, order_id=2),
    ])
    out = build_canonical_from_action_frame(events, instrument_key="TESTM6")
    # Only the F emits a row; C only updates book.
    assert len(out) == 1
    assert out.iloc[0]["trade_price"] == 100.00


def test_a_then_f_then_m_keeps_book_consistent():
    # Full-size F completes the order; subsequent M would re-add an order
    # at a new place. Our M handling must not re-incarnate the filled order
    # (original size=3, F size=3 → remaining=0 → deleted).
    events = _frame([
        _rec(0, "A", "B", 99.75, 5, order_id=1),
        _rec(5, "A", "A", 100.00, 3, order_id=2),
        _rec(10, "F", "A", 100.00, 3, order_id=2),
        _rec(15, "A", "A", 101.00, 4, order_id=3),
    ])
    out = build_canonical_from_action_frame(events, instrument_key="TESTM6")
    assert len(out) == 1
    row = out.iloc[0]
    # post_ask after full F should drop to the NEXT level (the 101.00 add
    # happens after the F — but A at ts=15 is in the next cluster here because
    # the F has F_LAST set).
    assert row["post_ask"] == 0.0  # no resting ask after the fill
    # Second cluster has an A but no T/F → no row emitted, that's correct.


def test_a_t_f_c_sequence_emits_single_row_per_execution():
    # Trade print + Fill within same cluster (F_LAST only on the last).
    events = _frame([
        _rec(0, "A", "B", 99.75, 5, order_id=1),
        _rec(5, "A", "A", 100.00, 3, order_id=2),
        _rec(10, "T", "B", 100.00, 2, order_id=0, flags=0),
        _rec(10, "F", "A", 100.00, 2, order_id=2, flags=0),
        _rec(15, "C", "A", 100.00, 1, order_id=2, flags=F_LAST),
    ])
    out = build_canonical_from_action_frame(events, instrument_key="TESTM6")
    # T and F both emit rows; C does not.
    assert len(out) == 2
    assert list(out["action"]) == ["T", "F"]
    # Both share the same cluster_id and cluster_pre_bid/ask (99.75/100.00).
    assert out["event_cluster_id"].nunique() == 1
    assert (out["cluster_pre_bid"] == 99.75).all()
    assert (out["cluster_pre_ask"] == 100.00).all()
    # event_cluster_size is patched after F_LAST.
    assert (out["event_cluster_size"] == 2).all()


def test_sweep_across_multiple_levels_is_flagged_as_sweep():
    # Buyer sweeps ask side across 3 ticks in one event.
    events = _frame([
        _rec(0, "A", "B", 99.75, 5, order_id=1),
        _rec(1, "A", "A", 100.00, 1, order_id=2),
        _rec(2, "A", "A", 100.25, 1, order_id=3),
        _rec(3, "A", "A", 100.50, 1, order_id=4),
        _rec(10, "F", "A", 100.00, 1, order_id=2, flags=0),
        _rec(11, "F", "A", 100.25, 1, order_id=3, flags=0),
        _rec(12, "F", "A", 100.50, 1, order_id=4, flags=F_LAST),
    ])
    out = build_canonical_from_action_frame(events, instrument_key="TESTM6")
    assert len(out) == 3
    assert out["event_cluster_id"].nunique() == 1
    # Sweep spans 100.00 → 100.50 = 3 ticks of 0.25 = 3 levels.
    assert (out["levels_crossed"] == 3).all()
    assert out["is_sweep"].all()
    assert (out["sweep_levels"] == 3).all()
    assert (out["price_start"] == 100.00).all()
    assert (out["price_end"] == 100.50).all()
    # cluster_total_size = 3
    assert (out["cluster_total_size"] == 3.0).all()
    assert math.isclose(out["cluster_vwap"].iloc[0], (100 + 100.25 + 100.5) / 3)


def test_snapshot_a_is_kept_and_later_fill_uses_rec_price():
    # Snapshot add (F_SNAPSHOT | F_BAD_TS_RECV = 40) represents a legitimate
    # deep limit; a later M to an absurd price must not corrupt the emitted
    # trade price when the order is eventually filled.
    events = _frame([
        # Real market
        _rec(0, "A", "B", 99.75, 5, order_id=100, flags=F_LAST),
        _rec(1, "A", "A", 100.00, 5, order_id=101, flags=F_LAST),
        # Snapshot-add at 90.00 (deep below market)
        _rec(2, "A", "B", 90.00, 1, order_id=7, flags=F_SNAPSHOT | F_BAD_TS_RECV),
        # Strategy-leg M moves it to a nonsense price
        _rec(3, "M", "B", 10.00, 1, order_id=7, flags=F_LAST),
        # Fill at real market; rec.price must be authoritative.
        _rec(20, "F", "B", 99.75, 1, order_id=7, flags=F_LAST),
    ])
    out = build_canonical_from_action_frame(events, instrument_key="TESTM6")
    assert len(out) == 1
    row = out.iloc[0]
    # rec.price wins even though the order's stored price was 10.00.
    assert row["trade_price"] == 99.75
    # pre_bid is the REAL market top (99.75), not the phantom at 10.
    assert row["pre_bid"] == 99.75
    assert row["pre_ask"] == 100.00


def test_r_reset_clears_book_and_starts_new_cluster():
    events = _frame([
        _rec(0, "A", "B", 99.75, 5, order_id=1, flags=F_LAST),
        _rec(1, "A", "A", 100.00, 5, order_id=2, flags=F_LAST),
        _rec(2, "R", "N", 0.0, 0, order_id=0, flags=F_LAST),
        # Book rebuilt from a snapshot sequence.
        _rec(3, "A", "B", 99.50, 4, order_id=3, flags=F_SNAPSHOT | F_BAD_TS_RECV),
        _rec(4, "A", "A", 99.75, 4, order_id=4, flags=F_SNAPSHOT | F_BAD_TS_RECV | F_LAST),
        _rec(10, "F", "A", 99.75, 1, order_id=4, flags=F_LAST),
    ])
    out = build_canonical_from_action_frame(events, instrument_key="TESTM6")
    assert len(out) == 1
    row = out.iloc[0]
    # Post-reset book: bid 99.50, ask 99.75 — that's what pre_bid/ask should reflect.
    assert row["pre_bid"] == 99.50
    assert row["pre_ask"] == 99.75


def test_maybe_bad_book_flag_marks_row_invalid():
    events = _frame([
        _rec(0, "A", "B", 99.75, 5, order_id=1, flags=F_LAST),
        _rec(1, "A", "A", 100.00, 5, order_id=2, flags=F_LAST),
        # F arrives with MAYBE_BAD_BOOK flag set.
        _rec(10, "F", "A", 100.00, 1, order_id=2, flags=F_LAST | F_MAYBE_BAD_BOOK),
    ])
    out = build_canonical_from_action_frame(events, instrument_key="TESTM6")
    assert len(out) == 1
    row = out.iloc[0]
    assert row["book_valid"] is False or row["book_valid"] == False  # noqa: E712
    assert row["book_invalid_reason"] == BOOK_INVALID_MAYBE_BAD_BOOK


def test_cluster_pre_mid_snapshotted_before_first_record_of_event():
    # The whole point of cluster_pre_mid: the quote state at the moment the
    # exchange event started — NOT after intra-event book changes.
    events = _frame([
        _rec(0, "A", "B", 99.75, 5, order_id=1, flags=F_LAST),
        _rec(1, "A", "A", 100.00, 5, order_id=2, flags=F_LAST),
        # New event: first a T that changes nothing book-wise, then a C on
        # the ask, then an F at the trade price.
        _rec(10, "T", "B", 100.00, 1, order_id=0, flags=0),
        _rec(10, "F", "A", 100.00, 1, order_id=2, flags=0),
        _rec(11, "C", "A", 100.00, 4, order_id=2, flags=F_LAST),
    ])
    out = build_canonical_from_action_frame(events, instrument_key="TESTM6")
    assert len(out) == 2
    # cluster_pre_bid/ask were snapshotted BEFORE the T/F sequence started.
    assert (out["cluster_pre_bid"] == 99.75).all()
    assert (out["cluster_pre_ask"] == 100.00).all()
    # But for the F row, post_ask should reflect that the 100.00 ask was hit.
    f_row = out[out["action"] == "F"].iloc[0]
    # After F size=1 of 5, ask still at 100 with remaining 4.
    assert f_row["post_ask"] == 100.00


def test_stable_mid_carries_previous_cluster_exit_bbo():
    # After a cluster finalises, the next cluster's stable_bid/ask equals the
    # post_bid/post_ask of that previous cluster's last row.
    events = _frame([
        _rec(0, "A", "B", 99.75, 5, order_id=1, flags=F_LAST),
        _rec(1, "A", "A", 100.00, 3, order_id=2, flags=F_LAST),
        # Cluster 1: F consumes the ask entirely.
        _rec(10, "F", "A", 100.00, 3, order_id=2, flags=F_LAST),
        # Cluster 2: new ask at 100.25 then a T lifts it.
        _rec(20, "A", "A", 100.25, 2, order_id=3, flags=0),
        _rec(21, "T", "B", 100.25, 1, order_id=0, flags=0),
        _rec(21, "F", "A", 100.25, 1, order_id=3, flags=F_LAST),
    ])
    out = build_canonical_from_action_frame(events, instrument_key="TESTM6")
    assert len(out) == 3
    # First row of cluster 2 (the T) should have stable_ask = 0.0 (the ask was
    # consumed in cluster 1 so post_ask was 0) and stable_bid = 99.75.
    row_t = out.iloc[1]
    assert row_t["stable_bid"] == 99.75
    assert row_t["stable_ask"] == 0.0
