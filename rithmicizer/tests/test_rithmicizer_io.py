import pandas as pd

from rithmicizer_io import (
    build_databento_fill_canonical,
    build_databento_trade_quote_frame,
    build_rithmic_trade_canonical,
    build_rithmic_trade_quote_frame,
)


def test_build_databento_fill_canonical_emits_pre_fill_bbo_and_aggressor_side():
    events = pd.DataFrame(
        [
            {
                "ts_recv": pd.Timestamp("2026-04-15T13:29:59.000000000Z"),
                "ts_event": pd.Timestamp("2026-04-15T13:29:58.900000000Z"),
                "action": "A",
                "side": "B",
                "price": 99.0,
                "size": 2,
                "order_id": 1,
            },
            {
                "ts_recv": pd.Timestamp("2026-04-15T13:29:59.100000000Z"),
                "ts_event": pd.Timestamp("2026-04-15T13:29:59.000000000Z"),
                "action": "A",
                "side": "A",
                "price": 101.0,
                "size": 3,
                "order_id": 2,
            },
            {
                "ts_recv": pd.Timestamp("2026-04-15T13:30:00.000000000Z"),
                "ts_event": pd.Timestamp("2026-04-15T13:29:59.900000000Z"),
                "action": "F",
                "side": "A",
                "price": 101.0,
                "size": 1,
                "order_id": 2,
            },
            {
                "ts_recv": pd.Timestamp("2026-04-15T13:30:00.100000000Z"),
                "ts_event": pd.Timestamp("2026-04-15T13:30:00.000000000Z"),
                "action": "F",
                "side": "B",
                "price": 99.0,
                "size": 2,
                "order_id": 1,
            },
        ]
    )

    out = build_databento_fill_canonical(events)

    assert len(out) == 2
    assert out.iloc[0]["side"] == 1
    assert out.iloc[0]["best_bid"] == 99.0
    assert out.iloc[0]["best_ask"] == 101.0
    assert out.iloc[1]["side"] == -1
    assert out.iloc[1]["best_bid"] == 99.0
    assert out.iloc[1]["best_ask"] == 101.0

    rich = build_databento_trade_quote_frame(events)
    assert rich.iloc[0]["post_best_bid"] == 99.0
    assert rich.iloc[0]["post_best_ask"] == 101.0
    assert rich.iloc[1]["post_best_bid"] == 0.0
    assert rich.iloc[1]["post_best_ask"] == 101.0


def test_build_databento_trade_quote_frame_drops_maybe_bad_book_adds_and_uses_rec_price_on_fill():
    # F_MAYBE_BAD_BOOK (0x04) must still cause us to drop the A so the order
    # never pollutes book state. F_SNAPSHOT (0x20) on its own is legitimate
    # and must NOT be dropped — it reconstructs real resting orders.
    # Separately, an F emitted for a normal order must use rec.price, not the
    # stored resting_price, so that stale prices from strategy-leg Ms don't
    # leak into the emitted trade price.
    real_bid_price = 26178.75
    real_ask_price = 26179.50
    events = pd.DataFrame(
        [
            # Real TOB on both sides.
            {
                "ts_recv": pd.Timestamp("2026-04-15T13:30:00.000000000Z"),
                "ts_event": pd.Timestamp("2026-04-15T13:30:00.000000000Z"),
                "action": "A", "side": "B", "price": real_bid_price, "size": 5,
                "order_id": 100, "flags": 128,
            },
            {
                "ts_recv": pd.Timestamp("2026-04-15T13:30:00.000000000Z"),
                "ts_event": pd.Timestamp("2026-04-15T13:30:00.000000000Z"),
                "action": "A", "side": "A", "price": real_ask_price, "size": 5,
                "order_id": 101, "flags": 128,
            },
            # Maybe-bad-book A: must be silently dropped (F_MAYBE_BAD_BOOK=0x04).
            {
                "ts_recv": pd.Timestamp("2026-04-15T13:30:00.100000000Z"),
                "ts_event": pd.Timestamp("2026-04-15T13:30:00.100000000Z"),
                "action": "A", "side": "B", "price": 25800.0, "size": 1,
                "order_id": 1, "flags": 0x04,
            },
            # M for the dropped order — no-op (order_id not in orders).
            {
                "ts_recv": pd.Timestamp("2026-04-15T13:45:11.667000000Z"),
                "ts_event": pd.Timestamp("2026-04-15T13:45:11.666000000Z"),
                "action": "M", "side": "B", "price": 2605.0, "size": 1,
                "order_id": 1, "flags": 128,
            },
            # Normal resting ask added and filled — rec.price must drive the
            # emitted trade_price, the pre_best_bid/ask must reflect real TOB.
            {
                "ts_recv": pd.Timestamp("2026-04-15T15:38:00.000000000Z"),
                "ts_event": pd.Timestamp("2026-04-15T15:38:00.000000000Z"),
                "action": "A", "side": "A", "price": real_ask_price, "size": 1,
                "order_id": 2, "flags": 128,
            },
            {
                "ts_recv": pd.Timestamp("2026-04-15T15:38:48.321972247Z"),
                "ts_event": pd.Timestamp("2026-04-15T15:38:48.321746193Z"),
                "action": "F", "side": "A", "price": real_ask_price, "size": 1,
                "order_id": 2, "flags": 0,
            },
        ]
    )

    rich = build_databento_trade_quote_frame(events)

    # Only the normal ask fill should emit; the dropped-A order_id=1 must not.
    assert len(rich) == 1
    row = rich.iloc[0]
    assert row["price"] == real_ask_price
    assert row["side"] == 1, "resting ask filled → aggressor buy"
    assert row["pre_best_bid"] == real_bid_price
    assert row["pre_best_ask"] == real_ask_price

    canonical = build_databento_fill_canonical(events)
    assert len(canonical) == 1
    es_row = canonical.iloc[0]
    mid = (es_row["best_bid"] + es_row["best_ask"]) / 2.0
    effective_spread = 2.0 * es_row["side"] * (es_row["price"] - mid)
    # Pre-fix this path would have produced ~47000 via resting_price leak.
    assert abs(effective_spread) < 5.0, f"effective_spread outlier: {effective_spread}"


def test_build_databento_trade_quote_frame_keeps_snapshot_adds_and_rec_price_wins_on_fill():
    # Snapshot reconstruction adds (F_SNAPSHOT = 0x20, often co-set with
    # F_BAD_TS_RECV = 0x08, so flags=40) represent real resting limit orders
    # deep in the book. The pre-fix behaviour dropped them silently which
    # erased ~2.6k legitimate orders per day on NQM6. This test locks in that
    # a snapshot add is kept, a strategy-leg M that moves it far from market
    # does not corrupt the emitted F row, and rec.price wins on the F.
    real_bid_price = 26178.75
    real_ask_price = 26179.50
    events = pd.DataFrame(
        [
            {
                "ts_recv": pd.Timestamp("2026-04-15T13:30:00.000000000Z"),
                "ts_event": pd.Timestamp("2026-04-15T13:30:00.000000000Z"),
                "action": "A", "side": "B", "price": real_bid_price, "size": 5,
                "order_id": 100, "flags": 0x80,
            },
            {
                "ts_recv": pd.Timestamp("2026-04-15T13:30:00.000000000Z"),
                "ts_event": pd.Timestamp("2026-04-15T13:30:00.000000000Z"),
                "action": "A", "side": "A", "price": real_ask_price, "size": 5,
                "order_id": 101, "flags": 0x80,
            },
            # Snapshot add at 25800 (F_SNAPSHOT | F_BAD_TS_RECV = 0x20 | 0x08 = 40).
            {
                "ts_recv": pd.Timestamp("2026-04-15T13:30:00.100000000Z"),
                "ts_event": pd.Timestamp("2026-04-15T13:30:00.100000000Z"),
                "action": "A", "side": "B", "price": 25800.0, "size": 1,
                "order_id": 7, "flags": 40,
            },
            # Strategy-leg M moves it to an absurd price; book state may drift
            # but best_bid/best_ask stay anchored by real TOB orders (100/101).
            {
                "ts_recv": pd.Timestamp("2026-04-15T13:45:11.666000000Z"),
                "ts_event": pd.Timestamp("2026-04-15T13:45:11.666000000Z"),
                "action": "M", "side": "B", "price": 2605.0, "size": 1,
                "order_id": 7, "flags": 0x80,
            },
            # F at real market price; rec.price must be emitted.
            {
                "ts_recv": pd.Timestamp("2026-04-15T15:38:48.321972247Z"),
                "ts_event": pd.Timestamp("2026-04-15T15:38:48.321746193Z"),
                "action": "F", "side": "B", "price": real_ask_price, "size": 1,
                "order_id": 7, "flags": 0,
            },
        ]
    )

    rich = build_databento_trade_quote_frame(events)

    assert len(rich) == 1
    row = rich.iloc[0]
    assert row["price"] == real_ask_price
    assert row["pre_best_bid"] == real_bid_price
    assert row["pre_best_ask"] == real_ask_price

    canonical = build_databento_fill_canonical(events)
    assert len(canonical) == 1
    es_row = canonical.iloc[0]
    mid = (es_row["best_bid"] + es_row["best_ask"]) / 2.0
    effective_spread = 2.0 * es_row["side"] * (es_row["price"] - mid)
    assert abs(effective_spread) < 5.0, f"effective_spread outlier: {effective_spread}"


def test_build_rithmic_trade_canonical_asof_joins_bbo_and_filters_zero_trades():
    trades = pd.DataFrame(
        [
            {
                "recv_ts": 1_000.050,
                "exch_ts": 1_000.000,
                "price": 100.5,
                "size": 4,
                "aggressor": 1,
                "cum_volume": 10,
            },
            {
                "recv_ts": 1_000.060,
                "exch_ts": 1_000.010,
                "price": 0.0,
                "size": 0,
                "aggressor": 1,
                "cum_volume": 10,
            },
            {
                "recv_ts": 1_000.070,
                "exch_ts": 1_000.020,
                "price": 99.5,
                "size": 3,
                "aggressor": 2,
                "cum_volume": 13,
            },
        ]
    )
    bbo = pd.DataFrame(
        [
            {
                "recv_ts": 999.900,
                "exch_ts": 999.900,
                "bid_price": 100.0,
                "bid_size": 5,
                "ask_price": 100.5,
                "ask_size": 6,
            },
            {
                "recv_ts": 1_000.065,
                "exch_ts": 1_000.060,
                "bid_price": 99.5,
                "bid_size": 7,
                "ask_price": 100.0,
                "ask_size": 8,
            },
        ]
    )

    out = build_rithmic_trade_canonical(trades, bbo)

    assert len(out) == 2
    assert out.iloc[0]["side"] == 1
    assert out.iloc[0]["best_bid"] == 100.0
    assert out.iloc[0]["best_ask"] == 100.5
    assert out.iloc[1]["side"] == -1
    assert out.iloc[1]["best_bid"] == 99.5
    assert out.iloc[1]["best_ask"] == 100.0

    rich = build_rithmic_trade_quote_frame(trades, bbo)
    assert list(rich.columns) == [
        "ts_event_ns",
        "ts_recv_ns",
        "price",
        "size",
        "side",
        "best_bid",
        "best_ask",
    ]
