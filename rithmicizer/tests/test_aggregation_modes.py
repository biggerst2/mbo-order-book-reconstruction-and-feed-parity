import pandas as pd

from aggregation.mode_registry import build_mode_runner


def _trade_rows():
    return pd.DataFrame(
        [
            {
                "ts_event_ns": 1_000_000_000,
                "ts_recv_ns": 1_000_000_500,
                "price": 18000.00,
                "size": 4,
                "side": 1,
                "best_bid": 17999.75,
                "best_ask": 18000.25,
            },
            {
                "ts_event_ns": 1_000_000_000,
                "ts_recv_ns": 1_000_000_600,
                "price": 18000.00,
                "size": 6,
                "side": 1,
                "best_bid": 17999.75,
                "best_ask": 18000.25,
            },
            {
                "ts_event_ns": 1_003_000_000,
                "ts_recv_ns": 1_003_000_100,
                "price": 18000.25,
                "size": 7,
                "side": 1,
                "best_bid": 18000.00,
                "best_ask": 18000.50,
            },
            {
                "ts_event_ns": 1_006_000_000,
                "ts_recv_ns": 1_006_000_100,
                "price": 18000.50,
                "size": 3,
                "side": 1,
                "best_bid": 18000.25,
                "best_ask": 18000.75,
            },
            {
                "ts_event_ns": 1_030_000_000,
                "ts_recv_ns": 1_030_000_100,
                "price": 17999.75,
                "size": 2,
                "side": -1,
                "best_bid": 17999.50,
                "best_ask": 18000.00,
            },
        ]
    )


def test_same_ts_price_side_groups_exact_timestamp_price_and_side():
    trades = _trade_rows()
    runner = build_mode_runner(
        {
            "type": "same_ts_price_side",
            "name": "same_ts_price_side",
        }
    )

    out = runner(trades, timestamp_field="ts_event_ns")

    assert len(out) == 4
    assert out.iloc[0]["size"] == 10
    assert out.iloc[0]["price"] == 18000.00
    assert out.iloc[0]["side"] == 1


def test_microburst_5ms_groups_adjacent_prices_inside_window():
    trades = _trade_rows()
    runner = build_mode_runner(
        {
            "type": "microburst",
            "name": "microburst_5ms",
            "window_ms": 5,
            "same_side": True,
            "same_price": False,
            "max_price_gap_ticks": 1,
        }
    )

    out = runner(trades, timestamp_field="ts_event_ns")

    assert len(out) == 3
    assert out.iloc[0]["size"] == 17
    assert out.iloc[0]["price_start"] == 18000.00
    assert out.iloc[0]["price_end"] == 18000.25
    assert out.iloc[0]["event_count"] == 3


def test_sweep_chain_groups_continuous_liquidity_take_path():
    trades = _trade_rows()
    runner = build_mode_runner(
        {
            "type": "sweep_chain",
            "name": "sweep_chain_orderflow_path",
            "window_ms": 15,
            "same_side": True,
            "allow_price_walk": True,
            "require_continuous_liquidity_take": True,
            "max_level_gap_ticks": 1,
            "max_gap_ms": 2,
        }
    )

    out = runner(trades, timestamp_field="ts_event_ns")

    assert len(out) == 2
    assert out.iloc[0]["size"] == 20
    assert out.iloc[0]["sweep_levels"] == 3
    assert out.iloc[0]["is_sweep"] is True
