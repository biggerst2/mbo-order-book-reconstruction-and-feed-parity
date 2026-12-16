import pandas as pd

from features.feature_runner import generate_feature_frame


def test_generate_feature_frame_computes_core_trade_and_sweep_features():
    events = pd.DataFrame(
        [
            {
                "ts_event_ns": 1_000_000_000,
                "ts_recv_ns": 1_000_000_100,
                "price": 100.0,
                "size": 4,
                "side": 1,
                "best_bid": 99.0,
                "best_ask": 101.0,
                "is_sweep": False,
                "sweep_levels": 0,
            },
            {
                "ts_event_ns": 2_000_000_000,
                "ts_recv_ns": 2_000_000_100,
                "price": 101.0,
                "size": 6,
                "side": -1,
                "best_bid": 100.0,
                "best_ask": 102.0,
                "is_sweep": True,
                "sweep_levels": 2,
            },
            {
                "ts_event_ns": 3_000_000_000,
                "ts_recv_ns": 3_000_000_100,
                "price": 102.0,
                "size": 10,
                "side": 1,
                "best_bid": 101.0,
                "best_ask": 103.0,
                "is_sweep": False,
                "sweep_levels": 0,
            },
        ]
    )

    out = generate_feature_frame(events, timestamp_field="ts_event_ns", bin_size="1s")

    assert list(out.columns) == [
        "timestamp",
        "trade_count",
        "avg_trade_size",
        "signed_volume",
        "delta_30s",
        "trade_sign_acf_1",
        "trade_sign_acf_2",
        "effective_spread",
        "sweep_levels",
    ]
    assert len(out) == 3
    assert out.iloc[0]["trade_count"] == 1
    assert out.iloc[1]["avg_trade_size"] == 6
    assert out.iloc[2]["signed_volume"] == 10
    assert out.iloc[2]["delta_30s"] == 8
    assert out.iloc[1]["effective_spread"] == 0.0
    assert out.iloc[1]["sweep_levels"] == 2


def test_trade_sign_acf_uses_recent_trade_sides():
    events = pd.DataFrame(
        [
            {
                "ts_event_ns": 1_000_000_000,
                "ts_recv_ns": 1_000_000_100,
                "price": 100.0,
                "size": 1,
                "side": 1,
                "best_bid": 99.0,
                "best_ask": 101.0,
                "is_sweep": False,
                "sweep_levels": 0,
            },
            {
                "ts_event_ns": 2_000_000_000,
                "ts_recv_ns": 2_000_000_100,
                "price": 100.0,
                "size": 1,
                "side": 1,
                "best_bid": 99.0,
                "best_ask": 101.0,
                "is_sweep": False,
                "sweep_levels": 0,
            },
            {
                "ts_event_ns": 3_000_000_000,
                "ts_recv_ns": 3_000_000_100,
                "price": 100.0,
                "size": 1,
                "side": -1,
                "best_bid": 99.0,
                "best_ask": 101.0,
                "is_sweep": False,
                "sweep_levels": 0,
            },
        ]
    )

    out = generate_feature_frame(events, timestamp_field="ts_event_ns", bin_size="1s")

    assert out.iloc[1]["trade_sign_acf_1"] == 1.0
    assert out.iloc[2]["trade_sign_acf_1"] == -1.0


def test_generate_feature_frame_uses_true_effective_spread_not_quoted_spread():
    events = pd.DataFrame(
        [
            {
                "ts_event_ns": 1_000_000_000,
                "ts_recv_ns": 1_000_000_100,
                "price": 100.75,
                "size": 2,
                "side": 1,
                "best_bid": 100.0,
                "best_ask": 101.0,
                "is_sweep": False,
                "sweep_levels": 0,
            },
            {
                "ts_event_ns": 1_100_000_000,
                "ts_recv_ns": 1_100_000_100,
                "price": 100.25,
                "size": 3,
                "side": -1,
                "best_bid": 100.0,
                "best_ask": 101.0,
                "is_sweep": False,
                "sweep_levels": 0,
            },
        ]
    )

    out = generate_feature_frame(events, timestamp_field="ts_event_ns", bin_size="1s")

    assert out.iloc[0]["effective_spread"] == 0.5
