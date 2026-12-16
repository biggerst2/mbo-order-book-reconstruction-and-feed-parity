import pandas as pd

from compare.trade_coordinate import (
    build_price_only_overlap,
    build_time_only_lag_sweep,
    metadata_sanity,
)


def test_metadata_sanity_reports_ranges_and_volume():
    frame = pd.DataFrame(
        [
            {"ts_recv_ns": 1_000_000_000, "price": 100.0, "size": 2.0},
            {"ts_recv_ns": 2_000_000_000, "price": 101.0, "size": 3.0},
        ]
    )

    out = metadata_sanity(frame, label="db", tick_size=0.25)

    assert out["label"] == "db"
    assert out["rows"] == 2
    assert out["min_price"] == 100.0
    assert out["max_price"] == 101.0
    assert out["total_volume"] == 5.0


def test_build_time_only_lag_sweep_finds_correct_lag():
    left = pd.DataFrame(
        [
            {"ts_recv_ns": 1_000_000_000, "size": 2.0, "side": 1},
            {"ts_recv_ns": 2_000_000_000, "size": 3.0, "side": -1},
        ]
    )
    right = pd.DataFrame(
        [
            {"ts_recv_ns": 2_000_000_000, "size": 2.0, "side": 1},
            {"ts_recv_ns": 3_000_000_000, "size": 3.0, "side": -1},
        ]
    )

    out = build_time_only_lag_sweep(left, right, bucket_ms=1000, lags_ms=[0, 1000])

    best = out.sort_values("total_volume_corr", ascending=False).iloc[0]
    assert best["lag_ms"] == 1000
    assert best["total_volume_corr"] == 1.0


def test_build_price_only_overlap_uses_integer_ticks():
    left = pd.DataFrame(
        [
            {"price": 100.0, "size": 2.0},
            {"price": 100.25, "size": 3.0},
        ]
    )
    right = pd.DataFrame(
        [
            {"price": 100.0, "size": 1.0},
            {"price": 100.25, "size": 3.0},
        ]
    )

    out = build_price_only_overlap(left, right, tick_size=0.25)

    assert out["matched_ticks"] == 2
    assert out["volume_overlap"] == 0.8
