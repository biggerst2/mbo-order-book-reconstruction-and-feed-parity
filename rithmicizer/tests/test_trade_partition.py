import pandas as pd

from compare.trade_partition import (
    build_time_price_side_grid,
    compute_partition_score,
    partition_trades_to_episodes,
)


def test_build_time_price_side_grid_aggregates_volume_and_vwap():
    frame = pd.DataFrame(
        [
            {"ts_recv_ns": 1_000_000_000, "side": 1, "price": 100.0, "size": 2.0},
            {"ts_recv_ns": 1_040_000_000, "side": 1, "price": 100.0, "size": 3.0},
            {"ts_recv_ns": 1_060_000_000, "side": -1, "price": 99.75, "size": 1.0},
        ]
    )

    out = build_time_price_side_grid(frame, bucket_ms=100)

    assert len(out) == 2
    buy = out[out["side"] == 1].iloc[0]
    assert buy["volume"] == 5.0
    assert buy["vwap"] == 100.0


def test_partition_trades_to_episodes_merges_same_side_price_walk():
    frame = pd.DataFrame(
        [
            {"ts_recv_ns": 1_000_000_000, "side": 1, "price": 100.0, "size": 2.0, "mid": 99.75},
            {"ts_recv_ns": 1_003_000_000, "side": 1, "price": 100.25, "size": 3.0, "mid": 100.0},
            {"ts_recv_ns": 1_020_000_000, "side": -1, "price": 100.0, "size": 1.0, "mid": 100.25},
        ]
    )

    out = partition_trades_to_episodes(
        frame,
        window_ms=10,
        max_gap_ms=5,
        price_rule="price_walk",
        vwap_rule="volume_weighted",
    )

    assert len(out) == 2
    first = out.iloc[0]
    assert first["side"] == 1
    assert first["total_volume"] == 5.0
    assert first["episode_price"] == 100.15
    assert first["levels_crossed"] == 2


def test_compute_partition_score_rewards_overlap_and_vwap_similarity():
    metrics = {
        "volume_overlap": 0.9,
        "buy_volume_corr": 0.8,
        "sell_volume_corr": 0.85,
        "vwap_similarity": 0.95,
        "episode_count_similarity": 0.75,
        "effective_spread_corr": 0.7,
    }

    score = compute_partition_score(metrics)

    assert round(score, 4) == 0.8425
