import pandas as pd

from compare.quote_alignment import compute_effective_spread, summarize_trade_metrics


def test_compute_effective_spread_uses_trade_side_and_midquote():
    frame = pd.DataFrame(
        [
            {"price": 101.0, "side": 1, "best_bid": 100.0, "best_ask": 101.0},
            {"price": 100.0, "side": -1, "best_bid": 100.0, "best_ask": 101.0},
        ]
    )

    out = compute_effective_spread(frame, "best_bid", "best_ask")

    assert out.iloc[0] == 1.0
    assert out.iloc[1] == 1.0


def test_summarize_trade_metrics_bins_and_averages_quote_fields():
    frame = pd.DataFrame(
        [
            {
                "timestamp_ns": 1_000_000_000,
                "side": 1,
                "price": 101.0,
                "best_bid": 100.0,
                "best_ask": 101.0,
            },
            {
                "timestamp_ns": 1_020_000_000,
                "side": -1,
                "price": 100.0,
                "best_bid": 100.0,
                "best_ask": 101.0,
            },
        ]
    )

    out = summarize_trade_metrics(frame, bin_size="100ms")

    assert len(out) == 1
    assert out.iloc[0]["effective_spread"] == 1.0
    assert out.iloc[0]["spread"] == 1.0
    assert out.iloc[0]["mid"] == 100.5
