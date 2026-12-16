import pandas as pd

from compare.effective_spread_variants import compare_es_variants


def test_compare_es_variants_prefers_candidate_with_matching_mid():
    reference = pd.DataFrame(
        [
            {"event_ts_ns": 1_000_000_000, "trade_price": 101.0, "aggressor_side": 1, "pre_mid": 100.5},
            {"event_ts_ns": 2_000_000_000, "trade_price": 100.0, "aggressor_side": -1, "pre_mid": 100.5},
        ]
    )
    candidate = pd.DataFrame(
        [
            {"trade_ts_ns": 1_000_000_000, "price": 101.0, "side": 1, "local_pre_mid": 100.5, "vendor_pre_mid": 100.0},
            {"trade_ts_ns": 2_000_000_000, "price": 100.0, "side": -1, "local_pre_mid": 100.5, "vendor_pre_mid": 101.0},
        ]
    )

    out = compare_es_variants(
        reference,
        candidate,
        reference_mid_cols=["pre_mid"],
        candidate_mid_cols=["local_pre_mid", "vendor_pre_mid"],
        bucket_ms=1000,
    )

    best = out.sort_values("effective_spread_corr", ascending=False).iloc[0]
    assert best["candidate_mid_col"] == "local_pre_mid"
    assert best["effective_spread_corr"] == 1.0
