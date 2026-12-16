import pandas as pd

from compare.feature_metrics import compare_feature_frames


def test_compare_feature_frames_returns_core_metrics():
    left = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2026-04-15T13:30:00Z", "2026-04-15T13:30:01Z", "2026-04-15T13:30:02Z"]
            ),
            "trade_count": [1, 2, 3],
            "avg_trade_size": [4.0, 5.0, 6.0],
            "signed_volume": [4.0, -3.0, 6.0],
            "delta_30s": [4.0, 1.0, 7.0],
            "trade_sign_acf_1": [0.0, 1.0, -1.0],
            "trade_sign_acf_2": [0.0, 0.0, -1.0],
            "effective_spread": [2.0, 2.0, 2.0],
            "sweep_levels": [0, 2, 0],
        }
    )
    right = left.copy()

    result = compare_feature_frames(left, right)

    assert result["rows_compared"] == 3
    assert result["feature_corr_mean"] == 1.0
    assert result["trade_sign_acf_1_corr"] == 1.0
    assert result["delta_30s_corr"] == 1.0
    assert result["effective_spread_corr"] == 1.0
    assert result["sweep_overlap"] == 1.0
