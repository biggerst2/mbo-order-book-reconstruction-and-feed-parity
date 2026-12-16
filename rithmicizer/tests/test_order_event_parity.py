import pandas as pd

from compare.order_event_parity import (
    build_databento_bucket_features,
    build_rithmic_canonical_v5_bucket_features,
    build_rithmic_shadow_bucket_features,
    compare_bucket_features,
)


def test_compare_bucket_features_matches_perfect_shadow_order_event_parity():
    db = pd.DataFrame(
        {
            "ts_event": pd.to_datetime(
                [
                    "2026-04-15T13:30:00.100Z",
                    "2026-04-15T13:30:00.200Z",
                    "2026-04-15T13:30:00.300Z",
                    "2026-04-15T13:30:00.400Z",
                    "2026-04-15T13:30:00.500Z",
                    "2026-04-15T13:30:00.600Z",
                ]
            ),
            "action": ["A", "M", "C", "T", "F", "T"],
            "side": ["B", "B", "B", "B", "A", "A"],
            "size": [5.0, 3.0, 2.0, 4.0, 4.0, 1.0],
        }
    )
    rith_mbo = pd.DataFrame(
        {
            "exch_ts": pd.to_datetime(
                [
                    "2026-04-15T13:30:00.100Z",
                    "2026-04-15T13:30:00.200Z",
                    "2026-04-15T13:30:00.300Z",
                ]
            ),
            "update_type": [1, 2, 3],
            "size": [5.0, 3.0, 2.0],
        }
    )
    rith_trades = pd.DataFrame(
        {
            "exch_ts": pd.to_datetime(
                [
                    "2026-04-15T13:30:00.400Z",
                    "2026-04-15T13:30:00.600Z",
                ]
            ),
            "price": [26000.25, 26000.00],
            "size": [4.0, 1.0],
            "aggressor": [1, 2],
        }
    )

    left = build_databento_bucket_features(db, bucket_ms=1000)
    right = build_rithmic_shadow_bucket_features(rith_mbo, rith_trades, bucket_ms=1000)
    metrics = compare_bucket_features(left, right, bucket_ms=1000)

    assert metrics["rows_compared"] == 1
    assert metrics["trade_count_corr"] == 1.0
    assert metrics["signed_volume_corr"] == 1.0
    assert metrics["add_count_corr"] == 1.0
    assert metrics["modify_count_corr"] == 1.0
    assert metrics["delete_count_corr"] == 1.0
    assert metrics["cancel_to_add_ratio_corr"] == 1.0


def test_canonical_v5_bucket_features_use_depth_size_not_broken_helper_volume_fields():
    frame = pd.DataFrame(
        {
            "event_ts_ns": [
                1_776_261_000_100_000_000,
                1_776_261_000_200_000_000,
                1_776_261_000_300_000_000,
                1_776_261_000_400_000_000,
            ],
            "canonical_event_type": ["ADD", "MODIFY", "DELETE", "TRADE"],
            "depth_size": [5.0, 3.0, 2.0, 0.0],
            "add_volume": [0.0, 0.0, 0.0, 0.0],
            "modify_volume": [0.0, 0.0, 0.0, 0.0],
            "cancel_volume": [0.0, 0.0, 0.0, 0.0],
            "trade_size": [0.0, 0.0, 0.0, 4.0],
            "aggressor_side": [0, 0, 0, 1],
        }
    )

    bucketed = build_rithmic_canonical_v5_bucket_features(frame, bucket_ms=1000)
    row = bucketed.iloc[0]

    assert row["add_volume"] == 5.0
    assert row["modify_volume"] == 3.0
    assert row["delete_volume"] == 2.0
    assert row["trade_count"] == 1.0
    assert row["signed_volume"] == 4.0
