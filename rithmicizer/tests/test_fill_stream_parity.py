import pandas as pd

from compare.fill_stream_parity import (
    DEFAULT_LIVE_READY_THRESHOLDS,
    apply_live_readiness,
    build_parity_frame,
    compute_day_session_rows,
    compute_session_metrics,
    rollup_by_mode,
)


def _make_features(rows: list[tuple[str, int, float, float, float, float, float, float, int]]) -> pd.DataFrame:
    cols = [
        "timestamp", "trade_count", "avg_trade_size", "signed_volume",
        "delta_30s", "trade_sign_acf_1", "trade_sign_acf_2",
        "effective_spread", "sweep_levels",
    ]
    df = pd.DataFrame(rows, columns=cols)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def test_compute_session_metrics_perfect_match_pins_all_corrs_to_one():
    rows = [
        ("2026-04-15T13:30:00Z", 5, 2.0, 3.0, 3.0, 1.0, 1.0, 0.5, 0),
        ("2026-04-15T13:30:01Z", 3, 1.0, -1.0, 2.0, -1.0, 1.0, 0.25, 0),
        ("2026-04-15T13:30:02Z", 8, 1.5, 4.0, 6.0, 1.0, -1.0, 0.75, 1),
    ]
    df = _make_features(rows)

    metrics = compute_session_metrics(df, df)

    assert metrics["rows_compared"] == 3
    assert metrics["trade_count_corr"] == 1.0
    assert metrics["avg_trade_size_corr"] == 1.0
    assert metrics["signed_volume_corr"] == 1.0
    assert metrics["effective_spread_corr"] == 1.0
    assert metrics["volume_overlap"] == 1.0
    assert metrics["total_volume_ratio"] == 1.0
    assert metrics["sweep_overlap"] == 1.0


def test_compute_session_metrics_volume_overlap_handles_scale_differences():
    rows_left = [
        ("2026-04-15T13:30:00Z", 10, 2.0, 10.0, 10.0, 1.0, 1.0, 0.5, 0),
        ("2026-04-15T13:30:01Z", 4, 1.0, 2.0, 12.0, 1.0, 1.0, 0.25, 0),
    ]
    rows_right = [
        ("2026-04-15T13:30:00Z", 8, 2.0, 8.0, 8.0, 1.0, 1.0, 0.5, 0),
        ("2026-04-15T13:30:01Z", 5, 1.0, 3.0, 11.0, 1.0, 1.0, 0.25, 0),
    ]
    left = _make_features(rows_left)
    right = _make_features(rows_right)

    metrics = compute_session_metrics(left, right)

    # left total = 10*2 + 4*1 = 24;  right total = 8*2 + 5*1 = 21
    # min_per_bucket = 16 + 4 = 20;  max_per_bucket = 20 + 5 = 25
    assert metrics["total_volume_left"] == 24.0
    assert metrics["total_volume_right"] == 21.0
    assert metrics["volume_overlap"] == round(20 / 25, 6)
    assert round(metrics["total_volume_ratio"], 4) == round(24 / 21, 4)


def test_compute_day_session_rows_filters_rth_vs_sub_session():
    rows = [
        ("2026-04-15T13:30:00Z", 10, 2.0, 10.0, 10.0, 1.0, 1.0, 0.5, 0),
        ("2026-04-15T13:45:00Z", 8, 2.0, 8.0, 8.0, 1.0, 1.0, 0.5, 0),
        ("2026-04-15T14:05:00Z", 5, 1.0, 5.0, 5.0, 1.0, 1.0, 0.25, 0),
    ]
    df = _make_features(rows)
    sessions = {
        "rth": ("09:30:00", "16:00:00"),
        "open": ("09:30:00", "10:00:00"),
        "mid_morning": ("10:00:00", "11:30:00"),
    }

    out = compute_day_session_rows(df, df, "2026-04-15", sessions, mode="raw")

    by_session = {r["session"]: r for r in out}
    assert by_session["rth"]["rows_compared"] == 3
    # open = 09:30–10:00 ET = 13:30–14:00 UTC → 2 rows (13:30 + 13:45).
    assert by_session["open"]["rows_compared"] == 2
    # mid_morning = 10:00–11:30 ET = 14:00–15:30 UTC → 1 row (14:05).
    assert by_session["mid_morning"]["rows_compared"] == 1


def test_apply_live_readiness_flags_each_threshold():
    metrics = {
        "trade_count_corr": 0.95,
        "avg_trade_size_corr": 0.50,   # below 0.70 floor
        "signed_volume_corr": 0.95,
        "delta_30s_corr": 0.95,
        "trade_sign_acf_1_corr": 0.95,
        "trade_sign_acf_2_corr": 0.95,
        "effective_spread_corr": 0.10,  # below 0.50 floor
        "sweep_levels_corr": 0.95,
        "volume_overlap": 0.95,
        "total_volume_ratio": 1.01,
    }

    verdict = apply_live_readiness(metrics)

    assert verdict["avg_trade_size_pass"] is False
    assert verdict["effective_spread_pass"] is False
    assert verdict["trade_count_pass"] is True
    assert verdict["volume_overlap_pass"] is True
    assert verdict["total_volume_ratio_pass"] is True
    assert verdict["day_pass"] is False


def test_build_parity_frame_and_rollup_produce_expected_columns():
    sessions = {"rth": ("09:30:00", "16:00:00")}
    rows = _make_features(
        [
            ("2026-04-15T13:30:00Z", 10, 2.0, 10.0, 10.0, 1.0, 1.0, 0.5, 0),
            ("2026-04-15T13:30:01Z", 8, 2.0, 8.0, 8.0, 1.0, 1.0, 0.5, 0),
        ]
    )
    day_rows = compute_day_session_rows(rows, rows, "2026-04-15", sessions, mode="raw")
    df = build_parity_frame(day_rows)

    assert "day_pass" in df.columns
    assert "effective_spread_pass" in df.columns
    assert df.iloc[0]["day_pass"]

    rollup = rollup_by_mode(df)
    assert not rollup.empty
    assert "days" in rollup.columns
    assert rollup.iloc[0]["days"] == 1
