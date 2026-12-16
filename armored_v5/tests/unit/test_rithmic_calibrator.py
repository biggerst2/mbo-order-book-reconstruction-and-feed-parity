"""Unit tests for the RithmicFeedProfile calibrator (synthetic streams)."""

from __future__ import annotations

import math

from v5.feed.canonical_schema import CanonicalMarketEvent
from v5.feed.parity_validator import NS_PER_MS, NS_PER_SECOND
from v5.feed.rithmic_calibrator import (
    _DayMeasurement,
    _aggregate,
    _count_databento_trades_with_windows,
    _walk_rithmic,
)
from v5.feed.rithmic_calibrator import PairedDayCapture


def _ev(
    ts_event: int, ts_recv: int, feed: str, event_type: str,
    side: str = "BID", size: int = 1, order_id: int | None = 42,
    sequence_id: int | None = None, flags: tuple[str, ...] = (),
) -> CanonicalMarketEvent:
    return CanonicalMarketEvent(
        ts_event_ns=ts_event,
        ts_recv_ns=ts_recv,
        source_feed=feed,  # type: ignore[arg-type]
        symbol="NQM6",
        event_type=event_type,  # type: ignore[arg-type]
        side=side,  # type: ignore[arg-type]
        price_ticks=100,
        size_contracts=size,
        order_id=order_id,
        sequence_id=sequence_id,
        aggressor_side="UNKNOWN" if event_type != "TRADE" else "BUY",
        trade_id=None,
        quality_flags=flags,
    )


def test_walk_rithmic_counts_event_types() -> None:
    base = 1_000 * NS_PER_SECOND
    events = [
        _ev(base + 1, base + 51_000_000, "RITHMIC", "ADD"),
        _ev(base + 2, base + 52_000_000, "RITHMIC", "MODIFY"),
        _ev(base + 3, base + 53_000_000, "RITHMIC", "CANCEL"),
        _ev(base + 4, base + 54_000_000, "RITHMIC", "TRADE"),
        _ev(base + 5, base + 55_000_000, "RITHMIC", "BBO"),
    ]
    m = _DayMeasurement(day="test")
    out = list(_walk_rithmic(iter(events), m, jitter_sample_every=1, bbo_sample_every=1))
    assert len(out) == 5
    assert m.rith_event_count == 5
    assert m.rith_trade_count == 1
    assert m.rith_bbo_count == 1
    assert m.rith_dbo_count == 3


def test_walk_rithmic_counts_degraded_order_id() -> None:
    base = 1_000 * NS_PER_SECOND
    events = [
        _ev(base + 1, base + 50_000_000, "RITHMIC", "ADD", flags=()),
        _ev(base + 2, base + 50_000_000, "RITHMIC", "ADD",
            flags=("DEGRADED_ORDER_ID",), order_id=None),
    ]
    m = _DayMeasurement(day="test")
    list(_walk_rithmic(iter(events), m, jitter_sample_every=1, bbo_sample_every=1))
    assert m.rith_dropped_order_id == 1


def test_walk_rithmic_detects_sequence_gaps() -> None:
    """Counts gap OCCURRENCES (sequence_step > 1), not missed numbers."""
    base = 1_000 * NS_PER_SECOND
    events = [
        _ev(base + 1, base + 50_000_000, "RITHMIC", "ADD", sequence_id=100),
        _ev(base + 2, base + 50_000_000, "RITHMIC", "ADD", sequence_id=101),
        # Gap occurrence 1: 101 -> 105
        _ev(base + 3, base + 50_000_000, "RITHMIC", "ADD", sequence_id=105),
        # No gap
        _ev(base + 4, base + 50_000_000, "RITHMIC", "ADD", sequence_id=106),
        # Gap occurrence 2: 106 -> 110
        _ev(base + 5, base + 50_000_000, "RITHMIC", "ADD", sequence_id=110),
    ]
    m = _DayMeasurement(day="test")
    list(_walk_rithmic(iter(events), m, jitter_sample_every=1, bbo_sample_every=1))
    assert m.rith_sequence_gaps == 2


def test_count_databento_trades_with_windows() -> None:
    """Three Databento trades within 30ms should match one Rithmic trade and
    contribute one coalescing-window sample."""
    base = 1_000 * NS_PER_SECOND
    rithmic_trade_ts = [base + 10 * NS_PER_MS]
    db_events = [
        _ev(base + 5 * NS_PER_MS, base + 5 * NS_PER_MS, "DATABENTO", "TRADE"),
        _ev(base + 10 * NS_PER_MS, base + 10 * NS_PER_MS, "DATABENTO", "TRADE"),
        _ev(base + 25 * NS_PER_MS, base + 25 * NS_PER_MS, "DATABENTO", "TRADE"),
        # Outside 50ms window: shouldn't match.
        _ev(base + 70 * NS_PER_MS, base + 70 * NS_PER_MS, "DATABENTO", "TRADE"),
    ]
    m = _DayMeasurement(day="test")
    _count_databento_trades_with_windows(
        iter(db_events), rithmic_trade_ts, m, match_window_ns=50 * NS_PER_MS,
    )
    assert m.db_trade_count == 4
    # 3 trades matched the single Rithmic trade -> window = max - min = 20ms
    assert len(m.coalescing_window_samples) == 1
    assert m.coalescing_window_samples[0] == float(20 * NS_PER_MS)


def test_aggregate_centers_jitter_distribution() -> None:
    """Raw lag has a 2-second offset (clock skew). Aggregate must center it."""
    base = 1_000 * NS_PER_SECOND
    skew = 2 * NS_PER_SECOND
    # Synthetic lag = skew + true_jitter where true_jitter in [-5ms, +5ms].
    lags = [skew + (i % 11 - 5) * NS_PER_MS for i in range(11)]
    m = _DayMeasurement(day="test")
    for lag in lags:
        m.jitter_samples.append(float(lag))
    profile = _aggregate(
        symbol="NQM6",
        captures=[PairedDayCapture(day="test", rithmic_files=(), databento_files=())],
        measurements=[m],
    )
    # Median of centered samples should be ~0.
    centered_median = profile.timestamp_jitter_distribution.median()
    assert abs(centered_median) < 1e-3, f"got {centered_median}"
    # Notes should record the raw skew.
    assert any("raw_median_lag_ns=" in n for n in profile.notes)


def test_aggregate_trade_coalescing_probability() -> None:
    """If Databento has 2x trades vs Rithmic, coalescing_probability ≈ 0.5."""
    m = _DayMeasurement(day="test")
    m.rith_trade_count = 100
    m.db_trade_count = 200
    profile = _aggregate(
        symbol="NQM6",
        captures=[PairedDayCapture(day="test", rithmic_files=(), databento_files=())],
        measurements=[m],
    )
    assert math.isclose(profile.trade_coalescing_probability, 0.5, abs_tol=1e-9)


def test_aggregate_order_id_dropout_rate() -> None:
    m = _DayMeasurement(day="test")
    m.rith_dbo_count = 1000
    m.rith_dropped_order_id = 23
    profile = _aggregate(
        symbol="NQM6",
        captures=[PairedDayCapture(day="test", rithmic_files=(), databento_files=())],
        measurements=[m],
    )
    assert math.isclose(profile.order_id_dropout_rate, 0.023, abs_tol=1e-9)


def test_aggregate_sequence_gap_rate_averaged() -> None:
    m1 = _DayMeasurement(day="day1")
    m1.rith_sequence_gaps = 10
    m2 = _DayMeasurement(day="day2")
    m2.rith_sequence_gaps = 30
    profile = _aggregate(
        symbol="NQM6",
        captures=[
            PairedDayCapture(day="day1", rithmic_files=(), databento_files=()),
            PairedDayCapture(day="day2", rithmic_files=(), databento_files=()),
        ],
        measurements=[m1, m2],
    )
    assert profile.sequence_gap_rate_per_session == 20.0


def test_aggregate_empty_measurements_raises() -> None:
    import pytest
    with pytest.raises(ValueError, match="No measurements"):
        _aggregate(symbol="NQM6", captures=[], measurements=[])
