"""Unit tests for parity validator (plan §1.7.12 step 6).

Synthetic streams let us verify the math against ground truth before running
on real captures.
"""

from __future__ import annotations

import math

import pytest

from v5.feed.canonical_schema import CanonicalMarketEvent
from v5.feed.parity_validator import (
    NS_PER_MS,
    NS_PER_SECOND,
    _pearson,
    _percentile,
    compute_parity_report,
    render_markdown,
)


def _bbo(
    ts_ns: int, feed: str, side: str, price_ticks: int, size: int = 1,
) -> CanonicalMarketEvent:
    return CanonicalMarketEvent(
        ts_event_ns=ts_ns,
        ts_recv_ns=ts_ns + 50 * NS_PER_MS,    # 50ms latency
        source_feed=feed,  # type: ignore[arg-type]
        symbol="NQM6",
        event_type="BBO",
        side=side,  # type: ignore[arg-type]
        price_ticks=price_ticks,
        size_contracts=size,
        order_id=None,
        sequence_id=None,
        aggressor_side="UNKNOWN",
        trade_id=None,
        quality_flags=(),
    )


def _trade(
    ts_ns: int, feed: str, size: int, price_ticks: int = 100,
) -> CanonicalMarketEvent:
    return CanonicalMarketEvent(
        ts_event_ns=ts_ns,
        ts_recv_ns=ts_ns + 50 * NS_PER_MS,
        source_feed=feed,  # type: ignore[arg-type]
        symbol="NQM6",
        event_type="TRADE",
        side="UNKNOWN",
        price_ticks=price_ticks,
        size_contracts=size,
        order_id=None,
        sequence_id=None,
        aggressor_side="BUY",
        trade_id=None,
        quality_flags=(),
    )


# -------------------- helper math --------------------

def test_percentile_basic() -> None:
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert _percentile(vals, 50) == 3.0
    assert _percentile(vals, 0) == 1.0
    assert _percentile(vals, 100) == 5.0


def test_percentile_interpolation() -> None:
    # 95th percentile of 100 evenly-spaced values [0..99] should be ~94.05.
    vals = [float(i) for i in range(100)]
    p95 = _percentile(vals, 95)
    assert 93.5 < p95 < 94.5, f"got {p95}"


def test_pearson_perfect_positive() -> None:
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    ys = [2.0, 4.0, 6.0, 8.0, 10.0]
    assert math.isclose(_pearson(xs, ys), 1.0, abs_tol=1e-9)


def test_pearson_perfect_negative() -> None:
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    ys = [5.0, 4.0, 3.0, 2.0, 1.0]
    assert math.isclose(_pearson(xs, ys), -1.0, abs_tol=1e-9)


def test_pearson_zero_variance_is_nan() -> None:
    xs = [1.0, 1.0, 1.0]
    ys = [1.0, 2.0, 3.0]
    assert math.isnan(_pearson(xs, ys))


# -------------------- BBO parity --------------------

def test_bbo_parity_identical_feeds() -> None:
    """Identical event streams should yield zero mid diff and perfect counts."""
    start = 1_000 * NS_PER_SECOND
    end = start + 10 * NS_PER_SECOND
    events: list[CanonicalMarketEvent] = []
    for i in range(10):
        ts = start + i * NS_PER_SECOND + 100 * NS_PER_MS
        events.append(_bbo(ts, "RITHMIC", "BID", 100))
        events.append(_bbo(ts, "RITHMIC", "ASK", 102))
    db_events: list[CanonicalMarketEvent] = []
    for i in range(10):
        ts = start + i * NS_PER_SECOND + 100 * NS_PER_MS
        db_events.append(_bbo(ts, "DATABENTO", "BID", 100))
        db_events.append(_bbo(ts, "DATABENTO", "ASK", 102))
    report = compute_parity_report(
        rithmic_events=events,
        databento_events=db_events,
        symbol="NQM6",
        date_str="2026-04-22",
        start_ns=start,
        end_ns=end,
    )
    assert report.bbo_parity is not None
    assert report.bbo_parity.median_diff_ticks == 0.0
    assert report.bbo_parity.p95_abs_diff_ticks == 0.0
    assert report.bbo_parity.spread_diff_median_ticks == 0.0


def test_bbo_parity_constant_offset() -> None:
    """Databento systematically 1 tick lower than Rithmic -> median diff -1.0."""
    start = 1_000 * NS_PER_SECOND
    end = start + 10 * NS_PER_SECOND
    rith: list[CanonicalMarketEvent] = []
    db: list[CanonicalMarketEvent] = []
    for i in range(10):
        ts = start + i * NS_PER_SECOND + 100 * NS_PER_MS
        rith.extend([_bbo(ts, "RITHMIC", "BID", 100), _bbo(ts, "RITHMIC", "ASK", 102)])
        db.extend([_bbo(ts, "DATABENTO", "BID", 99), _bbo(ts, "DATABENTO", "ASK", 101)])
    report = compute_parity_report(
        rithmic_events=rith, databento_events=db,
        symbol="NQM6", date_str="2026-04-22",
        start_ns=start, end_ns=end,
    )
    assert report.bbo_parity is not None
    assert report.bbo_parity.median_diff_ticks == -1.0
    assert report.bbo_parity.spread_diff_median_ticks == 0.0


def test_bbo_parity_carries_forward() -> None:
    """A bin with no new BBO inherits the prior mid; the empty bin still scores."""
    start = 1_000 * NS_PER_SECOND
    end = start + 5 * NS_PER_SECOND
    # Both feeds publish once at t=start, then go silent.
    rith = [_bbo(start, "RITHMIC", "BID", 100), _bbo(start, "RITHMIC", "ASK", 102)]
    db = [_bbo(start, "DATABENTO", "BID", 100), _bbo(start, "DATABENTO", "ASK", 102)]
    report = compute_parity_report(
        rithmic_events=rith, databento_events=db,
        symbol="NQM6", date_str="2026-04-22",
        start_ns=start, end_ns=end,
    )
    assert report.bbo_parity is not None
    # 5 bins aligned (one per second), all with mid_diff = 0.
    assert report.bbo_parity.n_aligned_bins == 5
    assert report.bbo_parity.median_diff_ticks == 0.0


# -------------------- count parity --------------------

def _trade_burst(
    start: int, feed: str, per_second: list[int], size_per_trade: int,
) -> list[CanonicalMarketEvent]:
    """Emit `per_second[i]` trades into bin i, all of `size_per_trade` contracts."""
    out: list[CanonicalMarketEvent] = []
    for i, n in enumerate(per_second):
        for j in range(n):
            ts = start + i * NS_PER_SECOND + (j + 1) * NS_PER_MS
            out.append(_trade(ts, feed, size_per_trade))
    return out


def test_trade_count_parity_identical() -> None:
    """Variable-but-equal trade counts per bin -> perfect correlation."""
    start = 1_000 * NS_PER_SECOND
    end = start + 10 * NS_PER_SECOND
    per_sec = [1, 3, 2, 5, 4, 1, 7, 2, 3, 6]  # variance > 0
    rith = _trade_burst(start, "RITHMIC", per_sec, size_per_trade=2)
    db = _trade_burst(start, "DATABENTO", per_sec, size_per_trade=2)
    report = compute_parity_report(
        rithmic_events=rith, databento_events=db,
        symbol="NQM6", date_str="2026-04-22",
        start_ns=start, end_ns=end,
    )
    assert report.count_parity is not None
    assert math.isclose(report.count_parity.trade_count_corr, 1.0, abs_tol=1e-9)
    assert math.isclose(report.count_parity.volume_corr, 1.0, abs_tol=1e-9)


def test_trade_count_parity_scaled_volumes() -> None:
    """If size is exactly 2x on Databento per trade, correlation is still 1.0."""
    start = 1_000 * NS_PER_SECOND
    end = start + 10 * NS_PER_SECOND
    per_sec = [1, 3, 2, 5, 4, 1, 7, 2, 3, 6]
    rith = _trade_burst(start, "RITHMIC", per_sec, size_per_trade=2)
    db = _trade_burst(start, "DATABENTO", per_sec, size_per_trade=4)
    report = compute_parity_report(
        rithmic_events=rith, databento_events=db,
        symbol="NQM6", date_str="2026-04-22",
        start_ns=start, end_ns=end,
    )
    assert report.count_parity is not None
    assert math.isclose(report.count_parity.trade_count_corr, 1.0, abs_tol=1e-9)
    assert math.isclose(report.count_parity.volume_corr, 1.0, abs_tol=1e-9)


# -------------------- latency --------------------

def test_latency_distribution() -> None:
    start = 1_000 * NS_PER_SECOND
    end = start + 1 * NS_PER_SECOND
    # Build events whose recv-event lag varies: 10ms, 20ms, ..., 100ms.
    rith: list[CanonicalMarketEvent] = []
    for i, lag_ms in enumerate([10, 20, 30, 40, 50, 60, 70, 80, 90, 100]):
        ts = start + i * 10 * NS_PER_MS
        rith.append(CanonicalMarketEvent(
            ts_event_ns=ts,
            ts_recv_ns=ts + lag_ms * NS_PER_MS,
            source_feed="RITHMIC",
            symbol="NQM6",
            event_type="BBO",
            side="BID",
            price_ticks=100,
            size_contracts=1,
            order_id=None,
            sequence_id=None,
            aggressor_side="UNKNOWN",
            trade_id=None,
            quality_flags=(),
        ))
    report = compute_parity_report(
        rithmic_events=rith, databento_events=[],
        symbol="NQM6", date_str="2026-04-22",
        start_ns=start, end_ns=end,
    )
    assert report.rithmic_latency is not None
    lat = report.rithmic_latency
    assert lat.n == 10
    assert lat.median_ms == 55.0
    assert lat.min_ms == 10.0
    assert lat.max_ms == 100.0
    assert lat.mean_ms == pytest.approx(55.0)


# -------------------- acceptance gates --------------------

def test_acceptance_summary_pass() -> None:
    """A perfectly aligned synthetic stream should satisfy every §1.7.9 gate."""
    start = 1_000 * NS_PER_SECOND
    end = start + 60 * NS_PER_SECOND
    rith: list[CanonicalMarketEvent] = []
    db: list[CanonicalMarketEvent] = []
    # Trade-count-per-second needs to vary or Pearson is undefined.
    trade_counts = [(i % 7) + 1 for i in range(60)]
    for i in range(60):
        ts = start + i * NS_PER_SECOND
        rith.extend([_bbo(ts, "RITHMIC", "BID", 100), _bbo(ts, "RITHMIC", "ASK", 102)])
        db.extend([_bbo(ts, "DATABENTO", "BID", 100), _bbo(ts, "DATABENTO", "ASK", 102)])
        for j in range(trade_counts[i]):
            rith.append(_trade(ts + (j + 1) * NS_PER_MS, "RITHMIC", 2))
            db.append(_trade(ts + (j + 1) * NS_PER_MS, "DATABENTO", 2))
    report = compute_parity_report(
        rithmic_events=rith, databento_events=db,
        symbol="NQM6", date_str="2026-04-22",
        start_ns=start, end_ns=end,
    )
    summary = report.acceptance_summary()
    failing = [k for k, (ok, _) in summary.items() if not ok]
    assert not failing, f"unexpected gate failures: {failing}"


def test_acceptance_summary_fails_when_mid_offset_large() -> None:
    """A 2-tick mid offset should fail the 1-tick p95 gate."""
    start = 1_000 * NS_PER_SECOND
    end = start + 60 * NS_PER_SECOND
    rith: list[CanonicalMarketEvent] = []
    db: list[CanonicalMarketEvent] = []
    for i in range(60):
        ts = start + i * NS_PER_SECOND
        rith.extend([_bbo(ts, "RITHMIC", "BID", 100), _bbo(ts, "RITHMIC", "ASK", 102)])
        db.extend([_bbo(ts, "DATABENTO", "BID", 102), _bbo(ts, "DATABENTO", "ASK", 104)])
    report = compute_parity_report(
        rithmic_events=rith, databento_events=db,
        symbol="NQM6", date_str="2026-04-22",
        start_ns=start, end_ns=end,
    )
    summary = report.acceptance_summary()
    assert summary["mid_price_p95 <= 1.00 tick"][0] is False


# -------------------- rendering --------------------

def test_render_markdown_includes_required_sections() -> None:
    start = 1_000 * NS_PER_SECOND
    end = start + 5 * NS_PER_SECOND
    rith = [_bbo(start, "RITHMIC", "BID", 100), _bbo(start, "RITHMIC", "ASK", 102)]
    db = [_bbo(start, "DATABENTO", "BID", 100), _bbo(start, "DATABENTO", "ASK", 102)]
    report = compute_parity_report(
        rithmic_events=rith, databento_events=db,
        symbol="NQM6", date_str="2026-04-22",
        start_ns=start, end_ns=end,
    )
    md = render_markdown(report)
    for section in (
        "## 1. BBO parity",
        "## 2. Trade-count parity",
        "## 3. Volume parity",
        "## 4. Timestamp lag",
        "## §1.7.9 acceptance gates",
        "## 5-10. Deferred sections (Phase 3+)",
    ):
        assert section in md, f"missing section: {section}"
