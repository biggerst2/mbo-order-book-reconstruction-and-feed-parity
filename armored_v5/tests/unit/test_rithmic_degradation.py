"""Unit tests for the rithmic_degradation transform."""

from __future__ import annotations

import random

import pytest

from v5.feed.canonical_schema import CanonicalMarketEvent
from v5.feed.parity_validator import NS_PER_MS, NS_PER_SECOND
from v5.feed.rithmic_degradation import degrade_databento_to_rithmic
from v5.feed.rithmic_feed_profile import EmpiricalDistribution, RithmicFeedProfile


def _zero_profile(
    coalescing_prob: float = 0.0,
    coalescing_window_ns: int = 50 * NS_PER_MS,
    order_id_dropout_rate: float = 0.0,
    jitter_samples: tuple[float, ...] = (0.0,),
) -> RithmicFeedProfile:
    quantiles = tuple(
        (i / max(len(jitter_samples) - 1, 1), v)
        for i, v in enumerate(sorted(jitter_samples))
    ) or ((0.0, 0.0), (1.0, 0.0))
    return RithmicFeedProfile(
        symbol="NQM6",
        captures_used=("test",),
        timestamp_jitter_distribution=EmpiricalDistribution(
            samples_n=len(jitter_samples),
            quantiles=quantiles,
            unit="ns",
        ),
        trade_coalescing_probability=coalescing_prob,
        trade_coalescing_window_ns=coalescing_window_ns,
        order_id_dropout_rate=order_id_dropout_rate,
        sequence_gap_rate_per_session=0.0,
        bbo_message_delay_distribution=EmpiricalDistribution(
            samples_n=0, quantiles=(), unit="ns",
        ),
    )


def _db_event(
    ts: int, event_type: str, size: int = 1, side: str = "BID",
    aggressor: str = "UNKNOWN", trade_id: int | None = 42, order_id: int | None = 100,
) -> CanonicalMarketEvent:
    return CanonicalMarketEvent(
        ts_event_ns=ts,
        ts_recv_ns=ts + 50_000,  # 50 µs typical
        source_feed="DATABENTO",
        symbol="NQM6",
        event_type=event_type,  # type: ignore[arg-type]
        side=side,  # type: ignore[arg-type]
        price_ticks=100,
        size_contracts=size,
        order_id=order_id,
        sequence_id=None,
        aggressor_side=aggressor,  # type: ignore[arg-type]
        trade_id=trade_id,
        quality_flags=(),
    )


# ---------------- step 1: drop unreliable fields ----------------

def test_drops_trade_id() -> None:
    profile = _zero_profile()
    events = [_db_event(1_000, "TRADE", aggressor="BUY", trade_id=999)]
    out = list(degrade_databento_to_rithmic(events, profile, rng=random.Random(0)))
    assert len(out) == 1
    assert out[0].trade_id is None


def test_rejects_non_databento_input() -> None:
    profile = _zero_profile()
    rith_event = CanonicalMarketEvent(
        ts_event_ns=1, ts_recv_ns=2, source_feed="RITHMIC", symbol="NQM6",
        event_type="ADD", side="BID", price_ticks=1, size_contracts=1,
        order_id=None, sequence_id=None, aggressor_side="UNKNOWN",
        trade_id=None, quality_flags=(),
    )
    with pytest.raises(ValueError, match="DATABENTO input"):
        list(degrade_databento_to_rithmic([rith_event], profile, rng=random.Random(0)))


# ---------------- step 2: trade coalescing ----------------

def test_coalesces_trades_within_window_when_prob_is_one() -> None:
    profile = _zero_profile(
        coalescing_prob=1.0,
        coalescing_window_ns=50 * NS_PER_MS,
    )
    base = 1_000 * NS_PER_SECOND
    events = [
        _db_event(base, "TRADE", size=2, aggressor="BUY"),
        _db_event(base + 10 * NS_PER_MS, "TRADE", size=3, aggressor="BUY"),
        _db_event(base + 30 * NS_PER_MS, "TRADE", size=5, aggressor="BUY"),
    ]
    out = list(degrade_databento_to_rithmic(events, profile, rng=random.Random(0)))
    # All three should be coalesced because they're within 50ms and same aggressor.
    assert len(out) == 1
    assert out[0].event_type == "TRADE"
    assert out[0].size_contracts == 10
    assert "COALESCED_BURST" in out[0].quality_flags


def test_does_not_coalesce_across_aggressor_side() -> None:
    profile = _zero_profile(coalescing_prob=1.0, coalescing_window_ns=50 * NS_PER_MS)
    base = 1_000 * NS_PER_SECOND
    events = [
        _db_event(base, "TRADE", size=2, aggressor="BUY"),
        _db_event(base + 10 * NS_PER_MS, "TRADE", size=3, aggressor="SELL"),
    ]
    out = list(degrade_databento_to_rithmic(events, profile, rng=random.Random(0)))
    assert len(out) == 2
    assert all("COALESCED_BURST" not in ev.quality_flags for ev in out)


def test_does_not_coalesce_outside_window() -> None:
    profile = _zero_profile(coalescing_prob=1.0, coalescing_window_ns=50 * NS_PER_MS)
    base = 1_000 * NS_PER_SECOND
    events = [
        _db_event(base, "TRADE", size=2, aggressor="BUY"),
        _db_event(base + 100 * NS_PER_MS, "TRADE", size=3, aggressor="BUY"),
    ]
    out = list(degrade_databento_to_rithmic(events, profile, rng=random.Random(0)))
    assert len(out) == 2


def test_non_trade_events_pass_through_and_flush_pending() -> None:
    profile = _zero_profile(coalescing_prob=1.0, coalescing_window_ns=50 * NS_PER_MS)
    base = 1_000 * NS_PER_SECOND
    events = [
        _db_event(base, "TRADE", size=2, aggressor="BUY"),
        _db_event(base + 5 * NS_PER_MS, "ADD"),
        _db_event(base + 10 * NS_PER_MS, "TRADE", size=3, aggressor="BUY"),
    ]
    out = list(degrade_databento_to_rithmic(events, profile, rng=random.Random(0)))
    # Pending TRADE flushed by ADD, then second TRADE on its own.
    assert [ev.event_type for ev in out] == ["TRADE", "ADD", "TRADE"]
    assert out[0].size_contracts == 2
    assert out[2].size_contracts == 3


# ---------------- step 4: timestamp jitter ----------------

def test_jitter_shifts_ts_recv_only() -> None:
    profile = _zero_profile(jitter_samples=(1_000_000.0,))  # +1ms constant
    events = [_db_event(1_000_000_000, "ADD")]
    out = list(degrade_databento_to_rithmic(events, profile, rng=random.Random(0)))
    assert out[0].ts_event_ns == 1_000_000_000  # exchange ts untouched
    assert out[0].ts_recv_ns == 1_000_000_000 + 50_000 + 1_000_000  # +1ms jitter
    assert "TIMESTAMP_JITTERED" in out[0].quality_flags


def test_jitter_never_pushes_recv_before_event() -> None:
    """If jitter would make ts_recv < ts_event, clamp to ts_event."""
    profile = _zero_profile(jitter_samples=(-1_000_000_000.0,))  # -1s
    events = [_db_event(1_000_000_000, "ADD")]
    out = list(degrade_databento_to_rithmic(events, profile, rng=random.Random(0)))
    assert out[0].ts_recv_ns >= out[0].ts_event_ns


# ---------------- step 8: order_id dropout ----------------

def test_order_id_dropout_at_zero_rate_keeps_all_ids() -> None:
    profile = _zero_profile(order_id_dropout_rate=0.0)
    events = [_db_event(1_000_000_000 + i, "ADD", order_id=100 + i) for i in range(50)]
    out = list(degrade_databento_to_rithmic(events, profile, rng=random.Random(0)))
    assert all(ev.order_id is not None for ev in out)
    assert all("DEGRADED_ORDER_ID" not in ev.quality_flags for ev in out)


def test_order_id_dropout_at_full_rate_nulls_all_ids() -> None:
    profile = _zero_profile(order_id_dropout_rate=1.0)
    events = [_db_event(1_000_000_000 + i, "ADD", order_id=100 + i) for i in range(50)]
    out = list(degrade_databento_to_rithmic(events, profile, rng=random.Random(0)))
    assert all(ev.order_id is None for ev in out)
    assert all("DEGRADED_ORDER_ID" in ev.quality_flags for ev in out)


def test_order_id_dropout_only_affects_dbo_events() -> None:
    """TRADE / BBO events are not subject to order_id dropout."""
    profile = _zero_profile(order_id_dropout_rate=1.0)
    events = [
        _db_event(1, "TRADE", aggressor="BUY", order_id=999),
        _db_event(2, "BBO", order_id=999),
    ]
    out = list(degrade_databento_to_rithmic(events, profile, rng=random.Random(0)))
    # order_id pre-set is left intact for non-DBO events.
    assert out[0].order_id == 999
    assert out[1].order_id == 999


# ---------------- reproducibility ----------------

def test_deterministic_with_seeded_rng() -> None:
    profile = _zero_profile(
        coalescing_prob=0.5,
        coalescing_window_ns=50 * NS_PER_MS,
        order_id_dropout_rate=0.1,
        jitter_samples=tuple(float(i * 1_000_000) for i in range(-5, 6)),
    )
    base = 1_000 * NS_PER_SECOND
    events = [
        _db_event(base + i * NS_PER_MS, "TRADE" if i % 3 == 0 else "ADD",
                  aggressor="BUY" if i % 2 == 0 else "SELL",
                  order_id=100 + i)
        for i in range(50)
    ]
    out1 = list(degrade_databento_to_rithmic(events, profile, rng=random.Random(42)))
    out2 = list(degrade_databento_to_rithmic(events, profile, rng=random.Random(42)))
    assert out1 == out2
