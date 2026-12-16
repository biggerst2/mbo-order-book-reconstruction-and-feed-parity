"""Unit tests for the training-time perturbation layer."""

from __future__ import annotations

import random

from v5.feed.canonical_schema import CanonicalMarketEvent
from v5.feed.parity_validator import NS_PER_MS, NS_PER_SECOND
from v5.feed.perturbation_layer import PerturbationConfig, perturb_batch


def _ev(ts_event: int, event_type: str = "ADD", order_id: int | None = 100,
        sequence_id: int | None = 1) -> CanonicalMarketEvent:
    return CanonicalMarketEvent(
        ts_event_ns=ts_event,
        ts_recv_ns=ts_event + 50_000,
        source_feed="RITHMIC",
        symbol="NQM6",
        event_type=event_type,  # type: ignore[arg-type]
        side="BID",
        price_ticks=100,
        size_contracts=1,
        order_id=order_id,
        sequence_id=sequence_id,
        aggressor_side="UNKNOWN",
        trade_id=None,
        quality_flags=(),
    )


# ---------------- validation skipping ----------------

def test_does_nothing_during_validation() -> None:
    base = 1_000 * NS_PER_SECOND
    events = [_ev(base + i * NS_PER_MS) for i in range(20)]
    out = perturb_batch(events, is_training=False, rng=random.Random(0))
    assert out == events


def test_config_apply_during_training_false_disables() -> None:
    base = 1_000 * NS_PER_SECOND
    events = [_ev(base + i * NS_PER_MS) for i in range(20)]
    cfg = PerturbationConfig(apply_during_training=False)
    out = perturb_batch(events, config=cfg, is_training=True, rng=random.Random(0))
    assert out == events


# ---------------- micro-jitter ----------------

def test_micro_jitter_preserves_event_count() -> None:
    base = 1_000 * NS_PER_SECOND
    events = [_ev(base + i * 100_000) for i in range(20)]  # 100 µs spacing
    out = perturb_batch(events, rng=random.Random(0))
    assert len(out) == 20


def test_micro_jitter_keeps_events_outside_window_in_order() -> None:
    """Events 10ms apart should never be reordered (2ms window)."""
    base = 1_000 * NS_PER_SECOND
    events = [_ev(base + i * 10 * NS_PER_MS) for i in range(5)]
    cfg = PerturbationConfig(message_coalescing_prob=0.0, sequence_mask_prob=0.0)
    out = perturb_batch(events, config=cfg, rng=random.Random(0))
    # No reordering possible — windows of 1 each.
    assert [ev.ts_event_ns for ev in out] == [ev.ts_event_ns for ev in events]


# ---------------- message coalescing ----------------

def test_coalescing_at_full_probability_clumps_timestamps() -> None:
    base = 1_000 * NS_PER_SECOND
    events = [_ev(base + i * 100 * NS_PER_MS) for i in range(20)]  # 100ms apart
    cfg = PerturbationConfig(
        micro_jitter_window_ms=0,
        message_coalescing_prob=1.0,
        message_coalescing_max_run=5,
        sequence_mask_prob=0.0,
    )
    out = perturb_batch(events, config=cfg, rng=random.Random(0))
    assert len(out) == len(events)
    # At least one run of events with the same ts_event_ns.
    seen_ts = [ev.ts_event_ns for ev in out]
    assert len(set(seen_ts)) < len(events)


def test_coalescing_at_zero_probability_is_noop() -> None:
    base = 1_000 * NS_PER_SECOND
    events = [_ev(base + i * 100 * NS_PER_MS) for i in range(20)]
    cfg = PerturbationConfig(
        micro_jitter_window_ms=0,
        message_coalescing_prob=0.0,
        sequence_mask_prob=0.0,
    )
    out = perturb_batch(events, config=cfg, rng=random.Random(0))
    assert [ev.ts_event_ns for ev in out] == [ev.ts_event_ns for ev in events]


# ---------------- sequence/order_id masking ----------------

def test_sequence_mask_at_full_probability_clears_ids() -> None:
    base = 1_000 * NS_PER_SECOND
    events = [_ev(base + i * NS_PER_MS, order_id=100 + i, sequence_id=200 + i)
              for i in range(50)]
    cfg = PerturbationConfig(
        micro_jitter_window_ms=0,
        message_coalescing_prob=0.0,
        sequence_mask_prob=1.0,
    )
    out = perturb_batch(events, config=cfg, rng=random.Random(7))
    # Every event masked -> at least one of (order_id, sequence_id) is None.
    for ev in out:
        assert ev.order_id is None or ev.sequence_id is None


def test_sequence_mask_attaches_degraded_flag() -> None:
    base = 1_000 * NS_PER_SECOND
    events = [_ev(base + i * NS_PER_MS, order_id=100 + i, sequence_id=200 + i)
              for i in range(100)]
    cfg = PerturbationConfig(
        micro_jitter_window_ms=0,
        message_coalescing_prob=0.0,
        sequence_mask_prob=1.0,
    )
    out = perturb_batch(events, config=cfg, rng=random.Random(5))
    flagged = sum(1 for ev in out if "DEGRADED_ORDER_ID" in ev.quality_flags)
    # At least some events should be flagged (target = order_id or both cases).
    assert flagged > 0


# ---------------- reproducibility ----------------

def test_perturb_is_deterministic_with_seeded_rng() -> None:
    base = 1_000 * NS_PER_SECOND
    events = [_ev(base + i * 100_000,
                  event_type="TRADE" if i % 3 == 0 else "ADD",
                  order_id=100 + i, sequence_id=200 + i)
              for i in range(40)]
    out1 = perturb_batch(events, rng=random.Random(99))
    out2 = perturb_batch(events, rng=random.Random(99))
    assert out1 == out2


# ---------------- preserves event count ----------------

def test_perturb_never_creates_or_drops_events() -> None:
    base = 1_000 * NS_PER_SECOND
    events = [_ev(base + i * 50_000) for i in range(100)]
    out = perturb_batch(events, rng=random.Random(0))
    assert len(out) == 100
