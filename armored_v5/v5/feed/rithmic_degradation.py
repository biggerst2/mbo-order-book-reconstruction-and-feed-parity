"""Rithmic degradation transform (plan §1.7.4).

Transforms a Databento-canonical event stream into a Rithmic-equivalent
canonical event stream — i.e., applies the structural and timing differences
captured in ``RithmicFeedProfile`` so that historical Databento data looks
statistically equivalent to live Rithmic.

Plan §1.7.4 steps (in order):

  1. Drop fields unavailable in Rithmic.
  2. Aggregate trades to match Rithmic print behavior (coalescing).
  3. Recompute trade sign using Rithmic logic.   (already canonical-aligned)
  4. Apply timestamp jitter sampled from profile.timestamp_jitter_distribution.
  5. Rebuild BBO using the live code path.       (no-op at canonical layer)
  6. Convert sizes/prices to same units.         (no-op; canonical is unified)
  7. Mark uncertain events with quality_flags.
  8. Apply order_id dropout per profile.order_id_dropout_rate.
  9. Inject simulated sequence gaps.             (deferred — small effect)

This module's transform is callable as a stream-in / stream-out generator:

    degraded = degrade_databento_to_rithmic(events, profile, rng)
    for ev in degraded: ...

The transform is deterministic given the same RNG seed, which the perturbation
layer (plan §1.7.5) needs for reproducibility.
"""

from __future__ import annotations

import bisect
import random
from collections.abc import Iterable, Iterator
from typing import Final

from v5.feed.canonical_schema import CanonicalMarketEvent
from v5.feed.rithmic_feed_profile import EmpiricalDistribution, RithmicFeedProfile

# Plan §1.7.4 step 1: list of fields the Rithmic adapter cannot reliably
# populate. The degradation transform replaces these with None / UNKNOWN /
# canonical sentinels on every Databento event so training never relies on
# information that will be missing at inference time.
_RITHMIC_UNRELIABLE_FIELDS: Final[frozenset[str]] = frozenset({
    "trade_id",       # Rithmic does not surface a stable per-trade id.
})


def _sample_from_empirical(
    dist: EmpiricalDistribution,
    rng: random.Random,
) -> float:
    """Inverse-CDF sampling from a quantile-based empirical distribution.

    For an empty distribution returns 0.
    """
    if not dist.quantiles:
        return 0.0
    u = rng.random()
    # bisect on cdf column.
    cdfs = [q[0] for q in dist.quantiles]
    vals = [q[1] for q in dist.quantiles]
    i = bisect.bisect_left(cdfs, u)
    if i == 0:
        return float(vals[0])
    if i >= len(cdfs):
        return float(vals[-1])
    # Linear interpolation between adjacent quantile points.
    q0, q1 = cdfs[i - 1], cdfs[i]
    v0, v1 = vals[i - 1], vals[i]
    if q1 == q0:
        return float(v0)
    t = (u - q0) / (q1 - q0)
    return float(v0 + t * (v1 - v0))


def _drop_unreliable_fields(event: CanonicalMarketEvent) -> CanonicalMarketEvent:
    """Step 1: zero out trade_id (and any other Rithmic-unsupported field)."""
    if event.trade_id is None:
        return event
    return CanonicalMarketEvent(
        ts_event_ns=event.ts_event_ns,
        ts_recv_ns=event.ts_recv_ns,
        source_feed=event.source_feed,
        symbol=event.symbol,
        event_type=event.event_type,
        side=event.side,
        price_ticks=event.price_ticks,
        size_contracts=event.size_contracts,
        order_id=event.order_id,
        sequence_id=event.sequence_id,
        aggressor_side=event.aggressor_side,
        trade_id=None,
        quality_flags=event.quality_flags,
    )


def _maybe_dropout_order_id(
    event: CanonicalMarketEvent,
    profile: RithmicFeedProfile,
    rng: random.Random,
) -> CanonicalMarketEvent:
    """Step 8: with probability `order_id_dropout_rate`, null the order_id
    and add DEGRADED_ORDER_ID to quality_flags."""
    if event.order_id is None:
        return event
    if event.event_type not in {"ADD", "MODIFY", "CANCEL"}:
        return event
    if rng.random() >= profile.order_id_dropout_rate:
        return event
    flags = event.quality_flags
    if "DEGRADED_ORDER_ID" not in flags:
        flags = flags + ("DEGRADED_ORDER_ID",)
    return CanonicalMarketEvent(
        ts_event_ns=event.ts_event_ns,
        ts_recv_ns=event.ts_recv_ns,
        source_feed=event.source_feed,
        symbol=event.symbol,
        event_type=event.event_type,
        side=event.side,
        price_ticks=event.price_ticks,
        size_contracts=event.size_contracts,
        order_id=None,
        sequence_id=event.sequence_id,
        aggressor_side=event.aggressor_side,
        trade_id=event.trade_id,
        quality_flags=flags,
    )


def _apply_timestamp_jitter(
    event: CanonicalMarketEvent,
    profile: RithmicFeedProfile,
    rng: random.Random,
) -> CanonicalMarketEvent:
    """Step 4: shift ts_recv_ns by a jitter sample from the empirical dist.

    ts_event_ns is the exchange-side stamp and is left untouched; only the
    local-arrival stamp is jittered."""
    delta = _sample_from_empirical(profile.timestamp_jitter_distribution, rng)
    if delta == 0.0:
        return event
    new_recv = max(event.ts_event_ns, int(event.ts_recv_ns + delta))
    flags = event.quality_flags
    if "TIMESTAMP_JITTERED" not in flags:
        flags = flags + ("TIMESTAMP_JITTERED",)
    return CanonicalMarketEvent(
        ts_event_ns=event.ts_event_ns,
        ts_recv_ns=new_recv,
        source_feed=event.source_feed,
        symbol=event.symbol,
        event_type=event.event_type,
        side=event.side,
        price_ticks=event.price_ticks,
        size_contracts=event.size_contracts,
        order_id=event.order_id,
        sequence_id=event.sequence_id,
        aggressor_side=event.aggressor_side,
        trade_id=event.trade_id,
        quality_flags=flags,
    )


def _maybe_coalesce_trade(
    pending: CanonicalMarketEvent | None,
    incoming: CanonicalMarketEvent,
    profile: RithmicFeedProfile,
    rng: random.Random,
) -> tuple[CanonicalMarketEvent | None, list[CanonicalMarketEvent]]:
    """Step 2: trade coalescing.

    If ``pending`` is a TRADE and ``incoming`` is also a TRADE within
    ``coalescing_window_ns`` of ``pending.ts_event_ns``, with the same
    aggressor_side, then with probability ``coalescing_probability`` merge
    them (sum sizes, keep the first timestamp, tag COALESCED_BURST).

    Non-trade events flush the pending trade (emit it) and pass through.

    Returns ``(new_pending, events_to_emit)``.
    """
    # No pending trade -> stash incoming if it's a trade, else just emit it.
    if pending is None:
        if incoming.event_type == "TRADE":
            return incoming, []
        return None, [incoming]

    if incoming.event_type != "TRADE":
        return None, [pending, incoming]

    # Both are trades. Compatible aggressor & within window?
    same_side = pending.aggressor_side == incoming.aggressor_side != "UNKNOWN"
    within_window = (incoming.ts_event_ns - pending.ts_event_ns
                     <= profile.trade_coalescing_window_ns)
    if not (same_side and within_window):
        return incoming, [pending]

    if rng.random() >= profile.trade_coalescing_probability:
        # Don't coalesce -> emit pending, hold incoming.
        return incoming, [pending]

    # Coalesce.
    flags = pending.quality_flags
    if "COALESCED_BURST" not in flags:
        flags = flags + ("COALESCED_BURST",)
    merged = CanonicalMarketEvent(
        ts_event_ns=pending.ts_event_ns,
        ts_recv_ns=pending.ts_recv_ns,
        source_feed=pending.source_feed,
        symbol=pending.symbol,
        event_type="TRADE",
        side=pending.side,
        price_ticks=pending.price_ticks,  # keep first; multi-print burst is at one price
        size_contracts=pending.size_contracts + incoming.size_contracts,
        order_id=pending.order_id,
        sequence_id=pending.sequence_id,
        aggressor_side=pending.aggressor_side,
        trade_id=pending.trade_id,
        quality_flags=flags,
    )
    return merged, []


def degrade_databento_to_rithmic(
    events: Iterable[CanonicalMarketEvent],
    profile: RithmicFeedProfile,
    rng: random.Random | None = None,
) -> Iterator[CanonicalMarketEvent]:
    """Top-level transform: Databento canonical -> Rithmic-equivalent canonical.

    Steps applied in order: 1 (drop unreliable fields), 2 (coalesce trades),
    4 (timestamp jitter), 7 (quality flags via 8/2), 8 (order_id dropout).
    Steps 3, 5, 6 are no-ops at the canonical layer. Step 9 (sequence gap
    injection) is deferred.

    Args:
      events: iterable of canonical Databento events. The transform asserts
        each input has ``source_feed == 'DATABENTO'``.
      profile: fitted RithmicFeedProfile (e.g., from rithmic_calibrator).
      rng: random.Random for reproducibility. If None, a fresh instance is
        created (non-deterministic).
    """
    if rng is None:
        rng = random.Random()

    pending_trade: CanonicalMarketEvent | None = None
    for ev in events:
        if ev.source_feed != "DATABENTO":
            raise ValueError(
                f"degrade_databento_to_rithmic requires DATABENTO input; got "
                f"{ev.source_feed!r}"
            )

        # Step 1 + 8: structural degradation.
        ev = _drop_unreliable_fields(ev)
        ev = _maybe_dropout_order_id(ev, profile, rng)

        # Step 2: trade coalescing.
        pending_trade, to_emit = _maybe_coalesce_trade(pending_trade, ev, profile, rng)

        for out in to_emit:
            # Step 4: timestamp jitter (applied last so it doesn't affect
            # coalescing window decisions made above).
            yield _apply_timestamp_jitter(out, profile, rng)

    # Flush any pending trade.
    if pending_trade is not None:
        yield _apply_timestamp_jitter(pending_trade, profile, rng)


__all__ = [
    "degrade_databento_to_rithmic",
]
