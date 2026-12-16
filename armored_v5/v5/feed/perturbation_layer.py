"""Training-time perturbation layer (plan §1.7.5).

After ``rithmic_degradation`` makes Databento look like Rithmic structurally,
the perturbation layer adds *per-batch stochastic noise* during training so
the model learns patterns robust to feed-level jitter rather than memorising
specific nanosecond-level orderings.

Three perturbations (locked defaults from §1.7.5):

  1. Micro-jitter — randomly reorder events within a 2ms window.
  2. Message coalescing — with p=0.30, clump runs of up to 10 events into a
     single shared timestamp (the first event's ts_event_ns).
  3. Sequence masking — with p=0.01, drop sequence_id or order_id (set None).

Applied during training ONLY. Validation uses raw degraded streams.
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass

from v5.feed.canonical_schema import CanonicalMarketEvent


# Locked defaults — plan §1.7.5.
@dataclass(frozen=True)
class PerturbationConfig:
    """Locked defaults from the V5 build plan (not included) §1.7.5."""
    micro_jitter_window_ms: int = 2
    message_coalescing_prob: float = 0.30
    message_coalescing_max_run: int = 10
    sequence_mask_prob: float = 0.01
    apply_during_training: bool = True
    apply_during_validation: bool = False


def perturb_batch(
    events: Iterable[CanonicalMarketEvent],
    config: PerturbationConfig | None = None,
    rng: random.Random | None = None,
    is_training: bool = True,
) -> list[CanonicalMarketEvent]:
    """Apply perturbations to a batch of events.

    Args:
      events: input batch (any source feed).
      config: defaults to locked PerturbationConfig.
      rng: random.Random for reproducibility. If None, fresh instance.
      is_training: when False (validation/inference), perturbations are
        skipped per §1.7.5 ``apply_during_validation: false`` invariant.

    Returns:
      List of perturbed events. Length may differ from input (no events are
      added or removed; coalescing only clumps timestamps, doesn't merge).
    """
    if config is None:
        config = PerturbationConfig()
    if rng is None:
        rng = random.Random()

    if not is_training or not config.apply_during_training:
        return list(events)

    batch = list(events)
    if not batch:
        return batch

    # ---- Perturbation 1: micro-jitter (reorder within 2ms windows) ----
    window_ns = config.micro_jitter_window_ms * 1_000_000
    if window_ns > 0:
        batch = _micro_jitter_reorder(batch, window_ns, rng)

    # ---- Perturbation 2: message coalescing ----
    if config.message_coalescing_prob > 0:
        batch = _message_coalesce(
            batch,
            prob=config.message_coalescing_prob,
            max_run=config.message_coalescing_max_run,
            rng=rng,
        )

    # ---- Perturbation 3: sequence/order_id masking ----
    if config.sequence_mask_prob > 0:
        batch = _sequence_mask(batch, prob=config.sequence_mask_prob, rng=rng)

    return batch


def _micro_jitter_reorder(
    batch: list[CanonicalMarketEvent],
    window_ns: int,
    rng: random.Random,
) -> list[CanonicalMarketEvent]:
    """Walk the batch in order; for each event, shuffle its neighbours within
    the ``window_ns`` window. Implementation: greedy windowed shuffle.
    """
    out: list[CanonicalMarketEvent] = []
    i = 0
    n = len(batch)
    while i < n:
        anchor_ts = batch[i].ts_event_ns
        j = i
        while j < n and batch[j].ts_event_ns - anchor_ts <= window_ns:
            j += 1
        window = batch[i:j]
        if len(window) > 1:
            rng.shuffle(window)
        out.extend(window)
        i = j
    return out


def _message_coalesce(
    batch: list[CanonicalMarketEvent],
    prob: float,
    max_run: int,
    rng: random.Random,
) -> list[CanonicalMarketEvent]:
    """With probability ``prob``, collapse a run of up to ``max_run`` events
    into a single shared timestamp (all use the first event's ts_event_ns).
    The events themselves are preserved; only their timestamps are unified.
    """
    out: list[CanonicalMarketEvent] = []
    i = 0
    n = len(batch)
    while i < n:
        if rng.random() < prob:
            run_len = rng.randint(2, max_run)
            run = batch[i:i + run_len]
            if len(run) > 1:
                shared_ts_event = run[0].ts_event_ns
                shared_ts_recv = run[0].ts_recv_ns
                out.extend(_with_shared_ts(run, shared_ts_event, shared_ts_recv))
                i += len(run)
                continue
        out.append(batch[i])
        i += 1
    return out


def _with_shared_ts(
    run: list[CanonicalMarketEvent],
    shared_ts_event: int,
    shared_ts_recv: int,
) -> list[CanonicalMarketEvent]:
    """Return copies of ``run`` with all timestamps set to the shared values."""
    out = []
    for ev in run:
        out.append(CanonicalMarketEvent(
            ts_event_ns=shared_ts_event,
            ts_recv_ns=shared_ts_recv,
            source_feed=ev.source_feed,
            symbol=ev.symbol,
            event_type=ev.event_type,
            side=ev.side,
            price_ticks=ev.price_ticks,
            size_contracts=ev.size_contracts,
            order_id=ev.order_id,
            sequence_id=ev.sequence_id,
            aggressor_side=ev.aggressor_side,
            trade_id=ev.trade_id,
            quality_flags=(
                ev.quality_flags
                if "COALESCED_BURST" in ev.quality_flags
                else ev.quality_flags + ("COALESCED_BURST",)
            ),
        ))
    return out


def _sequence_mask(
    batch: list[CanonicalMarketEvent],
    prob: float,
    rng: random.Random,
) -> list[CanonicalMarketEvent]:
    """With probability ``prob`` per event, drop sequence_id or order_id."""
    out: list[CanonicalMarketEvent] = []
    for ev in batch:
        if rng.random() >= prob:
            out.append(ev)
            continue
        # Drop sequence_id, order_id, both with equal probability.
        target = rng.choice(("sequence_id", "order_id", "both"))
        new_seq = None if target in ("sequence_id", "both") else ev.sequence_id
        new_oid = None if target in ("order_id", "both") else ev.order_id
        flags = ev.quality_flags
        if new_oid is None and "DEGRADED_ORDER_ID" not in flags:
            flags = flags + ("DEGRADED_ORDER_ID",)
        if new_seq != ev.sequence_id and "SEQUENCE_GAP" not in flags:
            flags = flags + ("SEQUENCE_GAP",)
        out.append(CanonicalMarketEvent(
            ts_event_ns=ev.ts_event_ns,
            ts_recv_ns=ev.ts_recv_ns,
            source_feed=ev.source_feed,
            symbol=ev.symbol,
            event_type=ev.event_type,
            side=ev.side,
            price_ticks=ev.price_ticks,
            size_contracts=ev.size_contracts,
            order_id=new_oid,
            sequence_id=new_seq,
            aggressor_side=ev.aggressor_side,
            trade_id=ev.trade_id,
            quality_flags=flags,
        ))
    return out


__all__ = ["PerturbationConfig", "perturb_batch"]
