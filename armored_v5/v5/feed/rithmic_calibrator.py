"""Fit a RithmicFeedProfile from paired captures (plan §1.7.12 step 9).

The calibrator walks one or more paired Rithmic+Databento days and measures
the six profile fields defined in §1.7.4::

    1. timestamp_jitter_distribution  — Rithmic ts_recv - ts_event centered
                                         on the median (clock-skew removed).
    2. trade_coalescing_probability   — 1 - (n_rithmic_trades / n_databento_trades)
                                         clipped to [0, 1].
    3. trade_coalescing_window_ns     — p95 of the timestamp spread of
                                         Databento trades that fall inside a
                                         single Rithmic trade's matching window.
    4. order_id_dropout_rate          — fraction of Rithmic ADD/MODIFY/CANCEL
                                         events with DEGRADED_ORDER_ID flag.
    5. sequence_gap_rate_per_session  — gaps in tid 160 sequence_number per
                                         paired RTH session, averaged across
                                         days used.
    6. bbo_message_delay_distribution — Rithmic ts_recv - ts_event distribution
                                         restricted to BBO events, centered.

The calibrator is event-stream based (single forward pass per feed per day)
and can cap per-day event counts for fast iteration.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Final

from v5.feed.canonical_schema import CanonicalMarketEvent
from v5.feed.databento_adapter import DatabentoAdapter
from v5.feed.parity_validator import NS_PER_MS, NS_PER_SECOND, _percentile
from v5.feed.rithmic_adapter import RithmicAdapter
from v5.feed.rithmic_feed_profile import (
    EmpiricalDistribution,
    RithmicFeedProfile,
    _build_empirical,
)

log = logging.getLogger(__name__)

# Sample caps to keep distributions compact in YAML.
JITTER_SAMPLE_CAP: Final[int] = 100_000
BBO_DELAY_SAMPLE_CAP: Final[int] = 100_000

# Default trade-matching window: how close in event-time must a Rithmic
# trade and a Databento trade be to be considered the "same" exchange event?
# This is also the lower bound of the coalescing window we estimate.
DEFAULT_TRADE_MATCH_WINDOW_NS: Final[int] = 50 * NS_PER_MS  # 50 ms


# -------------------- per-day measurements --------------------

@dataclass
class _DayMeasurement:
    """Raw per-day measurements before aggregation across days."""
    day: str
    rith_event_count: int = 0
    rith_trade_count: int = 0
    rith_bbo_count: int = 0
    rith_dbo_count: int = 0  # ADD/MODIFY/CANCEL
    rith_dropped_order_id: int = 0
    rith_sequence_gaps: int = 0
    db_trade_count: int = 0
    # Sampled distributions (capped reservoirs).
    jitter_samples: list[float] = field(default_factory=list)
    bbo_delay_samples: list[float] = field(default_factory=list)
    # Coalescing measurement: per Rithmic trade, the max ts spread of any
    # Databento trades that matched within the window.
    coalescing_window_samples: list[float] = field(default_factory=list)


def _walk_rithmic(
    events: Iterable[CanonicalMarketEvent],
    measurement: _DayMeasurement,
    *,
    jitter_sample_every: int,
    bbo_sample_every: int,
) -> Iterator[CanonicalMarketEvent]:
    """Pass-through generator that also updates measurement counters."""
    last_seq: int | None = None
    for i, ev in enumerate(events):
        measurement.rith_event_count += 1
        if ev.event_type == "TRADE":
            measurement.rith_trade_count += 1
        elif ev.event_type == "BBO":
            measurement.rith_bbo_count += 1
            if bbo_sample_every and i % bbo_sample_every == 0:
                measurement.bbo_delay_samples.append(
                    float(ev.ts_recv_ns - ev.ts_event_ns)
                )
        elif ev.event_type in {"ADD", "MODIFY", "CANCEL"}:
            measurement.rith_dbo_count += 1
            if "DEGRADED_ORDER_ID" in ev.quality_flags:
                measurement.rith_dropped_order_id += 1
            # Sequence-gap detection: count gap OCCURRENCES, not missed numbers.
            # Note: Rithmic tid 160 sequence_number is shared across the gateway
            # subscription, not exclusive to this symbol. A "gap" here means a
            # sequence step > 1 was observed between consecutive same-symbol
            # events — a coarse signal but suitable for relative comparisons.
            if ev.sequence_id is not None and last_seq is not None:
                if ev.sequence_id > last_seq + 1:
                    measurement.rith_sequence_gaps += 1
            if ev.sequence_id is not None:
                last_seq = ev.sequence_id
        if jitter_sample_every and i % jitter_sample_every == 0:
            measurement.jitter_samples.append(float(ev.ts_recv_ns - ev.ts_event_ns))
        yield ev


def _count_databento_trades_with_windows(
    events: Iterable[CanonicalMarketEvent],
    rithmic_trade_ts: list[int],
    measurement: _DayMeasurement,
    match_window_ns: int,
) -> None:
    """Count Databento trades + measure coalescing window.

    For each Rithmic trade timestamp r_ts, find all Databento trades whose
    ts_event_ns is within [r_ts - match_window_ns, r_ts + match_window_ns].
    The MAX inter-event spread among matching Databento trades is the
    coalescing window for that Rithmic trade.
    """
    db_trades: list[int] = []
    for ev in events:
        if ev.event_type == "TRADE":
            db_trades.append(ev.ts_event_ns)
    measurement.db_trade_count = len(db_trades)
    db_trades.sort()
    rithmic_trade_ts.sort()
    # Two-pointer sweep — O(n + m + matches).
    j = 0
    for r_ts in rithmic_trade_ts:
        lo = r_ts - match_window_ns
        hi = r_ts + match_window_ns
        while j < len(db_trades) and db_trades[j] < lo:
            j += 1
        k = j
        matched_ts: list[int] = []
        while k < len(db_trades) and db_trades[k] <= hi:
            matched_ts.append(db_trades[k])
            k += 1
        if len(matched_ts) >= 2:
            measurement.coalescing_window_samples.append(
                float(matched_ts[-1] - matched_ts[0])
            )


# -------------------- public API --------------------

@dataclass(frozen=True)
class PairedDayCapture:
    """Locator for one day's paired data, both feeds."""
    day: str                          # YYYY-MM-DD
    rithmic_files: tuple[Path, ...]
    databento_files: tuple[Path, ...]


def calibrate_from_paired_captures(
    captures: list[PairedDayCapture],
    symbol: str,
    *,
    per_day_event_cap: int | None = 5_000_000,
    jitter_sample_every: int = 200,
    bbo_sample_every: int = 50,
    trade_match_window_ns: int = DEFAULT_TRADE_MATCH_WINDOW_NS,
) -> RithmicFeedProfile:
    """Fit a RithmicFeedProfile from paired captures.

    Args:
      captures: list of paired-day locators.
      symbol: canonical symbol label (stored on the profile).
      per_day_event_cap: optional max events per day on each feed (None = all).
      jitter_sample_every: stride for jitter sampling (1 = every event).
      bbo_sample_every: stride for BBO-delay sampling.
      trade_match_window_ns: max ts_event_ns gap for cross-feed trade matching.
    """
    measurements: list[_DayMeasurement] = []
    rith_adapter = RithmicAdapter(symbol_filter=symbol)
    db_adapter = DatabentoAdapter(symbol_override=symbol)

    for cap in captures:
        m = _DayMeasurement(day=cap.day)
        log.info("Calibrating %s — %d Rithmic + %d Databento files",
                 cap.day, len(cap.rithmic_files), len(cap.databento_files))

        rithmic_trade_ts: list[int] = []
        # Pass 1: Rithmic — collect counters + trade timestamps.
        for path in cap.rithmic_files:
            try:
                events = rith_adapter.replay_file(path)
                for ev in _walk_rithmic(
                    events, m,
                    jitter_sample_every=jitter_sample_every,
                    bbo_sample_every=bbo_sample_every,
                ):
                    if ev.event_type == "TRADE":
                        rithmic_trade_ts.append(ev.ts_event_ns)
                    if (per_day_event_cap is not None
                            and m.rith_event_count >= per_day_event_cap):
                        break
                if (per_day_event_cap is not None
                        and m.rith_event_count >= per_day_event_cap):
                    break
            except Exception as e:
                log.warning("Rithmic %s stopped: %s", path.name, e)

        # Pass 2: Databento trades only (filter the stream).
        def _db_event_stream(files: tuple[Path, ...]) -> Iterator[CanonicalMarketEvent]:
            n = 0
            for path in files:
                try:
                    for ev in db_adapter.replay_file(path):
                        n += 1
                        if (per_day_event_cap is not None
                                and n >= per_day_event_cap):
                            return
                        if ev.event_type == "TRADE":
                            yield ev
                except Exception as e:
                    log.warning("Databento %s stopped: %s", path.name, e)

        _count_databento_trades_with_windows(
            _db_event_stream(cap.databento_files),
            rithmic_trade_ts,
            m,
            match_window_ns=trade_match_window_ns,
        )

        # Trim sampled reservoirs to caps.
        if len(m.jitter_samples) > JITTER_SAMPLE_CAP:
            stride = len(m.jitter_samples) // JITTER_SAMPLE_CAP
            m.jitter_samples = m.jitter_samples[::stride][:JITTER_SAMPLE_CAP]
        if len(m.bbo_delay_samples) > BBO_DELAY_SAMPLE_CAP:
            stride = len(m.bbo_delay_samples) // BBO_DELAY_SAMPLE_CAP
            m.bbo_delay_samples = m.bbo_delay_samples[::stride][:BBO_DELAY_SAMPLE_CAP]

        measurements.append(m)
        log.info(
            "  %s: %d Rith events, %d trades, %d coalesced; %d DB trades; "
            "%d DROPPED_OID; %d seq gaps",
            cap.day, m.rith_event_count, m.rith_trade_count,
            len(m.coalescing_window_samples), m.db_trade_count,
            m.rith_dropped_order_id, m.rith_sequence_gaps,
        )

    return _aggregate(symbol, captures, measurements)


def _aggregate(
    symbol: str,
    captures: list[PairedDayCapture],
    measurements: list[_DayMeasurement],
) -> RithmicFeedProfile:
    """Aggregate per-day measurements into a single profile."""
    if not measurements:
        raise ValueError("No measurements — supply at least one paired capture")

    # 1. Timestamp jitter (centered) — pool samples across days, subtract median.
    all_jitter = [s for m in measurements for s in m.jitter_samples]
    if all_jitter:
        skew = float(median(all_jitter))  # likely the clock-skew constant
        centered = [s - skew for s in all_jitter]
        jitter_dist = _build_empirical(centered, unit="ns")
        jitter_notes = (
            f"raw_median_lag_ns={skew:.0f}; "
            f"centered around 0 to remove host clock skew",
        )
    else:
        jitter_dist = EmpiricalDistribution(samples_n=0, quantiles=(), unit="ns")
        jitter_notes = ("no jitter samples available",)

    # 2-3. Trade coalescing.
    total_rith_trades = sum(m.rith_trade_count for m in measurements)
    total_db_trades = sum(m.db_trade_count for m in measurements)
    if total_db_trades > 0:
        coalescing_probability = max(
            0.0,
            1.0 - (total_rith_trades / total_db_trades),
        )
    else:
        coalescing_probability = 0.0
    all_windows = [
        s for m in measurements for s in m.coalescing_window_samples
    ]
    if all_windows:
        coalescing_window_ns = int(_percentile(all_windows, 95.0))
    else:
        coalescing_window_ns = 0

    # 4. Order ID dropout rate (over ADD/MODIFY/CANCEL only).
    total_dbo = sum(m.rith_dbo_count for m in measurements)
    total_dropped = sum(m.rith_dropped_order_id for m in measurements)
    if total_dbo > 0:
        dropout_rate = total_dropped / total_dbo
    else:
        dropout_rate = 0.0

    # 5. Sequence gap rate per session — one paired day = one session.
    total_gaps = sum(m.rith_sequence_gaps for m in measurements)
    sessions = len(measurements)
    seq_gap_rate = (total_gaps / sessions) if sessions > 0 else 0.0

    # 6. BBO delay distribution (centered).
    all_bbo = [s for m in measurements for s in m.bbo_delay_samples]
    if all_bbo:
        skew_bbo = float(median(all_bbo))
        centered_bbo = [s - skew_bbo for s in all_bbo]
        bbo_dist = _build_empirical(centered_bbo, unit="ns")
    else:
        bbo_dist = EmpiricalDistribution(samples_n=0, quantiles=(), unit="ns")

    return RithmicFeedProfile(
        symbol=symbol,
        captures_used=tuple(c.day for c in captures),
        timestamp_jitter_distribution=jitter_dist,
        trade_coalescing_probability=float(coalescing_probability),
        trade_coalescing_window_ns=int(coalescing_window_ns),
        order_id_dropout_rate=float(dropout_rate),
        sequence_gap_rate_per_session=float(seq_gap_rate),
        bbo_message_delay_distribution=bbo_dist,
        notes=jitter_notes + (
            f"total_rith_trades={total_rith_trades}",
            f"total_db_trades={total_db_trades}",
            f"total_dbo_events={total_dbo}",
            f"total_dropped_oid={total_dropped}",
            f"total_seq_gaps={total_gaps}",
        ),
    )


__all__ = [
    "PairedDayCapture",
    "calibrate_from_paired_captures",
]
