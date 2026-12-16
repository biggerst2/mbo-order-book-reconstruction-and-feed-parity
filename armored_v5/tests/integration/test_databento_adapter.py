"""Integration test: Databento adapter replays a real DBN file.

Plan §1.7.3 acceptance:
    "Test: replay 1 historical day, verify output is well-formed canonical events."

We test against a small NQ MBO fixture from the on-disk inventory
(data/raw/NQ_MBO_2026-04b.dbn.zst, ~22 MB). If the fixture is absent,
the test is skipped so CI can run without the data dependency.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from v5.feed.canonical_schema import CanonicalMarketEvent
from v5.feed.databento_adapter import DatabentoAdapter

# Smallest NQ MBO file in the inventory. Adjust if/when this file is removed.
FIXTURE_PATH = Path(os.environ.get("DATA_ROOT", "data/raw")) / "NQ_MBO_2026-04b.dbn.zst"

# Cap iteration for CI speed; ~50k records exercises every code path comfortably.
MAX_EVENTS = 50_000


@pytest.fixture(scope="module")
def replayed_events() -> list[CanonicalMarketEvent]:
    if not FIXTURE_PATH.exists():
        pytest.skip(f"Databento fixture not available at {FIXTURE_PATH}")
    adapter = DatabentoAdapter(symbol_override="NQM6")
    out: list[CanonicalMarketEvent] = []
    for ev in adapter.replay_file(FIXTURE_PATH):
        out.append(ev)
        if len(out) >= MAX_EVENTS:
            break
    return out


def test_replay_yields_events(replayed_events: list[CanonicalMarketEvent]) -> None:
    assert len(replayed_events) > 0, "Replay produced zero events"


def test_all_events_are_canonical(replayed_events: list[CanonicalMarketEvent]) -> None:
    for ev in replayed_events:
        assert isinstance(ev, CanonicalMarketEvent)


def test_all_events_tagged_databento(replayed_events: list[CanonicalMarketEvent]) -> None:
    feeds = {ev.source_feed for ev in replayed_events}
    assert feeds == {"DATABENTO"}, f"Expected only DATABENTO, got {feeds}"


def test_symbol_propagated(replayed_events: list[CanonicalMarketEvent]) -> None:
    symbols = {ev.symbol for ev in replayed_events}
    assert symbols == {"NQM6"}, f"Expected only NQM6, got {symbols}"


def test_event_type_coverage(replayed_events: list[CanonicalMarketEvent]) -> None:
    """A real MBO day must include ADDs, MODIFYs, CANCELs, and TRADEs."""
    seen = {ev.event_type for ev in replayed_events}
    required = {"ADD", "MODIFY", "CANCEL", "TRADE"}
    missing = required - seen
    assert not missing, f"Missing required event types: {missing}"


def test_f_last_flag_propagated(replayed_events: list[CanonicalMarketEvent]) -> None:
    """F_LAST is the matching-event boundary marker the state engine relies on.
    For Databento MBO it appears on essentially every record. We require at
    least 50% to guard against silent loss."""
    with_flast = sum(1 for ev in replayed_events if "F_LAST" in ev.quality_flags)
    ratio = with_flast / len(replayed_events)
    assert ratio >= 0.50, f"F_LAST flag ratio too low: {ratio:.3f}"


def test_trade_aggressor_classification(replayed_events: list[CanonicalMarketEvent]) -> None:
    """Per the user's empirical TRADE/aggressor mapping (Databento side='A' -> BUY).
    Every TRADE event must have aggressor_side in {BUY, SELL, UNKNOWN}, and
    non-TRADE events must have aggressor_side == 'UNKNOWN'."""
    trade_aggressors = [
        ev.aggressor_side for ev in replayed_events if ev.event_type == "TRADE"
    ]
    assert trade_aggressors, "No TRADE events to classify"
    assert all(a in {"BUY", "SELL", "UNKNOWN"} for a in trade_aggressors)
    # At least one resolved aggressor; pure-UNKNOWN would indicate broken mapping.
    resolved = sum(1 for a in trade_aggressors if a != "UNKNOWN")
    assert resolved > 0, "No TRADE event has a resolved aggressor side"

    non_trade_aggressors = {
        ev.aggressor_side for ev in replayed_events if ev.event_type != "TRADE"
    }
    assert non_trade_aggressors == {"UNKNOWN"}, (
        f"Non-TRADE events must have aggressor_side='UNKNOWN', got {non_trade_aggressors}"
    )


def test_trade_side_is_unknown(replayed_events: list[CanonicalMarketEvent]) -> None:
    """For TRADE events the canonical schema uses aggressor_side, NOT side.
    side stays 'UNKNOWN' on trades by convention."""
    trade_sides = {ev.side for ev in replayed_events if ev.event_type == "TRADE"}
    assert trade_sides == {"UNKNOWN"}, f"TRADE side should be UNKNOWN, got {trade_sides}"


def test_non_trade_side_resolved(replayed_events: list[CanonicalMarketEvent]) -> None:
    """ADD/MODIFY/CANCEL events must have side BID or ASK (UNKNOWN allowed but rare)."""
    add_sides = {ev.side for ev in replayed_events if ev.event_type == "ADD"}
    assert add_sides <= {"BID", "ASK", "UNKNOWN"}
    assert {"BID", "ASK"}.issubset(add_sides), (
        f"Expected both BID and ASK among ADDs, got {add_sides}"
    )


def test_causal_ordering(replayed_events: list[CanonicalMarketEvent]) -> None:
    """ts_event_ns must precede or equal ts_recv_ns on every event."""
    for ev in replayed_events:
        assert ev.ts_event_ns <= ev.ts_recv_ns, (
            f"Acausal event: ts_event={ev.ts_event_ns} > ts_recv={ev.ts_recv_ns}"
        )


def test_ts_event_monotone_nondecreasing(replayed_events: list[CanonicalMarketEvent]) -> None:
    """ts_event_ns should be non-decreasing across the stream (DBN guarantee).
    Allow small reorderings within the same matching event but require global
    monotonicity per F_LAST boundary."""
    last_ts = 0
    for ev in replayed_events:
        assert ev.ts_event_ns >= last_ts, (
            f"ts_event_ns regression: {ev.ts_event_ns} < {last_ts}"
        )
        last_ts = ev.ts_event_ns


def test_prices_within_plausible_range(replayed_events: list[CanonicalMarketEvent]) -> None:
    """NQ price * tick_size (0.25) should land in roughly $1k..$50k for any
    near-month contract during the test period. Sanity-check that we are not
    misinterpreting scale by a power of 1000."""
    prices_usd = [
        ev.price_ticks * 0.25
        for ev in replayed_events
        if ev.event_type in {"ADD", "MODIFY", "CANCEL", "TRADE"} and ev.price_ticks > 0
    ]
    assert prices_usd, "No priced events?"
    # Median should be within plausible NQ range. (Spreads/options may push tails
    # outside; check the median instead of min/max.)
    sorted_p = sorted(prices_usd)
    median = sorted_p[len(sorted_p) // 2]
    assert 1_000 < median < 50_000, (
        f"Median NQ price {median:.2f} USD outside plausible range; "
        f"likely tick-scale mismatch."
    )


def test_order_ids_populated_on_add(replayed_events: list[CanonicalMarketEvent]) -> None:
    """ADD events from Databento MBO must populate order_id (it is the whole
    point of the MBO schema)."""
    add_events = [ev for ev in replayed_events if ev.event_type == "ADD"]
    with_order_id = sum(1 for ev in add_events if ev.order_id is not None)
    ratio = with_order_id / len(add_events)
    assert ratio >= 0.95, f"Only {ratio:.3f} of ADDs have an order_id"
