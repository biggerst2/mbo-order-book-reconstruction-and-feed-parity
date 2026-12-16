"""Integration test: Rithmic adapter replays a real .pb.zst capture.

Plan §1.7.3 acceptance:
    "Test: subscribe to live sim for 1 session, verify output is well-formed
    canonical events."

We test against an existing on-disk capture (live_shadow/raw/
rithmic_mbo_NQM6_20260419.pb.zst, ~30 MB). If the fixture is absent the
test is skipped so CI can run without the data dependency.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from v5.feed.canonical_schema import CanonicalMarketEvent
from v5.feed.rithmic_adapter import RithmicAdapter

# Smallest NQM6 Rithmic capture in the inventory (a Sunday-evening session).
FIXTURE_PATH = Path(os.environ.get("DATA_ROOT", "data/raw")) / "rithmic_mbo_NQM6_20260419.pb.zst"

# Cap iteration for CI speed; 50k events exercises every translated template.
MAX_EVENTS = 50_000


@pytest.fixture(scope="module")
def replayed_events() -> list[CanonicalMarketEvent]:
    if not FIXTURE_PATH.exists():
        pytest.skip(f"Rithmic fixture not available at {FIXTURE_PATH}")
    adapter = RithmicAdapter(symbol_filter="NQM6")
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


def test_all_events_tagged_rithmic(replayed_events: list[CanonicalMarketEvent]) -> None:
    feeds = {ev.source_feed for ev in replayed_events}
    assert feeds == {"RITHMIC"}, f"Expected only RITHMIC, got {feeds}"


def test_symbol_filter(replayed_events: list[CanonicalMarketEvent]) -> None:
    symbols = {ev.symbol for ev in replayed_events}
    assert symbols == {"NQM6"}, f"Expected only NQM6, got {symbols}"


def test_event_type_coverage(replayed_events: list[CanonicalMarketEvent]) -> None:
    """A real Rithmic session must include ADDs, MODIFYs, CANCELs, TRADEs,
    and BBO updates."""
    seen = {ev.event_type for ev in replayed_events}
    required = {"ADD", "MODIFY", "CANCEL", "TRADE", "BBO"}
    missing = required - seen
    assert not missing, f"Missing required event types: {missing}"


def test_f_last_predominantly_set(replayed_events: list[CanonicalMarketEvent]) -> None:
    """For these captures (no tid 161 markers) each V5IRMsg is one matching
    event, and only the LAST canonical event per source message gets F_LAST.
    Scalar templates (LastTrade, BBO single-side) and 1-element DepthByOrder
    batches mean F_LAST should appear on the large majority of events."""
    with_flast = sum(1 for ev in replayed_events if "F_LAST" in ev.quality_flags)
    ratio = with_flast / len(replayed_events)
    assert ratio >= 0.90, f"F_LAST ratio {ratio:.3f} below 0.90"


def test_trade_aggressor_resolved(replayed_events: list[CanonicalMarketEvent]) -> None:
    """Rithmic explicitly populates aggressor on most live trades."""
    trades = [ev for ev in replayed_events if ev.event_type == "TRADE"]
    assert trades, "No TRADE events to classify"
    resolved = sum(1 for ev in trades if ev.aggressor_side != "UNKNOWN")
    ratio = resolved / len(trades)
    # Aggressor field can be absent during snapshot rebuild; require majority.
    assert ratio >= 0.50, f"Only {ratio:.3f} of TRADEs have a resolved aggressor"


def test_trade_side_is_unknown(replayed_events: list[CanonicalMarketEvent]) -> None:
    """For TRADE events the canonical schema uses aggressor_side, NOT side."""
    trade_sides = {ev.side for ev in replayed_events if ev.event_type == "TRADE"}
    assert trade_sides == {"UNKNOWN"}, f"TRADE side should be UNKNOWN, got {trade_sides}"


def test_non_trade_side_resolved(replayed_events: list[CanonicalMarketEvent]) -> None:
    """ADD events must have side BID or ASK populated from transaction_type."""
    add_sides = {ev.side for ev in replayed_events if ev.event_type == "ADD"}
    assert {"BID", "ASK"}.issubset(add_sides), (
        f"Expected both BID and ASK among ADDs, got {add_sides}"
    )


def test_causal_ordering(replayed_events: list[CanonicalMarketEvent]) -> None:
    """ts_event_ns must precede or equal ts_recv_ns on every event."""
    for ev in replayed_events:
        assert ev.ts_event_ns <= ev.ts_recv_ns, (
            f"Acausal event: ts_event={ev.ts_event_ns} > ts_recv={ev.ts_recv_ns}"
        )


def test_prices_within_plausible_range(replayed_events: list[CanonicalMarketEvent]) -> None:
    """NQM6 mid-prices in April 2026 land in roughly 17000-22500 USD; with
    tick=0.25, price_ticks should be ~68000-90000 for non-snapshot events."""
    prices_usd = [
        ev.price_ticks * 0.25
        for ev in replayed_events
        if ev.event_type in {"ADD", "MODIFY", "CANCEL", "TRADE", "BBO"}
        and ev.price_ticks > 0
        and "SNAPSHOT_REBUILD" not in ev.quality_flags
    ]
    assert prices_usd, "No priced non-snapshot events"
    sorted_p = sorted(prices_usd)
    median = sorted_p[len(sorted_p) // 2]
    assert 10_000 < median < 50_000, (
        f"Median NQM6 price {median:.2f} USD outside plausible 2026-04 range; "
        f"likely tick-scale mismatch."
    )


def test_order_ids_populated_on_add(replayed_events: list[CanonicalMarketEvent]) -> None:
    """ADD events from Rithmic DepthByOrder should populate order_id from
    exchange_order_id."""
    adds = [ev for ev in replayed_events if ev.event_type == "ADD"]
    with_order_id = sum(1 for ev in adds if ev.order_id is not None)
    ratio = with_order_id / len(adds)
    assert ratio >= 0.95, f"Only {ratio:.3f} of ADDs have an order_id"


def test_degraded_order_id_flag_propagated(
    replayed_events: list[CanonicalMarketEvent],
) -> None:
    """When order_id is missing, the event must carry the DEGRADED_ORDER_ID
    flag so downstream consumers can choose to ignore it."""
    for ev in replayed_events:
        if ev.event_type in {"ADD", "MODIFY", "CANCEL"} and ev.order_id is None:
            assert "DEGRADED_ORDER_ID" in ev.quality_flags, (
                f"Missing DEGRADED_ORDER_ID flag on {ev}"
            )


def test_bbo_yields_both_sides(replayed_events: list[CanonicalMarketEvent]) -> None:
    """BBO messages can update both bid and ask sides; both should appear."""
    bbo_sides = {ev.side for ev in replayed_events if ev.event_type == "BBO"}
    assert {"BID", "ASK"}.issubset(bbo_sides), (
        f"Expected both BID and ASK among BBOs, got {bbo_sides}"
    )
