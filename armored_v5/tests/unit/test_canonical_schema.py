"""Unit tests for CanonicalMarketEvent (plan §1.7.12 step 1)."""

from __future__ import annotations

import json

import pytest

from v5.feed.canonical_schema import CanonicalMarketEvent


def _make_add(**overrides: object) -> CanonicalMarketEvent:
    """Helper: well-formed ADD event with overridable fields."""
    base: dict[str, object] = dict(
        ts_event_ns=1_700_000_000_000_000_000,
        ts_recv_ns=1_700_000_000_000_001_000,
        source_feed="DATABENTO",
        symbol="NQM6",
        event_type="ADD",
        side="BID",
        price_ticks=20_000_25,  # 20000.25 * 4 ticks/pt (illustrative)
        size_contracts=3,
        order_id=987_654_321,
        sequence_id=42,
        aggressor_side="UNKNOWN",
        trade_id=None,
        quality_flags=(),
    )
    base.update(overrides)
    return CanonicalMarketEvent(**base)  # type: ignore[arg-type]


# ----------------------------- construction -----------------------------

def test_construct_add_event() -> None:
    ev = _make_add()
    assert ev.source_feed == "DATABENTO"
    assert ev.event_type == "ADD"
    assert ev.side == "BID"
    assert ev.price_ticks == 20_000_25
    assert ev.size_contracts == 3
    assert ev.quality_flags == ()


def test_frozen_immutable() -> None:
    ev = _make_add()
    with pytest.raises(Exception):  # FrozenInstanceError (subclass of AttributeError)
        ev.size_contracts = 10  # type: ignore[misc]


def test_hashable() -> None:
    ev1 = _make_add()
    ev2 = _make_add()
    assert hash(ev1) == hash(ev2)
    assert {ev1, ev2} == {ev1}


# ----------------------------- validation -----------------------------

@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("ts_event_ns", -1),
        ("ts_event_ns", 1.5),
        ("ts_recv_ns", -7),
        ("source_feed", "BLOOMBERG"),
        ("symbol", ""),
        ("event_type", "ICEBERG"),
        ("side", "MIDDLE"),
        ("price_ticks", 3.14),
        ("size_contracts", -2),
        ("order_id", "not-int"),
        ("sequence_id", "x"),
        ("aggressor_side", "MAYBE"),
        ("trade_id", []),
        ("quality_flags", ["DEGRADED_ORDER_ID"]),  # must be tuple, not list
        ("quality_flags", ("BOGUS_FLAG",)),
    ],
)
def test_validation_rejects_bad_field(field: str, bad_value: object) -> None:
    with pytest.raises(ValueError):
        _make_add(**{field: bad_value})


def test_optional_ids_accept_none() -> None:
    ev = _make_add(order_id=None, sequence_id=None, trade_id=None)
    assert ev.order_id is None
    assert ev.sequence_id is None
    assert ev.trade_id is None


def test_quality_flags_accepts_known_flags() -> None:
    flags = ("DEGRADED_ORDER_ID", "COALESCED_BURST", "SPSS_MATCHED")
    ev = _make_add(quality_flags=flags)
    assert ev.quality_flags == flags


# --------------------- serialization round-trip ---------------------

def test_to_dict_from_dict_round_trip() -> None:
    ev = _make_add(
        event_type="TRADE",
        aggressor_side="BUY",
        trade_id=555,
        quality_flags=("DEGRADED_ORDER_ID",),
    )
    restored = CanonicalMarketEvent.from_dict(ev.to_dict())
    assert restored == ev


def test_to_json_from_json_round_trip() -> None:
    ev = _make_add(
        order_id=None,
        sequence_id=None,
        event_type="CANCEL",
        side="ASK",
        quality_flags=("SEQUENCE_GAP",),
    )
    payload = ev.to_json()
    restored = CanonicalMarketEvent.from_json(payload)
    assert restored == ev


def test_json_is_stable_byte_identical_on_re_serialization() -> None:
    """Plan §1.5: replay-equivalence depends on deterministic serialization.

    Same event serialized twice must produce byte-identical JSON.
    """
    ev = _make_add(quality_flags=("DEGRADED_ORDER_ID", "COALESCED_BURST"))
    assert ev.to_json() == ev.to_json()
    # And round-tripping does not perturb the payload.
    restored = CanonicalMarketEvent.from_json(ev.to_json())
    assert restored.to_json() == ev.to_json()


def test_from_dict_rejects_unknown_fields() -> None:
    payload = _make_add().to_dict()
    payload["secret_alpha"] = 42  # type: ignore[index]
    with pytest.raises(ValueError, match="unknown fields"):
        CanonicalMarketEvent.from_dict(payload)


def test_from_dict_rejects_missing_required_field() -> None:
    payload = _make_add().to_dict()
    del payload["price_ticks"]
    with pytest.raises(ValueError, match="missing required field"):
        CanonicalMarketEvent.from_dict(payload)


# ---------------------- Rithmic / Databento parity ----------------------

def test_both_source_feeds_yield_equal_events_when_payloads_match() -> None:
    """Plan §1.1 NEW v1.5 acceptance: parallel-recorded Databento and Rithmic
    streams must be byte-identical at every F_LAST boundary when the underlying
    market events are identical.

    At the schema level this means: two events differing only in source_feed
    must serialize to non-equal payloads (the feed *is* metadata), but their
    market-state fields must be derivable identically from their dicts.
    """
    db_event = _make_add(source_feed="DATABENTO")
    rt_event = _make_add(source_feed="RITHMIC")
    assert db_event != rt_event  # source feed is a discriminator

    db_market = {k: v for k, v in db_event.to_dict().items() if k != "source_feed"}
    rt_market = {k: v for k, v in rt_event.to_dict().items() if k != "source_feed"}
    assert db_market == rt_market


def test_rithmic_can_emit_with_degraded_order_id() -> None:
    """Plan §1.7.4.1: Rithmic order_id may be None during bursts; canonical
    event must accept this without raising."""
    ev = _make_add(
        source_feed="RITHMIC",
        order_id=None,
        quality_flags=("DEGRADED_ORDER_ID", "SPSS_MATCHED"),
    )
    assert ev.order_id is None
    assert "SPSS_MATCHED" in ev.quality_flags


# ------------------------- JSON wire compatibility -------------------------

def test_json_accepts_list_for_quality_flags() -> None:
    """JSON has no native tuple; from_dict / from_json must accept lists."""
    payload = json.dumps({
        "ts_event_ns": 1,
        "ts_recv_ns": 2,
        "source_feed": "RITHMIC",
        "symbol": "NQM6",
        "event_type": "BBO",
        "side": "BID",
        "price_ticks": 100,
        "size_contracts": 1,
        "order_id": None,
        "sequence_id": None,
        "aggressor_side": "UNKNOWN",
        "trade_id": None,
        "quality_flags": ["DEGRADED_ORDER_ID"],
    })
    ev = CanonicalMarketEvent.from_json(payload)
    assert ev.quality_flags == ("DEGRADED_ORDER_ID",)
