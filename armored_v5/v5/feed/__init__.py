"""Feed parity / Rithmic compatibility layer (plan §1.7).

The canonical schema lives here so it can be imported by every downstream
module (pipeline, simulator, RL, aggregator) without those modules pulling
in Databento or Rithmic native bindings.
"""

from v5.feed.canonical_schema import (
    AggressorSide,
    CanonicalMarketEvent,
    EventType,
    QualityFlag,
    Side,
    SourceFeed,
)

__all__ = [
    "AggressorSide",
    "CanonicalMarketEvent",
    "EventType",
    "QualityFlag",
    "Side",
    "SourceFeed",
]
