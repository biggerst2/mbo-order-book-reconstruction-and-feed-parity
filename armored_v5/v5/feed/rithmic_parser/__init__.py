"""Rithmic envelope + protobuf dispatch (copied from an earlier project of mine).

This module is vendored verbatim from my prior project
to keep the new armored ensemble self-contained. The original is untouched
per the project's no-in-place-modification rule.

Public surface:
    V5IRMsg                       — normalized intermediate representation
    TelemetryRecord               — telemetry record type for unmapped templates
    TEMPLATE_DISPATCH             — dict[int, (proto_cls, name)]
    dispatch_payload(tid, payload, recv_ns)
                                  — parse a single payload → V5IRMsg or telemetry
    iter_envelope(blob)           — generator: yields (tid, payload, recv_ns)
"""

from v5.feed.rithmic_parser.envelope import iter_envelope
from v5.feed.rithmic_parser.proto_dispatch import (
    TEMPLATE_DISPATCH,
    TelemetryRecord,
    V5IRMsg,
    dispatch_payload,
)

__all__ = [
    "TEMPLATE_DISPATCH",
    "TelemetryRecord",
    "V5IRMsg",
    "dispatch_payload",
    "iter_envelope",
]
