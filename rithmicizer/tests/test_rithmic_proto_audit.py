from __future__ import annotations

import io
import struct
from types import SimpleNamespace

from google.protobuf.message import DecodeError
import zstandard as zstd

from compare.rithmic_proto_audit import (
    classify_payload,
    extract_template_id,
    flatten_message,
    iter_decompressed_zstd_frames,
    iter_rmb_records,
)


def _rmb_record(capture_ts_ns: int, kind: int, payload: bytes) -> bytes:
    return b"RMB0" + struct.pack("<Q", capture_ts_ns) + struct.pack("<i", kind) + struct.pack("<I", len(payload)) + payload


def test_iter_rmb_records_parses_sequential_records():
    payload1 = bytes.fromhex("98b64b9601")
    payload2 = bytes.fromhex("98b64b9701")
    frame = _rmb_record(10, 150, payload1) + _rmb_record(20, 151, payload2)

    out = list(iter_rmb_records(frame))

    assert len(out) == 2
    assert out[0]["capture_ts_ns"] == 10
    assert out[0]["kind"] == 150
    assert out[0]["payload_len"] == len(payload1)
    assert out[1]["kind"] == 151


def test_extract_template_id_reads_first_varint_field():
    payload = bytes.fromhex("98b64ba001aae135")

    assert extract_template_id(payload) == 160


def test_iter_decompressed_zstd_frames_reads_concatenated_frames(tmp_path):
    path = tmp_path / "stream.pb.zst"
    cctx = zstd.ZstdCompressor()
    frame1 = cctx.compress(b"RMBSTRM")
    frame2 = cctx.compress(_rmb_record(10, 150, bytes.fromhex("98b64b9601")))
    path.write_bytes(frame1 + frame2)

    out = list(iter_decompressed_zstd_frames(path))

    assert len(out) == 2
    assert out[0] == b"RMBSTRM"
    assert out[1][:4] == b"RMB0"


def test_flatten_message_handles_scalar_quote_fields():
    record = {"capture_ts_ns": 1, "kind": 151, "payload_len": 10, "payload": bytes.fromhex("98b64b9701")}
    message = SimpleNamespace(
        symbol="NQM6",
        exchange="CME",
        bid_price=26848.0,
        bid_size=2,
        ask_price=26848.25,
        ask_size=3,
        lean_price=26848.125,
    )

    out = flatten_message(record, "best_bid_offer", message, {"symbol", "exchange", "bid_price", "bid_size", "ask_price", "ask_size", "lean_price"})

    assert out["bid_price"] == 26848.0
    assert out["ask_size"] == 3


def test_classify_payload_returns_unknown_without_distinctive_fields():
    class _Msg:
        def __init__(self):
            self.template_id = 19

        def ParseFromString(self, payload):
            return None

        def ListFields(self):
            class _F:
                name = "template_id"
            return [(_F(), 19)]

    modules = {
        "depth_by_order": _Msg,
        "depth_by_order_end_event": _Msg,
        "last_trade": _Msg,
        "best_bid_offer": _Msg,
        "order_book": _Msg,
    }

    class_name, _, fields = classify_payload(bytes.fromhex("98b64b13"), modules)

    assert class_name == "unknown"
    assert fields == set()


def test_classify_payload_skips_decoder_failures():
    class _Broken:
        def ParseFromString(self, payload):
            raise DecodeError("boom")

    class _Dbo:
        def __init__(self):
            self.update_type = [1]
            self.transaction_type = [1]
            self.depth_price = [100.0]
            self.depth_size = [1]
            self.exchange_order_id = ["x"]
            self.sequence_number = 1

        def ParseFromString(self, payload):
            return None

        def ListFields(self):
            class _F:
                def __init__(self, name):
                    self.name = name
            return [(_F("update_type"), [1]), (_F("transaction_type"), [1]), (_F("depth_price"), [100.0]), (_F("depth_size"), [1]), (_F("exchange_order_id"), ["x"]), (_F("sequence_number"), 1)]

    modules = {
        "best_bid_offer": _Broken,
        "depth_by_order": _Dbo,
        "depth_by_order_end_event": _Broken,
        "last_trade": _Broken,
        "order_book": _Broken,
    }

    class_name, _, fields = classify_payload(bytes.fromhex("98b64ba001"), modules)

    assert class_name == "depth_by_order"
    assert "update_type" in fields
