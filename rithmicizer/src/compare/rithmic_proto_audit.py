from __future__ import annotations

import io
import mmap
from pathlib import Path
import struct
import sys
from typing import Iterator

from google.protobuf.message import DecodeError
from grpc_tools import protoc
import zstandard as zstd


ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
RMB_MARKER = b"RMB0"
TEMPLATE_ID_TAG = bytes([0x98, 0xB6, 0x4B])

PROTO_FILES = [
    "best_bid_offer.proto",
    "depth_by_order.proto",
    "depth_by_order_end_event.proto",
    "last_trade.proto",
    "order_book.proto",
]

CLASS_NAMES = {
    "best_bid_offer": "best_bid_offer",
    "depth_by_order": "depth_by_order",
    "depth_by_order_end_event": "depth_by_order_end_event",
    "last_trade": "last_trade",
    "order_book": "order_book",
}


def iter_decompressed_zstd_frames(path: str | Path) -> Iterator[bytes]:
    file_path = Path(path)
    with file_path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        start = mm.find(ZSTD_MAGIC, 0)
        while start >= 0:
            end = mm.find(ZSTD_MAGIC, start + 1)
            if end < 0:
                end = len(mm)
            chunk = mm[start:end]
            if len(chunk) < 4 or chunk[:4] != ZSTD_MAGIC:
                start = end if end < len(mm) else -1
                continue
            try:
                with zstd.ZstdDecompressor().stream_reader(io.BytesIO(chunk)) as reader:
                    payload = reader.read()
            except zstd.ZstdError:
                start = end if end < len(mm) else -1
                continue
            if payload:
                yield payload
            start = end if end < len(mm) else -1


def iter_rmb_records(frame_bytes: bytes) -> Iterator[dict[str, object]]:
    idx = 0
    while idx + 20 <= len(frame_bytes):
        if frame_bytes[idx:idx + 4] != RMB_MARKER:
            break
        capture_ts_ns = struct.unpack("<Q", frame_bytes[idx + 4:idx + 12])[0]
        kind = struct.unpack("<i", frame_bytes[idx + 12:idx + 16])[0]
        payload_len = struct.unpack("<I", frame_bytes[idx + 16:idx + 20])[0]
        payload_start = idx + 20
        payload_end = payload_start + payload_len
        payload = frame_bytes[payload_start:payload_end]
        if len(payload) != payload_len:
            break
        yield {
            "capture_ts_ns": capture_ts_ns,
            "kind": kind,
            "payload_len": payload_len,
            "payload": payload,
        }
        idx = payload_end


def extract_template_id(payload: bytes) -> int | None:
    if not payload.startswith(TEMPLATE_ID_TAG):
        return None
    shift = 0
    value = 0
    for byte in payload[len(TEMPLATE_ID_TAG):]:
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value
        shift += 7
    return None


def ensure_proto_modules(proto_dir: str | Path, out_dir: str | Path) -> Path:
    proto_root = Path(proto_dir)
    generated_root = Path(out_dir)
    generated_root.mkdir(parents=True, exist_ok=True)
    missing = [generated_root / f"{Path(name).stem}_pb2.py" for name in PROTO_FILES]
    if any(not path.exists() for path in missing):
        args = ["grpc_tools.protoc", f"-I{proto_root}", f"--python_out={generated_root}"]
        args.extend(str(proto_root / name) for name in PROTO_FILES)
        rc = protoc.main(args)
        if rc != 0:
            raise RuntimeError(f"grpc_tools.protoc failed with code {rc}")
    return generated_root


def load_proto_modules(generated_dir: str | Path) -> dict[str, object]:
    gen = Path(generated_dir)
    if str(gen) not in sys.path:
        sys.path.insert(0, str(gen))
    import best_bid_offer_pb2
    import depth_by_order_end_event_pb2
    import depth_by_order_pb2
    import last_trade_pb2
    import order_book_pb2

    return {
        "best_bid_offer": best_bid_offer_pb2.BestBidOffer,
        "depth_by_order": depth_by_order_pb2.DepthByOrder,
        "depth_by_order_end_event": depth_by_order_end_event_pb2.DepthByOrderEndEvent,
        "last_trade": last_trade_pb2.LastTrade,
        "order_book": order_book_pb2.OrderBook,
    }


def _present_field_names(message: object) -> set[str]:
    return {field.name for field, _ in message.ListFields()}


def _message_score(class_name: str, fields: set[str], payload_len: int) -> int:
    weighted_fields = {
        "depth_by_order": ["update_type", "transaction_type", "depth_price", "depth_size", "exchange_order_id", "sequence_number"],
        "last_trade": ["trade_price", "trade_size", "aggressor", "exchange_order_id", "aggressor_exchange_order_id"],
        "best_bid_offer": ["bid_price", "ask_price", "bid_size", "ask_size", "lean_price"],
        "order_book": ["update_type", "bid_price", "ask_price", "bid_size", "ask_size"],
        "depth_by_order_end_event": ["sequence_number"],
    }
    score = sum(2 for field in weighted_fields[class_name] if field in fields)
    if class_name == "depth_by_order_end_event" and payload_len < 96:
        score += 1
    if class_name == "order_book" and "update_type" in fields:
        score += 1
    return score


def classify_payload(payload: bytes, modules: dict[str, object]) -> tuple[str, object | None, set[str]]:
    best_name = "unknown"
    best_message = None
    best_fields: set[str] = set()
    best_score = 0
    for class_name, message_cls in modules.items():
        message = message_cls()
        try:
            message.ParseFromString(payload)
        except DecodeError:
            continue
        fields = _present_field_names(message)
        score = _message_score(class_name, fields, len(payload))
        if score > best_score:
            best_name = class_name
            best_message = message
            best_fields = fields
            best_score = score
    if best_name == "depth_by_order_end_event" and not (
        "sequence_number" in best_fields or {"symbol", "exchange"} <= best_fields
    ):
        return "unknown", None, set()
    if best_score < 2:
        return "unknown", None, set()
    return best_name, best_message, best_fields


def flatten_message(record: dict[str, object], class_name: str, message: object | None, fields: set[str]) -> dict[str, object]:
    row = {
        "capture_ts_ns": record["capture_ts_ns"],
        "kind": record["kind"],
        "payload_len": record["payload_len"],
        "template_id": extract_template_id(record["payload"]),
        "message_class": class_name,
        "field_count": len(fields),
    }
    if message is None:
        return row
    for field_name in [
        "symbol",
        "exchange",
        "sequence_number",
        "ssboe",
        "usecs",
        "source_ssboe",
        "source_usecs",
        "source_nsecs",
        "jop_ssboe",
        "jop_nsecs",
        "exchange_order_id",
        "aggressor_exchange_order_id",
        "trade_price",
        "trade_size",
        "aggressor",
        "presence_bits",
        "clear_bits",
        "is_snapshot",
        "lean_price",
    ]:
        if hasattr(message, field_name) and field_name in fields:
            values = coerce_to_list(getattr(message, field_name))
            if values:
                row[field_name] = values[0] if len(values) == 1 else str(values[:5])
                if len(values) > 1:
                    row[f"{field_name}_count"] = len(values)
    repeated_specs = {
        "update_type": "update_type",
        "transaction_type": "transaction_type",
        "depth_price": "depth_price",
        "depth_size": "depth_size",
        "depth_order_priority": "depth_order_priority",
        "bid_price": "bid_price",
        "bid_size": "bid_size",
        "ask_price": "ask_price",
        "ask_size": "ask_size",
    }
    for out_name, field_name in repeated_specs.items():
        if hasattr(message, field_name) and field_name in fields:
            values = coerce_to_list(getattr(message, field_name))
            row[f"{out_name}_count"] = len(values)
            if values:
                row[f"{out_name}_first"] = values[0]
                if len(values) == 1:
                    row[out_name] = values[0]
    return row


def coerce_to_list(raw_value: object) -> list[object]:
    if isinstance(raw_value, (str, bytes)):
        return [raw_value]
    try:
        return list(raw_value)
    except TypeError:
        return [raw_value]
