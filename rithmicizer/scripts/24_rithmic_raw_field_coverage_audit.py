from __future__ import annotations

import os
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from compare.rithmic_proto_audit import (
    RMB_MARKER,
    classify_payload,
    coerce_to_list,
    ensure_proto_modules,
    extract_template_id,
    flatten_message,
    iter_decompressed_zstd_frames,
    iter_rmb_records,
    load_proto_modules,
)


EXPECTED_FIELDS = {
    "depth_by_order": [
        "source_ssboe",
        "source_usecs",
        "source_nsecs",
        "ssboe",
        "usecs",
        "sequence_number",
        "exchange_order_id",
        "update_type",
        "transaction_type",
        "depth_price",
        "depth_size",
        "depth_order_priority",
    ],
    "depth_by_order_end_event": [
        "sequence_number",
        "ssboe",
        "usecs",
        "symbol",
        "exchange",
    ],
    "last_trade": [
        "trade_price",
        "trade_size",
        "aggressor",
        "exchange_order_id",
        "aggressor_exchange_order_id",
        "source_ssboe",
        "source_usecs",
        "source_nsecs",
        "ssboe",
        "usecs",
    ],
    "best_bid_offer": [
        "bid_price",
        "ask_price",
        "bid_size",
        "ask_size",
        "lean_price",
        "ssboe",
        "usecs",
        "is_snapshot",
    ],
    "order_book": [
        "update_type",
        "bid_price",
        "bid_size",
        "ask_price",
        "ask_size",
        "ssboe",
        "usecs",
    ],
}


def _field_is_present(sample_rows: list[dict[str, object]], field: str) -> bool:
    if field.endswith("_price") or field.endswith("_size") or field.endswith("_count") or field.endswith("_first"):
        return any(field in row for row in sample_rows)
    return any(field in row for row in sample_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--proto-dir", default=os.environ.get("RITHMIC_PROTO_SRC_DIR", "vendor_proto_src"))
    parser.add_argument("--proto-out-dir", default="data/tmp/proto_gen")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--sample-limit", type=int, default=200)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    generated_dir = ensure_proto_modules(args.proto_dir, args.proto_out_dir)
    modules = load_proto_modules(generated_dir)

    template_rows: list[dict[str, object]] = []
    field_rows: list[dict[str, object]] = []
    sample_rows: dict[str, list[dict[str, object]]] = {
        "depth_by_order": [],
        "last_trade": [],
        "best_bid_offer": [],
    }
    kind_cache: dict[int, tuple[str, object | None, set[str]]] = {}

    frame_count = 0
    record_count = 0
    control_record_count = 0
    class_counts: dict[str, int] = {}
    kind_counts: dict[tuple[int, int | None, str], int] = {}
    field_presence: dict[tuple[str, str], int] = {}
    snapshot_markers = set()
    order_book_update_values = set()

    for frame_bytes in iter_decompressed_zstd_frames(args.input):
        frame_count += 1
        start = frame_bytes.find(RMB_MARKER)
        if start < 0:
            if args.max_frames and frame_count >= args.max_frames:
                break
            continue
        for record in iter_rmb_records(frame_bytes[start:]):
            record_count += 1
            kind = int(record["kind"])
            if kind <= 0:
                control_record_count += 1
                continue

            template_id = extract_template_id(record["payload"])
            if kind not in kind_cache:
                kind_cache[kind] = classify_payload(record["payload"], modules)
            class_name, message, fields = kind_cache[kind]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
            kind_counts[(kind, template_id, class_name)] = kind_counts.get((kind, template_id, class_name), 0) + 1

            row = flatten_message(record, class_name, message, fields)
            if class_name in sample_rows and len(sample_rows[class_name]) < args.sample_limit:
                sample_rows[class_name].append(row)

            for field_name in fields:
                field_presence[(class_name, field_name)] = field_presence.get((class_name, field_name), 0) + 1

            if class_name == "order_book" and message is not None and "update_type" in fields:
                order_book_update_values.update(int(v) for v in coerce_to_list(getattr(message, "update_type")))
            if class_name in {"best_bid_offer", "last_trade"} and message is not None and "is_snapshot" in fields:
                snapshot_markers.add(bool(getattr(message, "is_snapshot")))

        if args.max_frames and frame_count >= args.max_frames:
            break

    for (kind, template_id, class_name), count in sorted(kind_counts.items()):
        template_rows.append(
            {
                "kind": kind,
                "template_id": template_id,
                "message_class": class_name,
                "count": count,
            }
        )

    for class_name, expected_fields in EXPECTED_FIELDS.items():
        total = class_counts.get(class_name, 0)
        for field_name in expected_fields:
            present_count = field_presence.get((class_name, field_name), 0)
            field_rows.append(
                {
                    "message_class": class_name,
                    "field_name": field_name,
                    "present_count": present_count,
                    "message_count": total,
                    "coverage": round(present_count / total, 6) if total else 0.0,
                }
            )

    pd.DataFrame(template_rows).to_csv(out_dir / "template_counts.csv", index=False)
    pd.DataFrame(field_rows).to_csv(out_dir / "missing_fields.csv", index=False)
    for class_name, rows in sample_rows.items():
        file_name = {
            "depth_by_order": "sample_dbo_messages.parquet",
            "last_trade": "sample_trade_messages.parquet",
            "best_bid_offer": "sample_bbo_messages.parquet",
        }[class_name]
        pd.DataFrame(rows).to_parquet(out_dir / file_name, index=False)

    summary = {
        "input_file": str(args.input),
        "frames_scanned": frame_count,
        "records_scanned": record_count,
        "control_records": control_record_count,
        "class_counts": class_counts,
        "has_source_timestamp": field_presence.get(("depth_by_order", "source_ssboe"), 0) > 0,
        "has_plant_timestamp": field_presence.get(("depth_by_order", "ssboe"), 0) > 0 or field_presence.get(("best_bid_offer", "ssboe"), 0) > 0,
        "has_sequence_number": field_presence.get(("depth_by_order", "sequence_number"), 0) > 0 or field_presence.get(("depth_by_order_end_event", "sequence_number"), 0) > 0,
        "has_order_id": False,
        "has_exchange_order_id": field_presence.get(("depth_by_order", "exchange_order_id"), 0) > 0 or field_presence.get(("last_trade", "exchange_order_id"), 0) > 0,
        "has_update_type": field_presence.get(("depth_by_order", "update_type"), 0) > 0 or field_presence.get(("order_book", "update_type"), 0) > 0,
        "has_transaction_type": field_presence.get(("depth_by_order", "transaction_type"), 0) > 0,
        "has_begin_middle_end_solo": any(value in {4, 5, 6, 7} for value in order_book_update_values),
        "has_depth_by_order_end_event": class_counts.get("depth_by_order_end_event", 0) > 0,
        "has_snapshot_recovery_markers": bool(snapshot_markers) or any(value in {1, 3} for value in order_book_update_values),
        "has_local_recv_idx": False,
        "can_derive_local_recv_idx": True,
        "has_side_price_size": field_presence.get(("depth_by_order", "transaction_type"), 0) > 0
        and field_presence.get(("depth_by_order", "depth_price"), 0) > 0
        and field_presence.get(("depth_by_order", "depth_size"), 0) > 0,
        "order_book_update_values_seen": sorted(order_book_update_values),
        "snapshot_markers_seen": sorted(snapshot_markers),
    }
    (out_dir / "field_coverage_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
