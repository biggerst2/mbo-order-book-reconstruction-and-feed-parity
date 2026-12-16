from __future__ import annotations

import os
import io
import struct
import sys
from pathlib import Path

import pandas as pd
import pytest
import zstandard as zstd

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from canonical.rithmic_dbo_streaming import (
    STREAM_MAGIC,
    StreamingBucketAggregator,
    iter_rithmic_records_streaming,
    run_streaming,
)


def _write_session_header(buf: bytearray, symbol: str = "NQM6", exchange: str = "CME") -> None:
    buf.extend(STREAM_MAGIC)
    buf.extend(struct.pack("<H", 1))  # version
    sym_b = symbol.encode("ascii")
    buf.append(len(sym_b))
    buf.extend(sym_b)
    exch_b = exchange.encode("ascii")
    buf.append(len(exch_b))
    buf.extend(exch_b)
    buf.extend(struct.pack("<Q", 1_776_000_000_000_000_000))  # start_ns


def _write_record(buf: bytearray, recv_ns: int, tid: int, payload: bytes) -> None:
    buf.extend(b"RMB0")
    buf.extend(struct.pack("<Q", recv_ns))
    buf.extend(struct.pack("<I", tid))
    buf.extend(struct.pack("<I", len(payload)))
    buf.extend(payload)


def _build_synthetic_pbzst(path: Path, records: list[tuple[int, int, bytes]]) -> None:
    raw = bytearray()
    _write_session_header(raw)
    for recv_ns, tid, payload in records:
        _write_record(raw, recv_ns, tid, payload)
    cctx = zstd.ZstdCompressor(level=3, write_checksum=True)
    compressed = cctx.compress(bytes(raw))
    path.write_bytes(compressed)


def _build_synthetic_multi_session_pbzst(
    path: Path,
    sessions: list[list[tuple[int, int, bytes]]],
) -> None:
    raw = bytearray()
    for records in sessions:
        _write_session_header(raw)
        for recv_ns, tid, payload in records:
            _write_record(raw, recv_ns, tid, payload)
    cctx = zstd.ZstdCompressor(level=3, write_checksum=True)
    compressed = cctx.compress(bytes(raw))
    path.write_bytes(compressed)


def test_streaming_reader_yields_records(tmp_path):
    fixture = tmp_path / "synth.pb.zst"
    _build_synthetic_pbzst(
        fixture,
        [
            (1_776_000_000_000_000_001, 160, b"\x0a\x04payl"),
            (1_776_000_000_000_000_002, 150, b"\x10\x01"),
            (1_776_000_000_000_000_003, 151, b"\xab\xcd"),
        ],
    )
    records = list(iter_rithmic_records_streaming(fixture, read_chunk=8))
    assert len(records) == 3
    assert records[0].template_id == 160
    assert records[0].capture_ts_ns == 1_776_000_000_000_000_001
    assert records[0].payload == b"\x0a\x04payl"
    assert records[2].payload == b"\xab\xcd"


def test_streaming_reader_handles_reopened_session(tmp_path):
    fixture = tmp_path / "multi.pb.zst"
    _build_synthetic_multi_session_pbzst(
        fixture,
        sessions=[
            [(1_776_000_000_000_000_001, 160, b"\x0a\x01a")],
            [(1_776_000_000_000_000_002, 150, b"\x0a\x01b")],
        ],
    )
    records = list(iter_rithmic_records_streaming(fixture))
    assert len(records) == 2
    assert records[0].payload == b"\x0a\x01a"
    assert records[1].payload == b"\x0a\x01b"


def _make_canonical_event(
    *,
    event_ts_ns: int,
    instrument: str = "NQM6",
    kind: str = "ADD",
    side: str = "N",
    add_volume: float = 0.0,
    cancel_volume: float = 0.0,
    modify_volume: float = 0.0,
    trade_size: float = 0.0,
    aggressor_side: int = 0,
    pre_bid: float = 0.0,
    pre_ask: float = 0.0,
    source_ts_ns: int | None = None,
    recv_ts_ns: int | None = None,
):
    return {
        "event_ts_ns": event_ts_ns,
        "source_ts_ns": source_ts_ns if source_ts_ns is not None else event_ts_ns,
        "plant_ts_ns": event_ts_ns,
        "recv_ts_ns": recv_ts_ns if recv_ts_ns is not None else event_ts_ns + 5_000_000,
        "instrument": instrument,
        "canonical_event_type": kind,
        "side": side,
        "add_count": 1 if kind == "ADD" else 0,
        "modify_count": 1 if kind == "MODIFY" else 0,
        "cancel_count": 1 if kind == "DELETE" else 0,
        "add_volume": add_volume,
        "modify_volume": modify_volume,
        "cancel_volume": cancel_volume,
        "trade_size": trade_size,
        "aggressor_side": aggressor_side,
        "pre_bid": pre_bid,
        "pre_ask": pre_ask,
        "post_bid": pre_bid,
        "post_ask": pre_ask,
    }


def test_bucket_aggregator_emits_one_row_per_bucket():
    base = pd.Timestamp("2026-04-22T13:00:00Z").value
    agg = StreamingBucketAggregator(bucket_seconds=5)
    # First 5s bucket
    agg.on_event(_make_canonical_event(event_ts_ns=base + 500_000_000, kind="ADD", add_volume=3.0))
    agg.on_event(_make_canonical_event(event_ts_ns=base + 1_500_000_000, kind="DELETE", cancel_volume=2.0))
    # Second 5s bucket
    agg.on_event(_make_canonical_event(event_ts_ns=base + 6_000_000_000, kind="MODIFY", modify_volume=1.0))
    df = agg.finalize()
    assert len(df) == 2
    row0 = df.iloc[0]
    assert row0["add_count"] == 1
    assert row0["delete_count"] == 1
    assert row0["add_volume"] == 3.0
    assert row0["delete_volume"] == 2.0
    assert row0["event_rate"] == pytest.approx(2 / 5)
    assert row0["cancel_to_add_ratio"] == 1.0
    row1 = df.iloc[1]
    assert row1["modify_count"] == 1
    assert row1["delete_count"] == 0


def test_bucket_aggregator_signed_volume_uses_aggressor_side():
    base = pd.Timestamp("2026-04-22T13:00:00Z").value
    agg = StreamingBucketAggregator(bucket_seconds=5)
    agg.on_event(_make_canonical_event(event_ts_ns=base, kind="TRADE", trade_size=4.0, aggressor_side=1))
    agg.on_event(_make_canonical_event(event_ts_ns=base + 1, kind="TRADE", trade_size=2.0, aggressor_side=-1))
    df = agg.finalize()
    assert df.iloc[0]["rithmic_trade_count"] == 2
    assert df.iloc[0]["rithmic_trade_volume"] == 6.0
    assert df.iloc[0]["rithmic_signed_volume"] == 2.0  # +4 - 2
    assert df.iloc[0]["rithmic_delta"] == 2.0


def test_bucket_aggregator_bbo_fallback_from_pre_quotes():
    base = pd.Timestamp("2026-04-22T13:00:00Z").value
    agg = StreamingBucketAggregator(bucket_seconds=1)
    agg.on_event(_make_canonical_event(event_ts_ns=base, kind="ADD", pre_bid=26800.0, pre_ask=26800.25))
    df = agg.finalize()
    assert df.iloc[0]["rithmic_bid"] == 26800.0
    assert df.iloc[0]["rithmic_ask"] == 26800.25
    assert df.iloc[0]["rithmic_mid"] == 26800.125
    assert df.iloc[0]["rithmic_spread"] == 0.25


def test_bucket_aggregator_latency_is_avg_per_bucket():
    base = pd.Timestamp("2026-04-22T13:00:00Z").value
    agg = StreamingBucketAggregator(bucket_seconds=5)
    # latency = (recv - source) / 1e6 ms.
    agg.on_event(
        _make_canonical_event(
            event_ts_ns=base,
            kind="ADD",
            source_ts_ns=base,
            recv_ts_ns=base + 10_000_000,  # 10 ms
        )
    )
    agg.on_event(
        _make_canonical_event(
            event_ts_ns=base + 1_000_000_000,
            kind="ADD",
            source_ts_ns=base + 1_000_000_000,
            recv_ts_ns=base + 1_000_000_000 + 30_000_000,  # 30 ms
        )
    )
    df = agg.finalize()
    assert df.iloc[0]["rithmic_latency_ms"] == pytest.approx(20.0)


def test_stage_b_per_side_counts_and_ofi_dofi_formula():
    """Exact port of mbo_feature_pipeline_v3 formulas:
        dofi_bid = arrive_bid - cancel_bid
        dofi_ask = arrive_ask - cancel_ask
        ofi_1s   = (arrive_bid - cancel_bid) - (arrive_ask - cancel_ask)
        cancel_asymmetry = (cancel_bid - cancel_ask) / (cancel_bid + cancel_ask)
    """
    base = pd.Timestamp("2026-04-23T12:00:00Z").value
    agg = StreamingBucketAggregator(bucket_seconds=1)
    # Bucket #1: 5 bid adds, 2 ask adds, 1 bid delete, 3 ask deletes.
    for _ in range(5):
        agg.on_event(_make_canonical_event(event_ts_ns=base, kind="ADD", side="B"))
    for _ in range(2):
        agg.on_event(_make_canonical_event(event_ts_ns=base, kind="ADD", side="A"))
    agg.on_event(_make_canonical_event(event_ts_ns=base, kind="DELETE", side="B"))
    for _ in range(3):
        agg.on_event(_make_canonical_event(event_ts_ns=base, kind="DELETE", side="A"))
    # Force bucket close by advancing time.
    agg.on_event(_make_canonical_event(event_ts_ns=base + 2_000_000_000, kind="ADD", side="B"))
    df = agg.finalize()
    r = df.iloc[0]
    assert r["arrive_bid"] == 5
    assert r["arrive_ask"] == 2
    assert r["cancel_bid"] == 1
    assert r["cancel_ask"] == 3
    assert r["dofi_bid"] == 4.0       # 5 - 1
    assert r["dofi_ask"] == -1.0      # 2 - 3
    assert r["ofi_1s"] == 5.0         # 4 - (-1)
    assert r["cancel_asymmetry"] == pytest.approx((1 - 3) / (1 + 3))


def test_stage_b_cancel_asymmetry_zero_when_no_cancels():
    base = pd.Timestamp("2026-04-23T12:00:00Z").value
    agg = StreamingBucketAggregator(bucket_seconds=1)
    agg.on_event(_make_canonical_event(event_ts_ns=base, kind="ADD", side="B"))
    df = agg.finalize()
    assert df.iloc[0]["cancel_asymmetry"] == 0.0


def test_stage_b_modify_does_not_affect_arrive_or_cancel():
    base = pd.Timestamp("2026-04-23T12:00:00Z").value
    agg = StreamingBucketAggregator(bucket_seconds=1)
    for _ in range(4):
        agg.on_event(_make_canonical_event(event_ts_ns=base, kind="MODIFY", side="B"))
    df = agg.finalize()
    r = df.iloc[0]
    assert r["arrive_bid"] == 0
    assert r["cancel_bid"] == 0
    assert r["dofi_bid"] == 0.0
    assert r["ofi_1s"] == 0.0


def test_run_streaming_produces_parquets_on_synthetic_records(tmp_path):
    """End-to-end: build a pb.zst with real depth_by_order + last_trade protos,
    run the streaming pipeline, confirm parquet rows exist with expected schema."""
    # Load proto classes once.
    from compare.rithmic_proto_audit import ensure_proto_modules, load_proto_modules

    proto_dir = Path(os.environ.get("RITHMIC_PROTO_SRC_DIR", "vendor_proto_src"))
    proto_out_dir = tmp_path / "proto_gen"
    if not proto_dir.exists():
        pytest.skip("Rithmic proto dir unavailable; streaming e2e skipped")
    generated = ensure_proto_modules(proto_dir, proto_out_dir)
    modules = load_proto_modules(generated)
    DBO = modules["depth_by_order"]
    Trade = modules["last_trade"]

    def _dbo_payload(update_type, side, price, size, oid="A1", ts_ns=None):
        msg = DBO()
        msg.template_id = 160
        if ts_ns is None:
            ts_ns = 1_776_000_000_000_000_000
        msg.source_ssboe = ts_ns // 1_000_000_000
        msg.source_usecs = (ts_ns % 1_000_000_000) // 1_000
        msg.source_nsecs = ts_ns % 1_000
        msg.ssboe = msg.source_ssboe
        msg.usecs = msg.source_usecs
        msg.symbol = "NQM6"
        msg.update_type.append(update_type)
        msg.transaction_type.append(side)
        msg.depth_price.append(price)
        msg.depth_size.append(size)
        msg.depth_order_priority.append(1)
        msg.exchange_order_id.append(oid)
        return msg.SerializeToString()

    def _trade_payload(price, size, aggr, ts_ns):
        msg = Trade()
        msg.template_id = 150
        msg.source_ssboe = ts_ns // 1_000_000_000
        msg.source_usecs = (ts_ns % 1_000_000_000) // 1_000
        msg.source_nsecs = ts_ns % 1_000
        msg.ssboe = msg.source_ssboe
        msg.usecs = msg.source_usecs
        msg.symbol = "NQM6"
        msg.trade_price = price
        msg.trade_size = size
        msg.aggressor = aggr
        return msg.SerializeToString()

    t0 = 1_776_000_000_000_000_000
    fixture = tmp_path / "stream.pb.zst"
    _build_synthetic_pbzst(
        fixture,
        [
            (t0, 160, _dbo_payload(1, 1, 26800.00, 4, oid="A1", ts_ns=t0)),  # ADD bid
            (t0 + 100_000_000, 160, _dbo_payload(1, 2, 26800.25, 5, oid="A2", ts_ns=t0 + 100_000_000)),  # ADD ask
            (t0 + 200_000_000, 150, _trade_payload(26800.25, 2, 1, t0 + 200_000_000)),  # aggressive buy
            (t0 + 1_100_000_000, 160, _dbo_payload(3, 1, 26800.00, 4, oid="A1", ts_ns=t0 + 1_100_000_000)),  # DELETE bid
        ],
    )

    out_dir = tmp_path / "out"
    stats = run_streaming(
        input_path=fixture,
        out_dir=out_dir,
        proto_dir=proto_dir,
        proto_out_dir=proto_out_dir,
        buckets=("1s", "5s"),
        flush_every_seconds=300.0,
    )

    assert stats.records_in == 4
    assert stats.canonical_events >= 3
    for bucket in ("1s", "5s"):
        path = out_dir / f"rithmic_dbo_features_{bucket}.parquet"
        assert path.exists()
        df = pd.read_parquet(path)
        assert not df.empty
        assert "add_count" in df.columns
        assert "rithmic_trade_count" in df.columns
        total_add = int(df["add_count"].sum())
        total_del = int(df["delete_count"].sum())
        assert total_add == 2
        assert total_del == 1
        assert int(df["rithmic_trade_count"].sum()) == 1
        assert float(df["rithmic_signed_volume"].sum()) == 2.0
