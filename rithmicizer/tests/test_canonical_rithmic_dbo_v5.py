from __future__ import annotations

import pandas as pd

from canonical.rithmic_dbo_event_builder import (
    CANONICAL_V5_COLUMNS,
    build_canonical_v5_from_dataframes,
)


def _dbo(
    *,
    local_recv_idx: int,
    source_ts_ns: int,
    plant_ts_ns: int,
    recv_ts_ns: int,
    sequence_number: int,
    exchange_order_id: str,
    update_type: int,
    transaction_type: int,
    price: float,
    size: int,
    priority: int = 1,
) -> dict:
    return {
        "instrument": "NQM6",
        "local_recv_idx": local_recv_idx,
        "source_ts_ns": source_ts_ns,
        "plant_ts_ns": plant_ts_ns,
        "recv_ts_ns": recv_ts_ns,
        "sequence_number": sequence_number,
        "exchange_order_id": exchange_order_id,
        "update_type": update_type,
        "transaction_type": transaction_type,
        "depth_price": price,
        "depth_size": size,
        "depth_order_priority": priority,
    }


def _trade(
    *,
    local_recv_idx: int,
    source_ts_ns: int,
    plant_ts_ns: int,
    recv_ts_ns: int,
    trade_price: float,
    trade_size: int,
    aggressor: int,
    exchange_order_id: str,
    aggressor_exchange_order_id: str,
) -> dict:
    return {
        "instrument": "NQM6",
        "local_recv_idx": local_recv_idx,
        "source_ts_ns": source_ts_ns,
        "plant_ts_ns": plant_ts_ns,
        "recv_ts_ns": recv_ts_ns,
        "trade_price": trade_price,
        "trade_size": trade_size,
        "aggressor": aggressor,
        "exchange_order_id": exchange_order_id,
        "aggressor_exchange_order_id": aggressor_exchange_order_id,
    }


def test_v5_emits_schema_and_order_lifecycle_counts():
    dbo = pd.DataFrame(
        [
            _dbo(local_recv_idx=1, source_ts_ns=1_000, plant_ts_ns=1_100, recv_ts_ns=1_200, sequence_number=10, exchange_order_id="bid1", update_type=1, transaction_type=1, price=100.00, size=5),
            _dbo(local_recv_idx=2, source_ts_ns=1_000, plant_ts_ns=1_101, recv_ts_ns=1_201, sequence_number=11, exchange_order_id="bid1", update_type=2, transaction_type=1, price=100.00, size=3),
            _dbo(local_recv_idx=3, source_ts_ns=1_000, plant_ts_ns=1_102, recv_ts_ns=1_202, sequence_number=12, exchange_order_id="bid1", update_type=3, transaction_type=1, price=100.00, size=3),
        ]
    )

    out = build_canonical_v5_from_dataframes(dbo, pd.DataFrame())

    assert list(out.columns) == list(CANONICAL_V5_COLUMNS)
    assert list(out["canonical_event_type"]) == ["ADD", "MODIFY", "DELETE"]
    assert list(out["add_count"]) == [1, 0, 0]
    assert list(out["modify_count"]) == [0, 1, 0]
    assert list(out["cancel_count"]) == [0, 0, 1]
    assert out.iloc[0]["post_bid"] == 100.0
    assert out.iloc[2]["post_bid"] == 0.0
    assert out["event_group_id"].nunique() == 1
    assert (out["event_group_quality"] == "source_ts_sequence").all()


def test_v5_trade_row_uses_asof_book_and_native_aggressor():
    dbo = pd.DataFrame(
        [
            _dbo(local_recv_idx=1, source_ts_ns=1_000, plant_ts_ns=1_100, recv_ts_ns=1_200, sequence_number=10, exchange_order_id="bid1", update_type=1, transaction_type=1, price=100.00, size=5),
            _dbo(local_recv_idx=2, source_ts_ns=1_010, plant_ts_ns=1_110, recv_ts_ns=1_210, sequence_number=11, exchange_order_id="ask1", update_type=1, transaction_type=2, price=100.25, size=4),
        ]
    )
    trades = pd.DataFrame(
        [
            _trade(local_recv_idx=3, source_ts_ns=2_000, plant_ts_ns=2_050, recv_ts_ns=2_100, trade_price=100.25, trade_size=1, aggressor=1, exchange_order_id="ask1", aggressor_exchange_order_id="buy1")
        ]
    )

    out = build_canonical_v5_from_dataframes(dbo, trades)
    trade_row = out[out["canonical_event_type"] == "TRADE"].iloc[0]

    assert trade_row["aggressor_side"] == 1
    assert trade_row["aggressor_side_quality"] == "native"
    assert trade_row["pre_bid"] == 100.0
    assert trade_row["pre_ask"] == 100.25
    assert trade_row["post_bid"] == 100.0
    assert trade_row["post_ask"] == 100.25
    assert trade_row["trade_book_link_quality"] == "asof_book"


def test_v5_falls_back_to_recv_group_quality_when_source_ts_missing():
    dbo = pd.DataFrame(
        [
            _dbo(local_recv_idx=1, source_ts_ns=0, plant_ts_ns=1_100, recv_ts_ns=1_200, sequence_number=0, exchange_order_id="bid1", update_type=1, transaction_type=1, price=100.00, size=5),
            _dbo(local_recv_idx=2, source_ts_ns=0, plant_ts_ns=1_101, recv_ts_ns=1_201, sequence_number=0, exchange_order_id="ask1", update_type=1, transaction_type=2, price=100.25, size=4),
        ]
    )

    out = build_canonical_v5_from_dataframes(dbo, pd.DataFrame())

    assert (out["event_group_quality"] == "recv_order_fallback").all()
    assert out["event_group_id"].nunique() == 2
