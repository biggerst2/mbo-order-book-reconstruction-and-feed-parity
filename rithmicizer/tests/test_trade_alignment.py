import pandas as pd

from compare.trade_alignment import (
    build_databento_trade_alignment_frame,
    db_side_T_native,
    db_side_T_plus_F_inverted,
    normalize_dbn_replay_price,
    quote_rule_side,
)


def test_db_side_mappings_follow_t_and_f_semantics():
    assert db_side_T_native("T", "B") == 1
    assert db_side_T_native("T", "A") == -1
    assert db_side_T_native("F", "A") == 0

    assert db_side_T_plus_F_inverted("F", "A") == 1
    assert db_side_T_plus_F_inverted("F", "B") == -1


def test_quote_rule_side_prefers_quotes_then_tick_rule():
    assert quote_rule_side(101.0, 100.0, 101.0, None, 0) == 1
    assert quote_rule_side(100.0, 100.0, 101.0, None, 0) == -1
    assert quote_rule_side(100.5, 100.0, 101.0, 100.25, -1) == 1
    assert quote_rule_side(100.5, 100.0, 101.0, 100.75, 1) == -1


def test_normalize_dbn_replay_price_converts_raw_nanoscaled_price():
    assert normalize_dbn_replay_price(26023500000000) == 26023.5


def test_build_databento_trade_alignment_frame_emits_t_and_f_rows_with_pretrade_quotes():
    events = pd.DataFrame(
        [
            {
                "ts_recv": pd.Timestamp("2026-04-15T13:29:59.000000000Z"),
                "ts_event": pd.Timestamp("2026-04-15T13:29:58.900000000Z"),
                "action": "A",
                "side": "B",
                "price": 100.0,
                "size": 2,
                "order_id": 1,
            },
            {
                "ts_recv": pd.Timestamp("2026-04-15T13:29:59.100000000Z"),
                "ts_event": pd.Timestamp("2026-04-15T13:29:59.000000000Z"),
                "action": "A",
                "side": "A",
                "price": 101.0,
                "size": 3,
                "order_id": 2,
            },
            {
                "ts_recv": pd.Timestamp("2026-04-15T13:29:59.200000000Z"),
                "ts_event": pd.Timestamp("2026-04-15T13:29:59.100000000Z"),
                "action": "T",
                "side": "B",
                "price": 101.0,
                "size": 1,
                "order_id": 999,
            },
            {
                "ts_recv": pd.Timestamp("2026-04-15T13:29:59.300000000Z"),
                "ts_event": pd.Timestamp("2026-04-15T13:29:59.200000000Z"),
                "action": "F",
                "side": "A",
                "price": 101.0,
                "size": 1,
                "order_id": 2,
            },
        ]
    )

    out = build_databento_trade_alignment_frame(events)

    assert list(out["action"]) == ["T", "F"]
    assert out.iloc[0]["best_bid"] == 100.0
    assert out.iloc[0]["best_ask"] == 101.0
    assert out.iloc[0]["side_T_native"] == 1
    assert out.iloc[1]["side_T_plus_F_inverted"] == 1
