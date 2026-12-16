import pandas as pd

from compare.pretrade_bbo import normalize_rithmic_trades, resolve_pretrade_bbo_from_book


def test_resolve_pretrade_bbo_from_book_joins_backward_and_next_book():
    trades = pd.DataFrame(
        [
            {"trade_ts_ns": 1_150_000_000, "recv_ts_ns": 1_150_000_000, "price": 100.25, "size": 1.0, "side": 1},
            {"trade_ts_ns": 1_350_000_000, "recv_ts_ns": 1_350_000_000, "price": 100.0, "size": 1.0, "side": -1},
        ]
    )
    quotes = pd.DataFrame(
        [
            {"book_ts_ns": 1_000_000_000, "best_bid": 100.0, "best_ask": 100.25, "event_boundary": True},
            {"book_ts_ns": 1_200_000_000, "best_bid": 100.25, "best_ask": 100.5, "event_boundary": True},
            {"book_ts_ns": 1_500_000_000, "best_bid": 100.0, "best_ask": 100.25, "event_boundary": True},
        ]
    )

    out = resolve_pretrade_bbo_from_book(trades, quotes, max_wait_ms=100)

    assert out.iloc[0]["local_pre_bid"] == 100.0
    assert out.iloc[0]["local_pre_ask"] == 100.25
    assert out.iloc[0]["next_book_lag_ms"] == 50.0
    assert bool(out.iloc[0]["has_next_book_within_wait"])
    assert out.iloc[1]["local_pre_bid"] == 100.25
    assert out.iloc[1]["local_pre_ask"] == 100.5
    assert not bool(out.iloc[1]["has_next_book_within_wait"])


def test_normalize_rithmic_trades_drops_zero_price_and_unknown_side():
    frame = pd.DataFrame(
        [
            {"recv_ts": 1.0, "price": 100.25, "size": 2.0, "aggressor": 1},
            {"recv_ts": 1.1, "price": 0.0, "size": 1.0, "aggressor": 1},
            {"recv_ts": 1.2, "price": 100.0, "size": 1.0, "aggressor": 0},
        ]
    )

    out = normalize_rithmic_trades(frame)

    assert len(out) == 1
    assert out.iloc[0]["price"] == 100.25
    assert out.iloc[0]["side"] == 1
