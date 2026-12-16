import pandas as pd

from compare.rithmic_raw_book import normalize_rithmic_raw_book, reconstruct_bbo_from_updates


def test_normalize_rithmic_raw_book_prefers_source_ts_and_marks_gap_boundaries():
    frame = pd.DataFrame(
        [
            {
                "recv_ts": 10.0,
                "exch_ts": 9.0,
                "source_ssboe": 8,
                "source_usecs": 500_000,
                "update_type": 1,
                "side": 1,
                "price": 100.0,
                "size": 5,
            },
            {
                "recv_ts": 10.5,
                "exch_ts": 9.5,
                "source_ssboe": 12,
                "source_usecs": 0,
                "update_type": 3,
                "side": 1,
                "price": 100.0,
                "size": 0,
            },
        ]
    )

    out = normalize_rithmic_raw_book(frame, gap_ms=2)

    assert list(out["book_ts_ns"]) == [8_500_000_000, 12_000_000_000]
    assert list(out["side"]) == ["B", "B"]
    assert list(out["update_action"]) == ["set", "delete"]
    assert list(out["event_boundary"]) == [True, True]


def test_reconstruct_bbo_from_updates_tracks_best_bid_and_ask():
    frame = pd.DataFrame(
        [
            {"book_ts_ns": 1_000, "update_action": "set", "side": "B", "price": 100.0, "size": 5.0, "event_boundary": True},
            {"book_ts_ns": 1_100, "update_action": "set", "side": "A", "price": 100.25, "size": 4.0, "event_boundary": True},
            {"book_ts_ns": 1_200, "update_action": "set", "side": "B", "price": 100.25, "size": 3.0, "event_boundary": True},
            {"book_ts_ns": 1_300, "update_action": "delete", "side": "A", "price": 100.25, "size": 0.0, "event_boundary": True},
            {"book_ts_ns": 1_400, "update_action": "set", "side": "A", "price": 100.5, "size": 2.0, "event_boundary": True},
        ]
    )

    out = reconstruct_bbo_from_updates(frame)

    assert out.iloc[1]["best_bid"] == 100.0
    assert out.iloc[1]["best_ask"] == 100.25
    assert out.iloc[2]["best_bid"] == 100.25
    assert out.iloc[2]["best_ask"] == 100.25
    assert out.iloc[4]["best_bid"] == 100.25
    assert out.iloc[4]["best_ask"] == 100.5
