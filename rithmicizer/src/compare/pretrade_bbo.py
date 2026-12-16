from __future__ import annotations

import pandas as pd


def _to_ns(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    median = float(numeric.dropna().median()) if numeric.notna().any() else 0.0
    if median > 1e15:
        multiplier = 1
    elif median > 1e12:
        multiplier = 1_000_000
    else:
        multiplier = 1_000_000_000
    return (numeric * multiplier).round().astype("int64")


def normalize_rithmic_trades(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["trade_ts_ns"] = _to_ns(out["recv_ts"])
    out["recv_ts_ns"] = out["trade_ts_ns"]
    out["price"] = pd.to_numeric(out["price"], errors="coerce").astype("float64")
    out["size"] = pd.to_numeric(out["size"], errors="coerce").astype("float64")
    out["side"] = pd.to_numeric(out["aggressor"], errors="coerce").map({1: 1, 2: -1}).fillna(0).astype("int8")
    out = out[(out["price"] > 0) & (out["size"] > 0) & (out["side"] != 0)].copy()
    return out.sort_values("trade_ts_ns", kind="mergesort").reset_index(drop=True)


def resolve_pretrade_bbo_from_book(
    trades: pd.DataFrame,
    book_quotes: pd.DataFrame,
    *,
    max_wait_ms: int = 5,
    trade_ts_col: str = "trade_ts_ns",
    book_ts_col: str = "book_ts_ns",
) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(
            columns=[
                *trades.columns.tolist(),
                "local_pre_bid",
                "local_pre_ask",
                "local_pre_mid",
                "local_post_bid",
                "local_post_ask",
                "local_post_mid",
                "next_book_ts_ns",
                "next_book_lag_ms",
                "has_next_book_within_wait",
            ]
        )
    left = trades.copy().sort_values(trade_ts_col, kind="mergesort").reset_index(drop=True)
    right = book_quotes.copy().sort_values(book_ts_col, kind="mergesort").reset_index(drop=True)
    pre = pd.merge_asof(
        left,
        right[[book_ts_col, "best_bid", "best_ask"]],
        left_on=trade_ts_col,
        right_on=book_ts_col,
        direction="backward",
    ).rename(columns={"best_bid": "local_pre_bid", "best_ask": "local_pre_ask"})
    post = pd.merge_asof(
        pre,
        right[[book_ts_col, "best_bid", "best_ask"]],
        left_on=trade_ts_col,
        right_on=book_ts_col,
        direction="forward",
        allow_exact_matches=False,
    ).rename(
        columns={
            book_ts_col: "next_book_ts_ns",
            "best_bid": "local_post_bid",
            "best_ask": "local_post_ask",
        }
    )
    if "next_book_ts_ns" not in post.columns and f"{book_ts_col}_y" in post.columns:
        post = post.rename(columns={f"{book_ts_col}_y": "next_book_ts_ns"})
    post["local_pre_mid"] = (post["local_pre_bid"] + post["local_pre_ask"]) / 2.0
    post["local_post_mid"] = (post["local_post_bid"] + post["local_post_ask"]) / 2.0
    post["next_book_lag_ms"] = (post["next_book_ts_ns"] - post[trade_ts_col]) / 1_000_000.0
    post["has_next_book_within_wait"] = post["next_book_lag_ms"].between(0.0, float(max_wait_ms), inclusive="both")
    return post
