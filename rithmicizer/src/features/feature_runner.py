import pandas as pd


FEATURE_COLUMNS = [
    "timestamp",
    "trade_count",
    "avg_trade_size",
    "signed_volume",
    "delta_30s",
    "trade_sign_acf_1",
    "trade_sign_acf_2",
    "effective_spread",
    "sweep_levels",
]


def _acf_from_signs(signs: list[int], lag: int) -> float:
    if len(signs) <= lag:
        return 0.0
    if signs[-1] == signs[-1 - lag]:
        return 1.0
    return -1.0


def generate_feature_frame(events: pd.DataFrame, timestamp_field: str = "ts_event_ns", bin_size: str = "1s") -> pd.DataFrame:
    df = events.copy()
    df["timestamp"] = pd.to_datetime(df[timestamp_field], utc=True, unit="ns").dt.floor(bin_size)
    df["signed_size"] = df["size"] * df["side"]
    df["mid_event"] = (df["best_bid"] + df["best_ask"]) / 2.0
    df["effective_spread_event"] = 2.0 * df["side"] * (df["price"] - df["mid_event"])
    grouped = (
        df.groupby("timestamp", as_index=False)
        .agg(
            trade_count=("size", "size"),
            avg_trade_size=("size", "mean"),
            signed_volume=("signed_size", "sum"),
            effective_spread=("effective_spread_event", "mean"),
            sweep_levels=("sweep_levels", "max"),
            side_last=("side", "last"),
        )
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    grouped["delta_30s"] = grouped["signed_volume"].rolling(30, min_periods=1).sum()

    signs = grouped["side_last"].astype(int).tolist()
    grouped["trade_sign_acf_1"] = [_acf_from_signs(signs[: i + 1], 1) for i in range(len(signs))]
    grouped["trade_sign_acf_2"] = [_acf_from_signs(signs[: i + 1], 2) for i in range(len(signs))]

    return grouped[FEATURE_COLUMNS]
