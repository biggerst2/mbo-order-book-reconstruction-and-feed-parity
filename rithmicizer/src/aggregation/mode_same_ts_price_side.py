import pandas as pd


def run_mode_same_ts_price_side(events: pd.DataFrame, timestamp_field: str) -> pd.DataFrame:
    group_cols = [timestamp_field, "price", "side"]
    grouped = (
        events.groupby(group_cols, dropna=False, as_index=False)
        .agg(
            size=("size", "sum"),
            ts_recv_ns=("ts_recv_ns", "min"),
            best_bid=("best_bid", "last"),
            best_ask=("best_ask", "last"),
            event_count=("size", "size"),
        )
        .sort_values(timestamp_field)
        .reset_index(drop=True)
    )
    grouped["price_start"] = grouped["price"]
    grouped["price_end"] = grouped["price"]
    grouped["is_sweep"] = False
    grouped["sweep_levels"] = 0
    return grouped
