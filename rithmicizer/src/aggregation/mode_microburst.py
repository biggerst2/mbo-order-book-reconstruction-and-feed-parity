import math

import pandas as pd


def _tick_gap(price_a: float, price_b: float, tick_size: float = 0.25) -> float:
    return abs(price_a - price_b) / tick_size


def run_mode_microburst(events: pd.DataFrame, timestamp_field: str, config: dict) -> pd.DataFrame:
    events = events.sort_values(timestamp_field).reset_index(drop=True)
    window_ns = int(config.get("window_ms", 1) * 1_000_000)
    same_side = config.get("same_side", True)
    same_price = config.get("same_price", True)
    max_price_gap_ticks = config.get("max_price_gap_ticks", 0)

    rows = []
    current = None
    last_ts = None

    for record in events.to_dict("records"):
        ts = int(record[timestamp_field])
        if current is None:
            current = record.copy()
            current["price_start"] = current["price"]
            current["price_end"] = current["price"]
            current["event_count"] = 1
            current["is_sweep"] = False
            current["sweep_levels"] = 0
            last_ts = ts
            continue

        can_join = ts - int(current[timestamp_field]) <= window_ns
        if same_side:
            can_join = can_join and (record["side"] == current["side"])
        if same_price:
            can_join = can_join and math.isclose(record["price"], current["price_end"])
        else:
            can_join = can_join and (_tick_gap(record["price"], current["price_end"]) <= max_price_gap_ticks)

        if can_join:
            current["size"] += record["size"]
            current["price_end"] = record["price"]
            current["best_bid"] = record["best_bid"]
            current["best_ask"] = record["best_ask"]
            current["event_count"] += 1
            current["ts_recv_ns"] = min(current["ts_recv_ns"], record["ts_recv_ns"])
            last_ts = ts
        else:
            rows.append(current)
            current = record.copy()
            current["price_start"] = current["price"]
            current["price_end"] = current["price"]
            current["event_count"] = 1
            current["is_sweep"] = False
            current["sweep_levels"] = 0
            last_ts = ts

    if current is not None:
        rows.append(current)

    return pd.DataFrame(rows)
