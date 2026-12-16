import pandas as pd


def run_mode_sweep_chain(events: pd.DataFrame, timestamp_field: str, config: dict) -> pd.DataFrame:
    events = events.sort_values(timestamp_field).reset_index(drop=True)
    window_ns = int(config.get("window_ms", 10) * 1_000_000)
    same_side = config.get("same_side", True)
    allow_price_walk = config.get("allow_price_walk", True)
    max_level_gap_ticks = config.get("max_level_gap_ticks", 1)

    rows = []
    current = None
    price_levels = set()

    for record in events.to_dict("records"):
        ts = int(record[timestamp_field])
        if current is None:
            current = record.copy()
            current["price_start"] = current["price"]
            current["price_end"] = current["price"]
            current["event_count"] = 1
            price_levels = {record["price"]}
            continue

        tick_gap = abs(record["price"] - current["price_end"]) / 0.25
        can_join = ts - int(current[timestamp_field]) <= window_ns
        if same_side:
            can_join = can_join and (record["side"] == current["side"])
        if allow_price_walk:
            can_join = can_join and tick_gap <= max_level_gap_ticks
        else:
            can_join = can_join and record["price"] == current["price_end"]

        if can_join:
            current["size"] += record["size"]
            current["price_end"] = record["price"]
            current["best_bid"] = record["best_bid"]
            current["best_ask"] = record["best_ask"]
            current["event_count"] += 1
            current["ts_recv_ns"] = min(current["ts_recv_ns"], record["ts_recv_ns"])
            price_levels.add(record["price"])
        else:
            current["sweep_levels"] = len(price_levels)
            current["is_sweep"] = len(price_levels) > 1
            rows.append(current)
            current = record.copy()
            current["price_start"] = current["price"]
            current["price_end"] = current["price"]
            current["event_count"] = 1
            price_levels = {record["price"]}

    if current is not None:
        current["sweep_levels"] = len(price_levels)
        current["is_sweep"] = len(price_levels) > 1
        rows.append(current)

    out = pd.DataFrame(rows)
    out["is_sweep"] = out["is_sweep"].map(bool).astype(object)
    return out
