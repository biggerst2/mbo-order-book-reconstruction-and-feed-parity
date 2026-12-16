import pandas as pd


def run_mode_raw(events: pd.DataFrame, timestamp_field: str) -> pd.DataFrame:
    out = events.copy()
    out["event_count"] = 1
    out["price_start"] = out["price"]
    out["price_end"] = out["price"]
    if "is_sweep" in out.columns:
        out["is_sweep"] = out["is_sweep"].fillna(False).astype(bool)
    else:
        out["is_sweep"] = False
    if "sweep_levels" in out.columns:
        out["sweep_levels"] = out["sweep_levels"].fillna(0).astype(int)
    else:
        out["sweep_levels"] = 0
    return out.sort_values(timestamp_field).reset_index(drop=True)
