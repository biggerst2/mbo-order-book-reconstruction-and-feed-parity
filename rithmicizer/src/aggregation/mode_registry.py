from aggregation.mode_microburst import run_mode_microburst
from aggregation.mode_raw import run_mode_raw
from aggregation.mode_same_ts_price_side import run_mode_same_ts_price_side
from aggregation.mode_sweep_chain import run_mode_sweep_chain


def build_mode_runner(config: dict):
    mode_type = config["type"]

    if mode_type == "raw":
        return lambda events, timestamp_field="ts_event_ns": run_mode_raw(events, timestamp_field)
    if mode_type == "same_ts_price_side":
        return lambda events, timestamp_field="ts_event_ns": run_mode_same_ts_price_side(events, timestamp_field)
    if mode_type == "microburst":
        return lambda events, timestamp_field="ts_event_ns": run_mode_microburst(events, timestamp_field, config)
    if mode_type == "sweep_chain":
        return lambda events, timestamp_field="ts_event_ns": run_mode_sweep_chain(events, timestamp_field, config)
    raise ValueError(f"Unsupported mode type: {mode_type}")
