from __future__ import annotations

from dataclasses import dataclass
import math

import pandas as pd


@dataclass(frozen=True)
class TimestampPriority:
    source: str
    jop: str
    event: str
    recv: str


DEFAULT_TIMESTAMP_PRIORITY = TimestampPriority(
    source="source",
    jop="jop",
    event="event",
    recv="recv",
)


def _coerce_ns_from_float_or_int(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    median = float(numeric.dropna().median()) if numeric.notna().any() else 0.0
    if median > 1e15:
        multiplier = 1
    elif median > 1e12:
        multiplier = 1_000_000
    else:
        multiplier = 1_000_000_000
    return (numeric * multiplier).round().astype("Int64")


def _build_optional_timestamp_ns(frame: pd.DataFrame, prefix: str) -> pd.Series:
    sec = f"{prefix}_ssboe"
    usec = f"{prefix}_usecs"
    nsec = f"{prefix}_nsecs"
    if sec in frame.columns and usec in frame.columns:
        out = (
            pd.to_numeric(frame[sec], errors="coerce").astype("Int64") * 1_000_000_000
            + pd.to_numeric(frame[usec], errors="coerce").astype("Int64") * 1_000
        )
        if nsec in frame.columns:
            out = out + pd.to_numeric(frame[nsec], errors="coerce").fillna(0).astype("Int64")
        return out
    return pd.Series(pd.array([pd.NA] * len(frame), dtype="Int64"))


def _normalize_side(value: object) -> str:
    if value in {"B", "b", 1, "1"}:
        return "B"
    if value in {"A", "a", 2, "2", "S", "s"}:
        return "A"
    return "N"


def _decode_update_action(value: object) -> tuple[str, bool]:
    if isinstance(value, str):
        upper = value.upper()
        if upper in {"BEGIN", "MIDDLE", "BOOK_BEGIN"}:
            return "set", False
        if upper in {"END", "SOLO", "BOOK_END", "END_EVENT"}:
            return "set", True
        if upper in {"ADD", "NEW", "INSERT", "SET", "UPDATE", "MODIFY"}:
            return "set", False
        if upper in {"DELETE", "REMOVE", "CANCEL"}:
            return "delete", False
    if value in {1, 2}:
        return "set", False
    if value == 3:
        return "delete", False
    return "set", False


def normalize_rithmic_raw_book(
    frame: pd.DataFrame,
    *,
    gap_ms: int = 2,
    timestamp_priority: TimestampPriority = DEFAULT_TIMESTAMP_PRIORITY,
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "recv_ts_ns",
                "event_ts_ns",
                "source_ts_ns",
                "jop_ts_ns",
                "book_ts_ns",
                "update_action",
                "side",
                "price",
                "size",
                "order_id",
                "event_boundary",
            ]
        )

    out = frame.copy()
    recv_col = "recv_ts" if "recv_ts" in out.columns else "ssboe"
    event_col = "exch_ts" if "exch_ts" in out.columns else recv_col
    out["recv_ts_ns"] = _coerce_ns_from_float_or_int(out[recv_col])
    out["event_ts_ns"] = _coerce_ns_from_float_or_int(out[event_col])
    out["source_ts_ns"] = _build_optional_timestamp_ns(out, "source")
    out["jop_ts_ns"] = _build_optional_timestamp_ns(out, "jop")

    chosen = out["recv_ts_ns"].copy()
    if timestamp_priority.recv == "recv":
        chosen = out["recv_ts_ns"].copy()
    for source_name in reversed([timestamp_priority.source, timestamp_priority.jop, timestamp_priority.event]):
        if source_name == "source":
            chosen = out["source_ts_ns"].fillna(chosen)
        elif source_name == "jop":
            chosen = out["jop_ts_ns"].fillna(chosen)
        elif source_name == "event":
            chosen = out["event_ts_ns"].fillna(chosen)
    out["book_ts_ns"] = chosen.astype("int64")

    decoded = out.get("update_type", pd.Series([1] * len(out))).apply(_decode_update_action)
    out["update_action"] = decoded.apply(lambda x: x[0])
    explicit_boundary = decoded.apply(lambda x: x[1])
    out["side"] = out.get("side", "N").apply(_normalize_side)
    out["price"] = pd.to_numeric(out.get("price", 0), errors="coerce").fillna(0.0).astype("float64")
    out["size"] = pd.to_numeric(out.get("size", 0), errors="coerce").fillna(0.0).astype("float64")
    if "order_id" in out.columns:
        out["order_id"] = pd.to_numeric(out["order_id"], errors="coerce").fillna(0).astype("int64")
    else:
        out["order_id"] = 0

    out = out.sort_values(["book_ts_ns", "recv_ts_ns"], kind="mergesort").reset_index(drop=True)
    gap_ns = gap_ms * 1_000_000
    time_gap = out["book_ts_ns"].diff().fillna(gap_ns + 1)
    out["event_boundary"] = (time_gap > gap_ns) | explicit_boundary.to_numpy()
    return out[
        [
            "recv_ts_ns",
            "event_ts_ns",
            "source_ts_ns",
            "jop_ts_ns",
            "book_ts_ns",
            "update_action",
            "side",
            "price",
            "size",
            "order_id",
            "event_boundary",
        ]
    ]


def reconstruct_bbo_from_updates(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=[*frame.columns.tolist(), "best_bid", "best_ask", "mid", "spread"])

    bids: dict[float, float] = {}
    asks: dict[float, float] = {}
    rows: list[dict[str, object]] = []

    def best_bid() -> float:
        return max(bids.keys()) if bids else 0.0

    def best_ask() -> float:
        return min(asks.keys()) if asks else 0.0

    for record in frame.to_dict("records"):
        side = record["side"]
        price = float(record["price"])
        size = float(record["size"])
        action = record["update_action"]
        levels = bids if side == "B" else asks
        if side in {"A", "B"} and price > 0:
            if action == "delete" or size <= 0:
                levels.pop(price, None)
            else:
                levels[price] = size
        bid = best_bid()
        ask = best_ask()
        rows.append(
            {
                **record,
                "best_bid": bid,
                "best_ask": ask,
                "mid": (bid + ask) / 2.0 if bid > 0 and ask > 0 else math.nan,
                "spread": ask - bid if bid > 0 and ask > 0 else math.nan,
            }
        )
    return pd.DataFrame(rows)
