from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Iterable

import pandas as pd
from sortedcontainers import SortedDict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compare.rithmic_proto_audit import (
    classify_payload,
    coerce_to_list,
    ensure_proto_modules,
    extract_template_id,
    iter_decompressed_zstd_frames,
    iter_rmb_records,
    load_proto_modules,
)


CANONICAL_V5_COLUMNS: tuple[str, ...] = (
    "event_ts_ns",
    "source_ts_ns",
    "plant_ts_ns",
    "recv_ts_ns",
    "local_recv_idx",
    "instrument",
    "sequence_number",
    "exchange_order_id",
    "event_order_key",
    "event_group_id",
    "event_group_quality",
    "dbo_update_type",
    "dbo_transaction_type",
    "canonical_event_type",
    "order_lifecycle_quality",
    "trade_book_link_quality",
    "aggressor_side",
    "aggressor_side_quality",
    "trade_price",
    "trade_size",
    "depth_price",
    "depth_size",
    "pre_bid",
    "pre_ask",
    "pre_mid",
    "post_bid",
    "post_ask",
    "post_mid",
    "cluster_pre_bid",
    "cluster_pre_ask",
    "cluster_pre_mid",
    "book_valid",
    "book_invalid_reason",
    "add_count",
    "modify_count",
    "cancel_count",
    "add_volume",
    "modify_volume",
    "cancel_volume",
    "levels_crossed",
    "is_sweep",
    "sweep_levels",
)


def _mid_or_nan(bid: float, ask: float) -> float:
    if bid <= 0 or ask <= 0:
        return math.nan
    return (bid + ask) / 2.0


def _to_side(transaction_type: int | str | None) -> str:
    if transaction_type in {1, "BUY", "B", "1"}:
        return "B"
    if transaction_type in {2, "SELL", "A", "2"}:
        return "A"
    return "N"


def _map_dbo_event(update_type: int) -> tuple[str, str]:
    if update_type == 1:
        return "ADD", "native_dbo"
    if update_type == 2:
        return "MODIFY", "native_dbo"
    if update_type == 3:
        return "DELETE", "native_dbo"
    return "UNKNOWN", "unknown_update_type"


class _DboOrderBook:
    def __init__(self) -> None:
        self._orders: dict[str, tuple[str, float, float, int]] = {}
        self._bids: SortedDict = SortedDict()
        self._asks: SortedDict = SortedDict()

    def best_bid(self) -> float:
        if not self._bids:
            return 0.0
        key, _ = self._bids.peekitem(0)
        return -float(key)

    def best_ask(self) -> float:
        if not self._asks:
            return 0.0
        key, _ = self._asks.peekitem(0)
        return float(key)

    def get_order(self, exchange_order_id: str) -> tuple[str, float, float, int] | None:
        return self._orders.get(exchange_order_id)

    def apply_dbo(
        self,
        *,
        exchange_order_id: str,
        side: str,
        price: float,
        size: float,
        priority: int,
        update_type: int,
    ) -> tuple[str, float, float]:
        prev = self._orders.get(exchange_order_id)
        previous_size = float(prev[2]) if prev is not None else 0.0
        canonical_event_type, quality = _map_dbo_event(update_type)
        if canonical_event_type == "ADD":
            if prev is not None:
                self._remove_order(exchange_order_id)
                quality = "replaced_existing_on_add"
            self._add_order(exchange_order_id, side, price, size, priority)
        elif canonical_event_type == "MODIFY":
            if prev is None:
                quality = "modify_without_prior"
            else:
                self._remove_order(exchange_order_id)
            self._add_order(exchange_order_id, side, price, size, priority)
        elif canonical_event_type == "DELETE":
            if prev is None:
                quality = "delete_without_prior"
            else:
                self._remove_order(exchange_order_id)
        return canonical_event_type, quality, previous_size

    def _add_order(self, exchange_order_id: str, side: str, price: float, size: float, priority: int) -> None:
        if side not in {"A", "B"} or price <= 0 or size <= 0:
            return
        self._orders[exchange_order_id] = (side, price, size, priority)
        levels = self._bids if side == "B" else self._asks
        key = -price if side == "B" else price
        levels[key] = levels.get(key, 0.0) + size

    def _remove_order(self, exchange_order_id: str) -> None:
        prev = self._orders.pop(exchange_order_id, None)
        if prev is None:
            return
        side, price, size, _ = prev
        levels = self._bids if side == "B" else self._asks
        key = -price if side == "B" else price
        new_value = levels.get(key, 0.0) - size
        if new_value <= 0:
            levels.pop(key, None)
        else:
            levels[key] = new_value


def _normalize_dbo_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "instrument",
                "local_recv_idx",
                "source_ts_ns",
                "plant_ts_ns",
                "recv_ts_ns",
                "sequence_number",
                "exchange_order_id",
                "update_type",
                "transaction_type",
                "depth_price",
                "depth_size",
                "depth_order_priority",
            ]
        )
    out = frame.copy()
    out["instrument"] = out["instrument"].fillna("").astype(str)
    for col in ["local_recv_idx", "source_ts_ns", "plant_ts_ns", "recv_ts_ns", "sequence_number", "depth_order_priority"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype("int64")
    out["exchange_order_id"] = out["exchange_order_id"].fillna("").astype(str)
    out["update_type"] = pd.to_numeric(out["update_type"], errors="coerce").fillna(0).astype("int64")
    out["transaction_type"] = pd.to_numeric(out["transaction_type"], errors="coerce").fillna(0).astype("int64")
    out["depth_price"] = pd.to_numeric(out["depth_price"], errors="coerce").fillna(0.0).astype("float64")
    out["depth_size"] = pd.to_numeric(out["depth_size"], errors="coerce").fillna(0.0).astype("float64")
    return out.sort_values(
        ["instrument", "source_ts_ns", "sequence_number", "local_recv_idx"],
        kind="mergesort",
    ).reset_index(drop=True)


def _normalize_trade_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "instrument",
                "local_recv_idx",
                "source_ts_ns",
                "plant_ts_ns",
                "recv_ts_ns",
                "trade_price",
                "trade_size",
                "aggressor",
                "exchange_order_id",
                "aggressor_exchange_order_id",
            ]
        )
    out = frame.copy()
    out["instrument"] = out["instrument"].fillna("").astype(str)
    for col in ["local_recv_idx", "source_ts_ns", "plant_ts_ns", "recv_ts_ns"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype("int64")
    out["trade_price"] = pd.to_numeric(out["trade_price"], errors="coerce").fillna(0.0).astype("float64")
    out["trade_size"] = pd.to_numeric(out["trade_size"], errors="coerce").fillna(0.0).astype("float64")
    out["aggressor"] = pd.to_numeric(out["aggressor"], errors="coerce").fillna(0).astype("int64")
    out["exchange_order_id"] = out["exchange_order_id"].fillna("").astype(str)
    out["aggressor_exchange_order_id"] = out["aggressor_exchange_order_id"].fillna("").astype(str)
    out = out[(out["trade_price"] > 0) & (out["trade_size"] > 0)].copy()
    return out.sort_values(
        ["instrument", "source_ts_ns", "plant_ts_ns", "recv_ts_ns", "local_recv_idx"],
        kind="mergesort",
    ).reset_index(drop=True)


def build_canonical_v5_from_dataframes(
    dbo_events: pd.DataFrame,
    trade_events: pd.DataFrame,
    *,
    group_gap_ns: int = 1_000_000,
) -> pd.DataFrame:
    dbo = _normalize_dbo_frame(dbo_events)
    trades = _normalize_trade_frame(trade_events)

    stream_rows: list[dict[str, object]] = []
    for row in dbo.to_dict("records"):
        stream_rows.append({**row, "_stream_type": "dbo"})
    for row in trades.to_dict("records"):
        stream_rows.append({**row, "_stream_type": "trade"})
    if not stream_rows:
        return pd.DataFrame(columns=list(CANONICAL_V5_COLUMNS))

    stream = pd.DataFrame(stream_rows).sort_values(
        ["instrument", "source_ts_ns", "plant_ts_ns", "recv_ts_ns", "local_recv_idx", "_stream_type"],
        kind="mergesort",
    ).reset_index(drop=True)

    books: dict[str, _DboOrderBook] = {}
    last_group_state: dict[str, dict[str, object]] = {}
    event_group_id = 0
    emitted: list[dict[str, object]] = []

    for row in stream.to_dict("records"):
        instrument = str(row["instrument"])
        book = books.setdefault(instrument, _DboOrderBook())
        pre_bid = book.best_bid()
        pre_ask = book.best_ask()
        cluster_pre_bid = pre_bid
        cluster_pre_ask = pre_ask

        if row["_stream_type"] == "dbo":
            current_source_ts = int(row["source_ts_ns"])
            current_seq = int(row["sequence_number"])
            state = last_group_state.get(instrument)
            if current_source_ts > 0 and current_seq > 0:
                if (
                    state is not None
                    and state["source_ts_ns"] > 0
                    and current_source_ts - state["source_ts_ns"] <= group_gap_ns
                    and current_seq - state["sequence_number"] in {0, 1}
                ):
                    group_id = int(state["event_group_id"])
                    group_quality = "source_ts_sequence"
                    cluster_pre_bid = float(state["cluster_pre_bid"])
                    cluster_pre_ask = float(state["cluster_pre_ask"])
                else:
                    event_group_id += 1
                    group_id = event_group_id
                    group_quality = "source_ts_sequence"
                    cluster_pre_bid = pre_bid
                    cluster_pre_ask = pre_ask
            else:
                event_group_id += 1
                group_id = event_group_id
                group_quality = "recv_order_fallback"
                cluster_pre_bid = pre_bid
                cluster_pre_ask = pre_ask

            last_group_state[instrument] = {
                "event_group_id": group_id,
                "source_ts_ns": current_source_ts,
                "sequence_number": current_seq,
                "cluster_pre_bid": cluster_pre_bid,
                "cluster_pre_ask": cluster_pre_ask,
            }

            side = _to_side(int(row["transaction_type"]))
            canonical_event_type, lifecycle_quality, previous_size = book.apply_dbo(
                exchange_order_id=str(row["exchange_order_id"]),
                side=side,
                price=float(row["depth_price"]),
                size=float(row["depth_size"]),
                priority=int(row["depth_order_priority"]),
                update_type=int(row["update_type"]),
            )
            post_bid = book.best_bid()
            post_ask = book.best_ask()

            add_count = 1 if canonical_event_type == "ADD" else 0
            modify_count = 1 if canonical_event_type == "MODIFY" else 0
            cancel_count = 1 if canonical_event_type == "DELETE" else 0
            add_volume = float(row["depth_size"]) if add_count else 0.0
            modify_volume = abs(float(row["depth_size"]) - previous_size) if modify_count else 0.0
            cancel_volume = previous_size if cancel_count and previous_size > 0 else (float(row["depth_size"]) if cancel_count else 0.0)

            emitted.append(
                {
                    "event_ts_ns": current_source_ts if current_source_ts > 0 else int(row["recv_ts_ns"]),
                    "source_ts_ns": current_source_ts,
                    "plant_ts_ns": int(row["plant_ts_ns"]),
                    "recv_ts_ns": int(row["recv_ts_ns"]),
                    "local_recv_idx": int(row["local_recv_idx"]),
                    "instrument": instrument,
                    "sequence_number": current_seq,
                    "exchange_order_id": str(row["exchange_order_id"]),
                    "event_order_key": f"{instrument}:{current_source_ts}:{current_seq}:{int(row['local_recv_idx'])}",
                    "event_group_id": group_id,
                    "event_group_quality": group_quality,
                    "dbo_update_type": int(row["update_type"]),
                    "dbo_transaction_type": int(row["transaction_type"]),
                    "canonical_event_type": canonical_event_type,
                    "order_lifecycle_quality": lifecycle_quality,
                    "trade_book_link_quality": "",
                    "aggressor_side": 0,
                    "aggressor_side_quality": "unknown",
                    "trade_price": math.nan,
                    "trade_size": 0.0,
                    "depth_price": float(row["depth_price"]),
                    "depth_size": float(row["depth_size"]),
                    "pre_bid": pre_bid,
                    "pre_ask": pre_ask,
                    "pre_mid": _mid_or_nan(pre_bid, pre_ask),
                    "post_bid": post_bid,
                    "post_ask": post_ask,
                    "post_mid": _mid_or_nan(post_bid, post_ask),
                    "cluster_pre_bid": cluster_pre_bid,
                    "cluster_pre_ask": cluster_pre_ask,
                    "cluster_pre_mid": _mid_or_nan(cluster_pre_bid, cluster_pre_ask),
                    "book_valid": bool(pre_bid > 0 and pre_ask > 0 and pre_bid < pre_ask),
                    "book_invalid_reason": "" if (pre_bid > 0 and pre_ask > 0 and pre_bid < pre_ask) else ("empty_side" if pre_bid <= 0 or pre_ask <= 0 else "crossed"),
                    "add_count": add_count,
                    "modify_count": modify_count,
                    "cancel_count": cancel_count,
                    "add_volume": add_volume,
                    "modify_volume": modify_volume,
                    "cancel_volume": cancel_volume,
                    "levels_crossed": 0,
                    "is_sweep": False,
                    "sweep_levels": 0,
                }
            )
        else:
            event_group_id += 1
            group_id = event_group_id
            post_bid = pre_bid
            post_ask = pre_ask
            aggressor_code = int(row["aggressor"])
            aggressor_side = 1 if aggressor_code == 1 else (-1 if aggressor_code == 2 else 0)
            emitted.append(
                {
                    "event_ts_ns": int(row["source_ts_ns"]) if int(row["source_ts_ns"]) > 0 else int(row["recv_ts_ns"]),
                    "source_ts_ns": int(row["source_ts_ns"]),
                    "plant_ts_ns": int(row["plant_ts_ns"]),
                    "recv_ts_ns": int(row["recv_ts_ns"]),
                    "local_recv_idx": int(row["local_recv_idx"]),
                    "instrument": instrument,
                    "sequence_number": 0,
                    "exchange_order_id": str(row["exchange_order_id"]),
                    "event_order_key": f"{instrument}:trade:{int(row['recv_ts_ns'])}:{int(row['local_recv_idx'])}",
                    "event_group_id": group_id,
                    "event_group_quality": "trade_native",
                    "dbo_update_type": 0,
                    "dbo_transaction_type": 0,
                    "canonical_event_type": "TRADE",
                    "order_lifecycle_quality": "",
                    "trade_book_link_quality": "asof_book" if pre_bid > 0 and pre_ask > 0 else "unlinked",
                    "aggressor_side": aggressor_side,
                    "aggressor_side_quality": "native" if aggressor_side != 0 else "unknown",
                    "trade_price": float(row["trade_price"]),
                    "trade_size": float(row["trade_size"]),
                    "depth_price": math.nan,
                    "depth_size": 0.0,
                    "pre_bid": pre_bid,
                    "pre_ask": pre_ask,
                    "pre_mid": _mid_or_nan(pre_bid, pre_ask),
                    "post_bid": post_bid,
                    "post_ask": post_ask,
                    "post_mid": _mid_or_nan(post_bid, post_ask),
                    "cluster_pre_bid": pre_bid,
                    "cluster_pre_ask": pre_ask,
                    "cluster_pre_mid": _mid_or_nan(pre_bid, pre_ask),
                    "book_valid": bool(pre_bid > 0 and pre_ask > 0 and pre_bid < pre_ask),
                    "book_invalid_reason": "" if (pre_bid > 0 and pre_ask > 0 and pre_bid < pre_ask) else ("empty_side" if pre_bid <= 0 or pre_ask <= 0 else "crossed"),
                    "add_count": 0,
                    "modify_count": 0,
                    "cancel_count": 0,
                    "add_volume": 0.0,
                    "modify_volume": 0.0,
                    "cancel_volume": 0.0,
                    "levels_crossed": 0,
                    "is_sweep": False,
                    "sweep_levels": 0,
                }
            )

    out = pd.DataFrame(emitted, columns=list(CANONICAL_V5_COLUMNS))
    return out.sort_values(["event_ts_ns", "local_recv_idx"], kind="mergesort").reset_index(drop=True)


def parse_rithmic_pb_stream_to_dataframes(
    input_path: str | Path,
    *,
    proto_dir: str | Path,
    proto_out_dir: str | Path,
    max_frames: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    generated_dir = ensure_proto_modules(proto_dir, proto_out_dir)
    modules = load_proto_modules(generated_dir)

    dbo_rows: list[dict[str, object]] = []
    trade_rows: list[dict[str, object]] = []
    unknown_rows: list[dict[str, object]] = []
    local_recv_idx = 0
    frame_count = 0

    for frame_bytes in iter_decompressed_zstd_frames(input_path):
        frame_count += 1
        start = frame_bytes.find(b"RMB0")
        if start < 0:
            if max_frames and frame_count >= max_frames:
                break
            continue
        for record in iter_rmb_records(frame_bytes[start:]):
            local_recv_idx += 1
            template_id = extract_template_id(record["payload"])
            class_name, message, fields = classify_payload(record["payload"], modules)
            if class_name == "depth_by_order" and message is not None:
                symbol = getattr(message, "symbol", "")
                source_ts_ns = int(getattr(message, "source_ssboe", 0) or 0) * 1_000_000_000 + int(getattr(message, "source_usecs", 0) or 0) * 1_000 + int(getattr(message, "source_nsecs", 0) or 0)
                plant_ts_ns = int(getattr(message, "ssboe", 0) or 0) * 1_000_000_000 + int(getattr(message, "usecs", 0) or 0) * 1_000
                update_types = coerce_to_list(getattr(message, "update_type", []))
                transaction_types = coerce_to_list(getattr(message, "transaction_type", []))
                depth_prices = coerce_to_list(getattr(message, "depth_price", []))
                depth_sizes = coerce_to_list(getattr(message, "depth_size", []))
                priorities = coerce_to_list(getattr(message, "depth_order_priority", []))
                order_ids = coerce_to_list(getattr(message, "exchange_order_id", []))
                max_len = max(len(update_types), len(transaction_types), len(depth_prices), len(depth_sizes), len(priorities), len(order_ids))
                for idx in range(max_len):
                    dbo_rows.append(
                        {
                            "instrument": symbol,
                            "local_recv_idx": local_recv_idx * 1000 + idx,
                            "source_ts_ns": source_ts_ns,
                            "plant_ts_ns": plant_ts_ns,
                            "recv_ts_ns": int(record["capture_ts_ns"]),
                            "sequence_number": int(getattr(message, "sequence_number", 0) or 0),
                            "exchange_order_id": str(order_ids[idx]) if idx < len(order_ids) else "",
                            "update_type": int(update_types[idx]) if idx < len(update_types) else 0,
                            "transaction_type": int(transaction_types[idx]) if idx < len(transaction_types) else 0,
                            "depth_price": float(depth_prices[idx]) if idx < len(depth_prices) else 0.0,
                            "depth_size": float(depth_sizes[idx]) if idx < len(depth_sizes) else 0.0,
                            "depth_order_priority": int(priorities[idx]) if idx < len(priorities) else 0,
                            "template_id": template_id,
                        }
                    )
            elif class_name == "last_trade" and message is not None:
                symbol = getattr(message, "symbol", "")
                source_ts_ns = int(getattr(message, "source_ssboe", 0) or 0) * 1_000_000_000 + int(getattr(message, "source_usecs", 0) or 0) * 1_000 + int(getattr(message, "source_nsecs", 0) or 0)
                plant_ts_ns = int(getattr(message, "ssboe", 0) or 0) * 1_000_000_000 + int(getattr(message, "usecs", 0) or 0) * 1_000
                trade_rows.append(
                    {
                        "instrument": symbol,
                        "local_recv_idx": local_recv_idx,
                        "source_ts_ns": source_ts_ns,
                        "plant_ts_ns": plant_ts_ns,
                        "recv_ts_ns": int(record["capture_ts_ns"]),
                        "trade_price": float(getattr(message, "trade_price", 0.0) or 0.0),
                        "trade_size": float(getattr(message, "trade_size", 0) or 0),
                        "aggressor": int(getattr(message, "aggressor", 0) or 0),
                        "exchange_order_id": str(getattr(message, "exchange_order_id", "") or ""),
                        "aggressor_exchange_order_id": str(getattr(message, "aggressor_exchange_order_id", "") or ""),
                        "template_id": template_id,
                    }
                )
            elif class_name == "unknown":
                unknown_rows.append(
                    {
                        "local_recv_idx": local_recv_idx,
                        "recv_ts_ns": int(record["capture_ts_ns"]),
                        "template_id": template_id,
                        "message_class": class_name,
                        "payload_len": int(record["payload_len"]),
                    }
                )
        if max_frames and frame_count >= max_frames:
            break

    return pd.DataFrame(dbo_rows), pd.DataFrame(trade_rows), pd.DataFrame(unknown_rows)
