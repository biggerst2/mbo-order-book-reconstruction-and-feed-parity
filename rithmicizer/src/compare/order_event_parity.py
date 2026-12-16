from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import databento as db
import pandas as pd
from pandas import DatetimeTZDtype


ORDER_EVENT_FEATURES: tuple[str, ...] = (
    "add_count",
    "modify_count",
    "delete_count",
    "add_volume",
    "modify_volume",
    "delete_volume",
    "event_rate",
    "trade_count",
    "signed_volume",
    "delta",
    "cancel_to_add_ratio",
    "modify_to_add_ratio",
)


def _safe_corr(left: pd.Series, right: pd.Series) -> float:
    if left.empty or right.empty:
        return 0.0
    if left.nunique(dropna=False) <= 1 and right.nunique(dropna=False) <= 1:
        return 1.0 if left.equals(right) else 0.0
    corr = left.corr(right)
    if corr is None or math.isnan(corr):
        return 0.0
    return round(float(corr), 6)


def _coerce_datetime_utc(series: pd.Series) -> pd.Series:
    if isinstance(series.dtype, DatetimeTZDtype):
        return series.dt.tz_convert("UTC")
    return pd.to_datetime(series, utc=True)


def _side_to_signed(action: str, side: str) -> int:
    if action == "T":
        if side == "B":
            return 1
        if side == "A":
            return -1
    return 0


def load_databento_action_frame(
    input_path: str | Path,
    *,
    symbol: str | None = None,
    start_ts: str | None = None,
    end_ts: str | None = None,
) -> pd.DataFrame:
    path = Path(input_path)
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
    else:
        frame = _load_databento_action_frame_from_dbn(path, symbol=symbol, start_ts=start_ts, end_ts=end_ts)
        symbol = None

    if symbol and "symbol" in frame.columns:
        frame = frame[frame["symbol"] == symbol].copy()

    if frame.empty:
        return pd.DataFrame(columns=["ts_event", "action", "side", "size"])

    for col in ("ts_event", "ts_recv"):
        if col in frame.columns:
            frame[col] = _coerce_datetime_utc(frame[col])
    frame["action"] = frame["action"].astype(str)
    frame["side"] = frame["side"].astype(str)
    frame["size"] = pd.to_numeric(frame["size"], errors="coerce").fillna(0.0).astype("float64")

    if start_ts:
        start = pd.Timestamp(start_ts, tz="UTC")
        frame = frame[frame["ts_event"] >= start]
    if end_ts:
        end = pd.Timestamp(end_ts, tz="UTC")
        frame = frame[frame["ts_event"] < end]

    return frame.sort_values("ts_event", kind="mergesort").reset_index(drop=True)


def _load_databento_action_frame_from_dbn(
    input_path: Path,
    *,
    symbol: str | None,
    start_ts: str | None,
    end_ts: str | None,
) -> pd.DataFrame:
    store = db.DBNStore.from_file(str(input_path))
    start_ns = int(pd.Timestamp(start_ts, tz="UTC").value) if start_ts else None
    end_ns = int(pd.Timestamp(end_ts, tz="UTC").value) if end_ts else None
    instrument_ids = _resolve_symbol_instrument_ids(store, symbol)

    rows: list[dict[str, object]] = []

    def callback(record) -> None:
        instrument_id = int(getattr(record, "instrument_id", 0) or 0)
        if instrument_ids is not None and instrument_id not in instrument_ids:
            return
        ts_event_ns = int(getattr(record, "ts_event", 0) or 0)
        if start_ns is not None and ts_event_ns < start_ns:
            return
        if end_ns is not None and ts_event_ns >= end_ns:
            return
        action = str(getattr(record, "action", ""))
        if action not in {"A", "M", "C", "T", "F"}:
            return
        rows.append(
            {
                "ts_event": pd.Timestamp(ts_event_ns, tz="UTC", unit="ns"),
                "action": action,
                "side": str(getattr(record, "side", "N")),
                "size": float(getattr(record, "size", 0.0) or 0.0),
            }
        )

    store.replay(callback)
    return pd.DataFrame(rows, columns=["ts_event", "action", "side", "size"])


def _resolve_symbol_instrument_ids(store: db.DBNStore, symbol: str | None) -> set[int] | None:
    if not symbol:
        return None
    mappings = getattr(store, "symbology", {}).get("mappings", {})
    if symbol not in mappings:
        return None
    instrument_ids: set[int] = set()
    for mapping in mappings[symbol]:
        raw_symbol = str(mapping.get("symbol", "")).strip()
        if raw_symbol.isdigit():
            instrument_ids.add(int(raw_symbol))
    return instrument_ids or None


def load_rithmic_shadow_frames(
    mbo_path: str | Path,
    trades_path: str | Path | None = None,
    *,
    start_ts: str | None = None,
    end_ts: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    mbo = pd.read_parquet(mbo_path)
    trades = pd.read_parquet(trades_path) if trades_path else pd.DataFrame(columns=["exch_ts", "price", "size", "aggressor"])

    for frame in (mbo, trades):
        if frame.empty or "exch_ts" not in frame.columns:
            continue
        frame["exch_ts"] = pd.to_datetime(frame["exch_ts"], unit="s", utc=True)

    if start_ts:
        start = pd.Timestamp(start_ts, tz="UTC")
        mbo = mbo[mbo["exch_ts"] >= start]
        trades = trades[trades["exch_ts"] >= start]
    if end_ts:
        end = pd.Timestamp(end_ts, tz="UTC")
        mbo = mbo[mbo["exch_ts"] < end]
        trades = trades[trades["exch_ts"] < end]

    return mbo.reset_index(drop=True), trades.reset_index(drop=True)


def build_databento_bucket_features(frame: pd.DataFrame, *, bucket_ms: int, lag_ms: int = 0) -> pd.DataFrame:
    if frame.empty:
        return _empty_bucket_frame()

    df = frame.copy()
    df["timestamp"] = _coerce_datetime_utc(df["ts_event"]) + pd.to_timedelta(lag_ms, unit="ms")
    df["action"] = df["action"].astype(str)
    df["side"] = df["side"].astype(str)
    df["size"] = pd.to_numeric(df["size"], errors="coerce").fillna(0.0)

    df["bucket_ns"] = _bucket_ns(df["timestamp"], bucket_ms)

    event_df = df[df["action"].isin(["A", "M", "C"])].copy()
    trade_df = df[df["action"] == "T"].copy()
    trade_df["signed_volume"] = trade_df["size"] * trade_df.apply(lambda row: _side_to_signed("T", row["side"]), axis=1)

    events = (
        event_df.groupby("bucket_ns", as_index=False)
        .agg(
            add_count=("action", lambda s: int((s == "A").sum())),
            modify_count=("action", lambda s: int((s == "M").sum())),
            delete_count=("action", lambda s: int((s == "C").sum())),
            add_volume=("size", lambda s: float(event_df.loc[s.index, "size"][event_df.loc[s.index, "action"] == "A"].sum())),
            modify_volume=("size", lambda s: float(event_df.loc[s.index, "size"][event_df.loc[s.index, "action"] == "M"].sum())),
            delete_volume=("size", lambda s: float(event_df.loc[s.index, "size"][event_df.loc[s.index, "action"] == "C"].sum())),
        )
    )

    trades = (
        trade_df.groupby("bucket_ns", as_index=False)
        .agg(
            trade_count=("size", "size"),
            signed_volume=("signed_volume", "sum"),
        )
    )

    return _finalize_bucket_features(events, trades)


def build_rithmic_shadow_bucket_features(
    mbo_frame: pd.DataFrame,
    trades_frame: pd.DataFrame,
    *,
    bucket_ms: int,
) -> pd.DataFrame:
    if mbo_frame.empty and trades_frame.empty:
        return _empty_bucket_frame()

    mbo = mbo_frame.copy()
    if not mbo.empty:
        mbo["timestamp"] = _coerce_datetime_utc(mbo["exch_ts"])
        mbo["update_type"] = pd.to_numeric(mbo["update_type"], errors="coerce").fillna(0).astype("int64")
        mbo["size"] = pd.to_numeric(mbo["size"], errors="coerce").fillna(0.0).astype("float64")
        mbo["bucket_ns"] = _bucket_ns(mbo["timestamp"], bucket_ms)
        events = (
            mbo.groupby("bucket_ns", as_index=False)
            .agg(
                add_count=("update_type", lambda s: int((s == 1).sum())),
                modify_count=("update_type", lambda s: int((s == 2).sum())),
                delete_count=("update_type", lambda s: int((s == 3).sum())),
                add_volume=("size", lambda s: float(mbo.loc[s.index, "size"][mbo.loc[s.index, "update_type"] == 1].sum())),
                modify_volume=("size", lambda s: float(mbo.loc[s.index, "size"][mbo.loc[s.index, "update_type"] == 2].sum())),
                delete_volume=("size", lambda s: float(mbo.loc[s.index, "size"][mbo.loc[s.index, "update_type"] == 3].sum())),
            )
        )
    else:
        events = pd.DataFrame(columns=["bucket_ns", "add_count", "modify_count", "delete_count", "add_volume", "modify_volume", "delete_volume"])

    trades = trades_frame.copy()
    if not trades.empty:
        trades["timestamp"] = _coerce_datetime_utc(trades["exch_ts"])
        trades["size"] = pd.to_numeric(trades["size"], errors="coerce").fillna(0.0).astype("float64")
        trades["price"] = pd.to_numeric(trades["price"], errors="coerce").fillna(0.0).astype("float64")
        trades["aggressor"] = pd.to_numeric(trades["aggressor"], errors="coerce").fillna(0).astype("int64")
        trades = trades[(trades["price"] > 0) & (trades["size"] > 0)].copy()
        trades["signed_volume"] = trades["size"] * trades["aggressor"].map({1: 1, 2: -1}).fillna(0)
        trades["bucket_ns"] = _bucket_ns(trades["timestamp"], bucket_ms)
        trade_features = (
            trades.groupby("bucket_ns", as_index=False)
            .agg(
                trade_count=("size", "size"),
                signed_volume=("signed_volume", "sum"),
            )
        )
    else:
        trade_features = pd.DataFrame(columns=["bucket_ns", "trade_count", "signed_volume"])

    return _finalize_bucket_features(events, trade_features)


def build_rithmic_canonical_v5_bucket_features(frame: pd.DataFrame, *, bucket_ms: int) -> pd.DataFrame:
    if frame.empty:
        return _empty_bucket_frame()

    df = frame.copy()
    df["timestamp"] = pd.to_datetime(pd.to_numeric(df["event_ts_ns"], errors="coerce").fillna(0).astype("int64"), utc=True, unit="ns")
    df["bucket_ns"] = _bucket_ns(df["timestamp"], bucket_ms)
    df["canonical_event_type"] = df["canonical_event_type"].astype(str)
    df["depth_size"] = pd.to_numeric(df["depth_size"], errors="coerce").fillna(0.0).astype("float64")
    df["trade_size"] = pd.to_numeric(df["trade_size"], errors="coerce").fillna(0.0).astype("float64")
    df["aggressor_side"] = pd.to_numeric(df["aggressor_side"], errors="coerce").fillna(0).astype("int64")

    events = (
        df.groupby("bucket_ns", as_index=False)
        .agg(
            add_count=("canonical_event_type", lambda s: int((s == "ADD").sum())),
            modify_count=("canonical_event_type", lambda s: int((s == "MODIFY").sum())),
            delete_count=("canonical_event_type", lambda s: int((s == "DELETE").sum())),
            add_volume=("depth_size", lambda s: float(df.loc[s.index, "depth_size"][df.loc[s.index, "canonical_event_type"] == "ADD"].sum())),
            modify_volume=("depth_size", lambda s: float(df.loc[s.index, "depth_size"][df.loc[s.index, "canonical_event_type"] == "MODIFY"].sum())),
            delete_volume=("depth_size", lambda s: float(df.loc[s.index, "depth_size"][df.loc[s.index, "canonical_event_type"] == "DELETE"].sum())),
        )
    )
    trades = df[df["canonical_event_type"] == "TRADE"].copy()
    if not trades.empty:
        trades["signed_volume"] = trades["trade_size"] * trades["aggressor_side"]
        trade_features = (
            trades.groupby("bucket_ns", as_index=False)
            .agg(
                trade_count=("trade_size", "size"),
                signed_volume=("signed_volume", "sum"),
            )
        )
    else:
        trade_features = pd.DataFrame(columns=["bucket_ns", "trade_count", "signed_volume"])
    return _finalize_bucket_features(events, trade_features)


def compare_bucket_features(left: pd.DataFrame, right: pd.DataFrame, *, bucket_ms: int) -> dict[str, float]:
    merged = left.merge(right, on="timestamp", how="outer", suffixes=("_left", "_right")).sort_values("timestamp").fillna(0.0)
    metrics: dict[str, float] = {"bucket_ms": bucket_ms, "rows_compared": int(len(merged))}
    for feature in ORDER_EVENT_FEATURES:
        metrics[f"{feature}_corr"] = _safe_corr(merged[f"{feature}_left"], merged[f"{feature}_right"])
    return metrics


def _bucket_ns(timestamp: pd.Series, bucket_ms: int) -> pd.Series:
    bucket_ns = bucket_ms * 1_000_000
    ns = timestamp.astype("int64")
    return (ns // bucket_ns) * bucket_ns


def _finalize_bucket_features(events: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    merged = events.merge(trades, on="bucket_ns", how="outer").fillna(0.0).sort_values("bucket_ns").reset_index(drop=True)
    if merged.empty:
        return _empty_bucket_frame()
    merged["event_rate"] = merged["add_count"] + merged["modify_count"] + merged["delete_count"]
    merged["delta"] = merged["signed_volume"]
    merged["cancel_to_add_ratio"] = merged["delete_count"] / merged["add_count"].replace(0, math.nan)
    merged["modify_to_add_ratio"] = merged["modify_count"] / merged["add_count"].replace(0, math.nan)
    merged[["cancel_to_add_ratio", "modify_to_add_ratio"]] = merged[
        ["cancel_to_add_ratio", "modify_to_add_ratio"]
    ].replace([math.inf, -math.inf], math.nan).fillna(0.0)
    merged["timestamp"] = pd.to_datetime(merged["bucket_ns"].astype("int64"), utc=True, unit="ns")
    return merged[["timestamp", *ORDER_EVENT_FEATURES]].reset_index(drop=True)


def _empty_bucket_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=["timestamp", *ORDER_EVENT_FEATURES])
