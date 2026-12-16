"""Multi-day parity pipeline: manifest → plan → build → audit.

Entry points:
  * ``load_manifest(path)`` — parse + validate a YAML manifest
  * ``plan_day(manifest, day, data_root)`` — compute all input/output paths
    for one day and classify each stage as ``build`` or ``skip``
  * ``run_day(plan, *, rebuild=False)`` — materialise the canonical/events/
    features for one day, skipping stages whose outputs already exist (unless
    ``rebuild=True``)
  * ``run_manifest(manifest, data_root, *, rebuild=False, only_days=None)`` —
    orchestrate over every day in the manifest
  * ``audit_manifest(manifest, data_root, output_dir, thresholds=None)`` —
    run ``scripts/14``-equivalent audit across all days via
    ``compare.fill_stream_parity``

The orchestrator imports library functions directly rather than shelling out
to the ``scripts/0{1,2,3,4}`` entrypoints — the scripts are thin CLI wrappers
over those same functions, so calling them here keeps the flow in-process and
testable.
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import pandas as pd
import yaml

from aggregation.mode_registry import build_mode_runner
from compare.fill_stream_parity import (
    DEFAULT_LIVE_READY_THRESHOLDS,
    build_parity_frame,
    compute_day_session_rows,
    format_parity_markdown,
    load_feature_frame,
    rollup_by_mode,
)
from compare.quote_alignment import load_sessions
from features.feature_runner import generate_feature_frame
from rithmicizer_io import (
    load_databento_mbo,
    load_rithmic_shadow,
    write_canonical_frame,
)


REQUIRED_DAY_FIELDS = ("date", "db_input", "db_symbol", "rith_trades", "rith_bbo")


@dataclass
class StagePlan:
    """Per-stage plan: inputs, outputs, and whether it needs to run."""

    name: str
    inputs: dict[str, Path]
    outputs: dict[str, Path]
    reason: str = ""

    @property
    def needs_build(self) -> bool:
        for p in self.outputs.values():
            if not p.exists():
                return True
        return False


@dataclass
class DayPlan:
    """Full plan for one manifest day."""

    date: str
    db_symbol: str
    start_ts: str
    end_ts: str
    canonical_db: StagePlan
    canonical_rith: StagePlan
    events_db: StagePlan
    events_rith: StagePlan
    features_db: StagePlan
    features_rith: StagePlan
    extra: dict[str, object] = field(default_factory=dict)

    def all_stages(self) -> list[StagePlan]:
        return [
            self.canonical_db,
            self.canonical_rith,
            self.events_db,
            self.events_rith,
            self.features_db,
            self.features_rith,
        ]


def load_manifest(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return validate_manifest(raw)


def _normalise_date(value: object) -> str:
    # YAML parses `2026-04-15` (unquoted) as datetime.date; keep strings as-is.
    if isinstance(value, _dt.date):
        return value.isoformat()
    if isinstance(value, str):
        return value
    raise TypeError(f"Unsupported date field type: {type(value).__name__}")


def validate_manifest(manifest: dict) -> dict:
    if "days" not in manifest or not manifest["days"]:
        raise ValueError("Manifest must contain a non-empty 'days' list")
    for key in ("sessions_config", "modes_config"):
        if key not in manifest:
            raise ValueError(f"Manifest missing required top-level key: {key}")
    for i, day in enumerate(manifest["days"]):
        for f in REQUIRED_DAY_FIELDS:
            if f not in day:
                raise ValueError(f"days[{i}] missing required field {f!r}")
        day["date"] = _normalise_date(day["date"])
    defaults = manifest.setdefault("defaults", {})
    defaults.setdefault("start_time_utc", "13:30:00")
    defaults.setdefault("end_time_utc", "20:00:00")
    defaults.setdefault("session_tag", "rth")
    defaults.setdefault("feature_timestamp_field", "ts_event_ns")
    defaults.setdefault("feature_bin_size", "1s")
    return manifest


def _day_tag(date: str, session_tag: str) -> str:
    # 2026-04-15 -> 20260415_rth
    return f"{date.replace('-', '')}_{session_tag}"


def _bracketed_ts(date: str, clock: str) -> str:
    return f"{date}T{clock}Z"


def plan_day(manifest: dict, day: dict, data_root: str | Path) -> DayPlan:
    defaults = manifest.get("defaults", {})
    data_root = Path(data_root)
    date = day["date"]
    session_tag = day.get("session_tag", defaults.get("session_tag", "rth"))
    tag = _day_tag(date, session_tag)
    start_clock = day.get("start_time_utc", defaults.get("start_time_utc"))
    end_clock = day.get("end_time_utc", defaults.get("end_time_utc"))
    start_ts = _bracketed_ts(date, start_clock)
    end_ts = _bracketed_ts(date, end_clock)

    canonical_db_out = data_root / "data" / "canonical" / f"db_{tag}_v3.parquet"
    canonical_rith_out = data_root / "data" / "canonical" / f"rith_{tag}.parquet"
    events_db_out = data_root / "data" / "mode_events" / f"db_{tag}_v3"
    events_rith_out = data_root / "data" / "mode_events" / f"rith_{tag}"
    features_db_out = data_root / "data" / "mode_features" / f"db_{tag}_v3"
    features_rith_out = data_root / "data" / "mode_features" / f"rith_{tag}"

    modes_cfg = _load_modes_config(data_root / manifest["modes_config"])
    mode_names = sorted(modes_cfg.keys())

    def _events_outputs(parent: Path) -> dict[str, Path]:
        return {mode: parent / f"{mode}.parquet" for mode in mode_names}

    canonical_db = StagePlan(
        name="canonical_db",
        inputs={"db_input": Path(day["db_input"])},
        outputs={"canonical_db": canonical_db_out},
    )
    canonical_rith = StagePlan(
        name="canonical_rith",
        inputs={
            "rith_trades": Path(day["rith_trades"]),
            "rith_bbo": Path(day["rith_bbo"]),
        },
        outputs={"canonical_rith": canonical_rith_out},
    )
    events_db = StagePlan(
        name="events_db",
        inputs={"canonical_db": canonical_db_out},
        outputs=_events_outputs(events_db_out),
    )
    events_rith = StagePlan(
        name="events_rith",
        inputs={"canonical_rith": canonical_rith_out},
        outputs=_events_outputs(events_rith_out),
    )
    features_db = StagePlan(
        name="features_db",
        inputs={mode: events_db_out / f"{mode}.parquet" for mode in mode_names},
        outputs={mode: features_db_out / f"{mode}.parquet" for mode in mode_names},
    )
    features_rith = StagePlan(
        name="features_rith",
        inputs={mode: events_rith_out / f"{mode}.parquet" for mode in mode_names},
        outputs={mode: features_rith_out / f"{mode}.parquet" for mode in mode_names},
    )

    return DayPlan(
        date=date,
        db_symbol=day["db_symbol"],
        start_ts=start_ts,
        end_ts=end_ts,
        canonical_db=canonical_db,
        canonical_rith=canonical_rith,
        events_db=events_db,
        events_rith=events_rith,
        features_db=features_db,
        features_rith=features_rith,
        extra={
            "tag": tag,
            "features_db_dir": features_db_out,
            "features_rith_dir": features_rith_out,
            "session_tag": session_tag,
        },
    )


def _load_modes_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)["modes"]


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _build_canonical_db(plan: StagePlan, db_symbol: str, start_ts: str, end_ts: str) -> None:
    dbn = plan.inputs["db_input"]
    out = plan.outputs["canonical_db"]
    _ensure_parent(out)
    frame = load_databento_mbo(dbn, symbol=db_symbol, start_ts=start_ts, end_ts=end_ts)
    write_canonical_frame(frame, out)


def _build_canonical_rith(plan: StagePlan, start_ts: str, end_ts: str) -> None:
    trades = plan.inputs["rith_trades"]
    bbo = plan.inputs["rith_bbo"]
    out = plan.outputs["canonical_rith"]
    _ensure_parent(out)
    frame = load_rithmic_shadow(
        trades_path=trades,
        bbo_path=bbo,
        start_ts=start_ts,
        end_ts=end_ts,
    )
    write_canonical_frame(frame, out)


def _build_mode_events(plan: StagePlan, manifest: dict, data_root: Path) -> None:
    source_key = next(iter(plan.inputs))
    source_path = plan.inputs[source_key]
    events = pd.read_parquet(source_path)
    modes_cfg = _load_modes_config(data_root / manifest["modes_config"])
    for mode, config in modes_cfg.items():
        out_path = plan.outputs[mode]
        _ensure_parent(out_path)
        runner = build_mode_runner(config)
        frame = runner(events, timestamp_field="ts_event_ns")
        frame.to_parquet(out_path, index=False)


def _build_mode_features(plan: StagePlan, manifest: dict) -> None:
    defaults = manifest.get("defaults", {})
    ts_field = defaults.get("feature_timestamp_field", "ts_event_ns")
    bin_size = defaults.get("feature_bin_size", "1s")
    for mode, in_path in plan.inputs.items():
        out_path = plan.outputs[mode]
        _ensure_parent(out_path)
        events = pd.read_parquet(in_path)
        features = generate_feature_frame(
            events, timestamp_field=ts_field, bin_size=bin_size
        )
        features.to_parquet(out_path, index=False)


def run_day(
    plan: DayPlan,
    manifest: dict,
    data_root: str | Path,
    *,
    rebuild: bool = False,
    verbose: bool = True,
) -> list[str]:
    """Materialise whatever stages are missing for this day.

    Returns a list of status lines (``'stage: built'`` / ``'stage: skipped'``).
    Stages are run in topological order, so downstream stages always see fresh
    upstream outputs if ``rebuild=True``.
    """
    data_root = Path(data_root)
    status: list[str] = []

    stages: list[tuple[StagePlan, callable]] = [
        (plan.canonical_db, lambda: _build_canonical_db(plan.canonical_db, plan.db_symbol, plan.start_ts, plan.end_ts)),
        (plan.canonical_rith, lambda: _build_canonical_rith(plan.canonical_rith, plan.start_ts, plan.end_ts)),
        (plan.events_db, lambda: _build_mode_events(plan.events_db, manifest, data_root)),
        (plan.events_rith, lambda: _build_mode_events(plan.events_rith, manifest, data_root)),
        (plan.features_db, lambda: _build_mode_features(plan.features_db, manifest)),
        (plan.features_rith, lambda: _build_mode_features(plan.features_rith, manifest)),
    ]

    for stage, action in stages:
        if rebuild or stage.needs_build:
            if verbose:
                print(f"[{plan.date}] building {stage.name}...")
            action()
            status.append(f"{stage.name}: built")
        else:
            status.append(f"{stage.name}: skipped")
    return status


def run_manifest(
    manifest: dict,
    data_root: str | Path,
    *,
    rebuild: bool = False,
    only_days: Iterable[str] | None = None,
    verbose: bool = True,
) -> dict[str, list[str]]:
    """Orchestrate over every day in the manifest."""
    data_root = Path(data_root)
    only = set(only_days) if only_days else None
    statuses: dict[str, list[str]] = {}
    for day_cfg in manifest["days"]:
        if only and day_cfg["date"] not in only:
            continue
        plan = plan_day(manifest, day_cfg, data_root)
        statuses[plan.date] = run_day(
            plan, manifest, data_root, rebuild=rebuild, verbose=verbose
        )
    return statuses


def audit_manifest(
    manifest: dict,
    data_root: str | Path,
    output_dir: str | Path,
    *,
    thresholds: dict[str, float] | None = None,
    only_days: Iterable[str] | None = None,
) -> dict[str, Path]:
    """Produce the consolidated parity audit across every feature-ready day.

    Returns a dict of output paths for the CSV/markdown/thresholds artefacts.
    """
    data_root = Path(data_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sessions = load_sessions(data_root / manifest["sessions_config"])
    if "rth" not in sessions:
        sessions = {"rth": ("09:30:00", "16:00:00"), **sessions}

    modes_cfg = _load_modes_config(data_root / manifest["modes_config"])
    mode_names = sorted(modes_cfg.keys())

    all_rows: list[dict[str, object]] = []
    only = set(only_days) if only_days else None
    for day_cfg in manifest["days"]:
        if only and day_cfg["date"] not in only:
            continue
        plan = plan_day(manifest, day_cfg, data_root)
        db_dir = plan.extra["features_db_dir"]
        rith_dir = plan.extra["features_rith_dir"]
        for mode in mode_names:
            db_path = db_dir / f"{mode}.parquet"
            rith_path = rith_dir / f"{mode}.parquet"
            if not db_path.exists() or not rith_path.exists():
                continue
            db_features = load_feature_frame(db_path)
            rith_features = load_feature_frame(rith_path)
            all_rows.extend(
                compute_day_session_rows(
                    db_features=db_features,
                    rith_features=rith_features,
                    date_label=plan.date,
                    sessions=sessions,
                    mode=mode,
                )
            )

    thresholds_used = dict(DEFAULT_LIVE_READY_THRESHOLDS)
    if thresholds:
        thresholds_used.update(thresholds)

    parity_df = build_parity_frame(all_rows, thresholds=thresholds_used)
    rollup_df = rollup_by_mode(parity_df, session="rth") if not parity_df.empty else pd.DataFrame()

    parity_csv = output_dir / "fill_stream_parity_by_day_session.csv"
    rollup_csv = output_dir / "fill_stream_parity_rollup.csv"
    md_path = output_dir / "fill_stream_parity.md"
    thresholds_path = output_dir / "fill_stream_parity_thresholds.json"

    parity_df.to_csv(parity_csv, index=False)
    rollup_df.to_csv(rollup_csv, index=False)
    md_path.write_text(
        format_parity_markdown(parity_df, rollup_df, thresholds=thresholds_used),
        encoding="utf-8",
    )
    thresholds_path.write_text(json.dumps(thresholds_used, indent=2), encoding="utf-8")

    return {
        "parity_csv": parity_csv,
        "rollup_csv": rollup_csv,
        "markdown": md_path,
        "thresholds": thresholds_path,
    }
