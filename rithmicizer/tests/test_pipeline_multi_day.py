from pathlib import Path

import pytest
import yaml

from pipeline.multi_day import (
    load_manifest,
    plan_day,
    validate_manifest,
)


BASE_MANIFEST = {
    "sessions_config": "config/sessions.yaml",
    "modes_config": "config/modes.yaml",
    "defaults": {"start_time_utc": "13:30:00", "end_time_utc": "20:00:00"},
    "days": [
        {
            "date": "2026-04-15",
            "db_input": "D:/dbn/2026-04-15.dbn.zst",
            "db_symbol": "NQM6",
            "rith_trades": "D:/rith/trades_20260415.parquet",
            "rith_bbo": "D:/rith/bbo_20260415.parquet",
        }
    ],
}


@pytest.fixture()
def repo_root(tmp_path: Path) -> Path:
    # Copy only the minimal bits needed to resolve modes_config / sessions_config.
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "modes.yaml").write_text(
        yaml.safe_dump({"modes": {"raw": {"type": "raw"}, "mb1": {"type": "microburst", "window_ms": 1, "same_side": True, "same_price": True}}}),
        encoding="utf-8",
    )
    (tmp_path / "config" / "sessions.yaml").write_text(
        yaml.safe_dump({"sessions": {"rth": {"start": "09:30:00", "end": "16:00:00"}}}),
        encoding="utf-8",
    )
    return tmp_path


def test_validate_manifest_rejects_empty_days():
    manifest = {"sessions_config": "x", "modes_config": "y", "days": []}
    with pytest.raises(ValueError, match="non-empty 'days'"):
        validate_manifest(manifest)


def test_validate_manifest_rejects_missing_required_field():
    manifest = {
        "sessions_config": "x",
        "modes_config": "y",
        "days": [{"date": "2026-04-15"}],
    }
    with pytest.raises(ValueError, match="db_input"):
        validate_manifest(manifest)


def test_validate_manifest_fills_defaults_for_session_and_feature_fields():
    manifest = validate_manifest({**BASE_MANIFEST})
    assert manifest["defaults"]["session_tag"] == "rth"
    assert manifest["defaults"]["feature_timestamp_field"] == "ts_event_ns"
    assert manifest["defaults"]["feature_bin_size"] == "1s"


def test_load_manifest_reads_yaml_file(tmp_path: Path):
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump(BASE_MANIFEST), encoding="utf-8")
    manifest = load_manifest(path)
    assert manifest["days"][0]["date"] == "2026-04-15"


def test_load_manifest_normalises_unquoted_yaml_dates(tmp_path: Path):
    # When a YAML manifest has `date: 2026-04-15` (no quotes), PyYAML parses
    # that as datetime.date. The validator must coerce back to a string so
    # downstream filters (e.g. --only-day 2026-04-15) match.
    raw_yaml = (
        "sessions_config: config/sessions.yaml\n"
        "modes_config: config/modes.yaml\n"
        "days:\n"
        "  - date: 2026-04-15\n"
        "    db_input: foo.dbn.zst\n"
        "    db_symbol: NQM6\n"
        "    rith_trades: t.parquet\n"
        "    rith_bbo: b.parquet\n"
    )
    path = tmp_path / "m.yaml"
    path.write_text(raw_yaml, encoding="utf-8")
    manifest = load_manifest(path)
    assert isinstance(manifest["days"][0]["date"], str)
    assert manifest["days"][0]["date"] == "2026-04-15"


def test_plan_day_routes_outputs_into_v3_tree(repo_root: Path):
    manifest = validate_manifest({**BASE_MANIFEST})
    plan = plan_day(manifest, manifest["days"][0], data_root=repo_root)
    assert plan.date == "2026-04-15"
    assert plan.db_symbol == "NQM6"
    assert plan.start_ts == "2026-04-15T13:30:00Z"
    assert plan.end_ts == "2026-04-15T20:00:00Z"

    canonical_db_out = plan.canonical_db.outputs["canonical_db"]
    assert canonical_db_out.name == "db_20260415_rth_v3.parquet"
    assert canonical_db_out.parent.parts[-2:] == ("data", "canonical")

    events_db_outs = plan.events_db.outputs
    assert set(events_db_outs.keys()) == {"raw", "mb1"}
    raw_path = events_db_outs["raw"]
    assert raw_path.name == "raw.parquet"
    assert raw_path.parent.name == "db_20260415_rth_v3"

    # Rithmic side uses non-v2 tag (no code fix was needed there).
    assert plan.canonical_rith.outputs["canonical_rith"].name == "rith_20260415_rth.parquet"
    assert plan.events_rith.outputs["raw"].parent.name == "rith_20260415_rth"


def test_plan_day_stage_needs_build_when_any_output_missing(repo_root: Path, tmp_path: Path):
    manifest = validate_manifest({**BASE_MANIFEST})
    plan = plan_day(manifest, manifest["days"][0], data_root=repo_root)
    # Neither output exists yet → stage should need build.
    assert plan.canonical_db.needs_build
    # Create the output; stage should flip to not-needing build.
    out = plan.canonical_db.outputs["canonical_db"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"")
    assert not plan.canonical_db.needs_build

    # Multi-output stage (events_db): needs build if ANY output missing.
    events = plan.events_db
    assert events.needs_build
    for o in events.outputs.values():
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_bytes(b"")
    assert not events.needs_build
