import pandas as pd

from compare.feature_source_matrix import build_feature_source_matrix


def test_build_feature_source_matrix_captures_current_strategy_architecture():
    frame = build_feature_source_matrix()

    assert list(frame.columns) == [
        "feature",
        "strategy",
        "historical_source",
        "live_source",
        "needs_rithmic_dbo",
        "needs_databento_mbp1",
        "status",
    ]

    key = frame.set_index(["strategy", "feature"])

    yupfix_es = key.loc[("YUPFIX V3", "effective_spread")]
    assert yupfix_es["historical_source"] == "Databento TBBO"
    assert yupfix_es["live_source"] == "Databento live TBBO"
    assert bool(yupfix_es["needs_rithmic_dbo"]) is False
    assert bool(yupfix_es["needs_databento_mbp1"]) is True
    assert yupfix_es["status"] == "solved"

    mbo_cancel = key.loc[("MBO Direction V3", "cancel_rate")]
    assert mbo_cancel["historical_source"] == "Databento MBO"
    assert mbo_cancel["live_source"] == "Rithmic DBO"
    assert bool(mbo_cancel["needs_rithmic_dbo"]) is True
    assert mbo_cancel["status"] == "needs parity audit"

    es_reclaim = key.loc[("ES Sweep", "reclaim_path")]
    assert es_reclaim["historical_source"] == "Databento MBO + TBBO"
    assert es_reclaim["live_source"] == "Rithmic DBO + Databento live TBBO"
    assert bool(es_reclaim["needs_rithmic_dbo"]) is True
    assert bool(es_reclaim["needs_databento_mbp1"]) is True
    assert es_reclaim["status"] == "needs sweep parity"


def test_build_feature_source_matrix_has_no_duplicate_strategy_feature_rows():
    frame = build_feature_source_matrix()

    duplicates = frame.duplicated(subset=["strategy", "feature"])

    assert not duplicates.any()
    assert len(frame) >= 12
