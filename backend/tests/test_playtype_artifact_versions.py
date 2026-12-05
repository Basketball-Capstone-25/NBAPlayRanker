"""Derived play-type artifacts must describe the inputs they were built with."""

import json

import pandas as pd
import pytest

from domain.statistical_analysis import ml_stat_analysis as analysis
from infrastructure.model_management.ml_models import validate_prediction_provenance


def source_frame():
    frame = pd.DataFrame({"POSS": [100], "PPP": [1.0]})
    frame.attrs.update(dataset_version="sha256:" + "a" * 64, aggregation_version="synergy_regular_season_v2", season_phase="regular_season")
    return frame


def test_predictions_reject_old_source_and_old_aggregation():
    frame = source_frame()
    predictions = pd.DataFrame({"SOURCE_DATASET_VERSION": [frame.attrs["dataset_version"]],
                                "AGGREGATION_VERSION": ["synergy_regular_season_v2"], "SEASON_PHASE": ["regular_season"]})
    validate_prediction_provenance(predictions, frame)
    for column, wrong in [("SOURCE_DATASET_VERSION", "sha256:" + "b" * 64), ("AGGREGATION_VERSION", "v1"), ("SEASON_PHASE", "playoffs")]:
        with pytest.raises(ValueError, match="rebuild"):
            validate_prediction_provenance(predictions.assign(**{column: wrong}), frame)
    with pytest.raises(ValueError, match="rebuild"):
        validate_prediction_provenance(pd.DataFrame({"PPP_ML": [1.0]}), frame)


def test_analysis_cache_signature_tracks_values_and_aggregation():
    team = source_frame()
    league = source_frame()
    signature = analysis._analysis_signature(team, league)
    changed = team.assign(PPP=[1.1])
    assert analysis._analysis_signature(changed, league) != signature
    team.attrs["aggregation_version"] = "different"
    assert analysis._analysis_signature(team, league) != signature


def test_disk_analysis_cache_rejects_wrong_source_or_legacy_schema(tmp_path, monkeypatch):
    path = tmp_path / "cache.json"
    monkeypatch.setattr(analysis, "ANALYSIS_CACHE_PATH", path)
    analysis._write_disk_cache(5, 25, {"value": "current"}, "current-signature")
    assert analysis._read_disk_cache(5, 25, "current-signature") == {"value": "current"}
    assert analysis._read_disk_cache(5, 25, "different-signature") is None
    raw = json.loads(path.read_text())
    raw["schema_version"] = "ml_analysis_v2"
    path.write_text(json.dumps(raw))
    assert analysis._read_disk_cache(5, 25, "current-signature") is None


def test_packaged_default_survives_other_settings_and_rejects_a_changed_dataset(tmp_path, monkeypatch):
    cache = tmp_path / "ml_analysis_cache.json"
    monkeypatch.setattr(analysis, "ANALYSIS_CACHE_PATH", cache)
    analysis._write_disk_cache(5, 25, {"value": "default"}, "source-1")
    cache.rename(tmp_path / "ml_analysis_default.json")
    analysis._write_disk_cache(3, 50, {"value": "custom"}, "source-1")
    assert analysis._read_disk_cache(3, 50, "source-1") == {"value": "custom"}
    assert analysis._read_disk_cache(5, 25, "source-1") == {"value": "default"}
    assert analysis._read_disk_cache(5, 26, "source-1") is None
    assert analysis._read_disk_cache(4, 25, "source-1") is None
    assert analysis._read_disk_cache(5, 25, "source-2") is None
    cache.write_text("{")
    assert analysis._read_disk_cache(5, 25, "source-1") == {"value": "default"}


def test_feature_analysis_on_a_cache_miss_uses_current_rows_without_model_tuning(tmp_path, monkeypatch):
    from domain.baseline_recommendation import BaselineRecommender
    from infrastructure.model_management.ml_models import DATA_CSV_PATH

    tables = BaselineRecommender(str(DATA_CSV_PATH))
    monkeypatch.setattr(analysis, "_CACHE", None)
    monkeypatch.setattr(analysis, "ANALYSIS_CACHE_PATH", tmp_path / "cache.json")
    monkeypatch.setattr(analysis.GridSearchCV, "fit", lambda *a, **kw: pytest.fail("unexpected model tuning"))
    result = analysis.compute_ml_analysis(tables.team_df, tables.league_df, features_only=True)
    stricter = analysis.compute_ml_analysis(tables.team_df, tables.league_df, min_poss=200, features_only=True)
    assert stricter["dataset"]["rows_after_filters"] < result["dataset"]["rows_after_filters"]
    assert sum(result["eda"]["hist_poss"]["counts"]) == result["dataset"]["rows_after_filters"]
    assert result["feature_selection"]["rfe"]["selected"]
    assert "model_selection" not in result
    assert analysis._CACHE is None
    assert not analysis.ANALYSIS_CACHE_PATH.exists()


def test_api_only_binds_the_packaged_default_to_the_original_runtime_tables(tmp_path, monkeypatch):
    from infrastructure.model_management.ml_models import DATA_CSV_PATH

    cache = tmp_path / "ml_analysis_cache.json"
    monkeypatch.setattr(analysis, "ANALYSIS_CACHE_PATH", cache)
    monkeypatch.setattr(analysis, "_CACHE", None)
    tables, missing = analysis.load_api_analysis_tables(DATA_CSV_PATH)
    assert missing is None
    source = tables.raw_df.attrs["dataset_version"]
    payload = {"dataset": {"dataset_version": source, "aggregation_version": "synergy_regular_season_v2",
                           "season_phase": "regular_season", "min_poss_filter": 25},
               "model_selection": {"tuning": {}}, "eda": {}, "feature_selection": {}, "correlations": {},
               "target_feature_corr": []}
    # A different CPU was used for the build. The raw CSV and recipe still match.
    analysis._write_disk_cache(5, 25, payload, "different-build-frame-fingerprint")
    packaged = tmp_path / "ml_analysis_default.json"
    cache.rename(packaged)
    tables, default = analysis.load_api_analysis_tables(DATA_CSV_PATH)
    assert default is not None
    args = (tables.team_df, tables.league_df)
    assert analysis.compute_ml_analysis(*args, packaged_default=default) == payload

    class TrainingStarted(Exception):
        pass

    def fit(*args, **kwargs):
        raise TrainingStarted

    monkeypatch.setattr(analysis.GridSearchCV, "fit", fit)
    with pytest.raises(TrainingStarted):
        analysis.compute_ml_analysis(*args)  # An ordinary caller still needs the exact frame signature.
    for options in [{"min_poss": 26}, {"n_splits": 4}, {"force_refresh": True}]:
        with pytest.raises(TrainingStarted):
            analysis.compute_ml_analysis(*args, packaged_default=default, **options)
    changed = tables.team_df.copy()
    changed.loc[changed.index[0], "PPP"] += 1e-10
    with pytest.raises(TrainingStarted):
        analysis.compute_ml_analysis(changed, tables.league_df, packaged_default=default)

    valid = json.loads(packaged.read_text())
    for key, wrong in [("build_id", "old-code"), ("schema_version", "old-schema"), ("n_splits", 4), ("min_poss", 30)]:
        packaged.write_text(json.dumps({**valid, key: wrong}))
        assert analysis.load_api_analysis_tables(DATA_CSV_PATH)[1] is None
    for key in ("dataset_version", "aggregation_version", "season_phase"):
        invalid = {**payload, "dataset": {**payload["dataset"], key: "changed"}}
        packaged.write_text(json.dumps({**valid, "payload": invalid}))
        assert analysis.load_api_analysis_tables(DATA_CSV_PATH)[1] is None
