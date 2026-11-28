"""Stage 2 of the stacked Context ML model (SCRUM-988)."""
from types import SimpleNamespace

import pandas as pd
import pytest

from domain.context_ml_recommendation import ml_context_recommender as context
from domain.context_ml_recommendation import shot_context


class _FakeModel:
    """Spot-ups lose 20% late and down three; cuts are unchanged."""

    def play_type_effects(self, period, clock, margin):
        late = period == 4 and clock <= 60 and margin < 0
        return pd.DataFrame([
            {"PLAY_TYPE": "Spotup", "CONTEXT_MULT": 0.8 if late else 1.0, "THREE_MULT": 0.9 if late else 1.0, "THREE_SHARE": 0.8},
            {"PLAY_TYPE": "Cut", "CONTEXT_MULT": 1.0, "THREE_MULT": float("nan"), "THREE_SHARE": 0.0},
        ])

    def shot_options(self, period, clock, margin):
        return {"Spotup": [{"shot_type": "Jump Shot", "points": 3, "share": 0.8,
                            "make_prob": 0.35, "expected_points": 1.05, "change_vs_usual": 0.0}]}


@pytest.fixture
def matchup(monkeypatch):
    common = {"SEASON": "2024-25", "POSS": 200, "POSS_PCT": 0.2, "RELIABILITY_WEIGHT": 1.0,
              "TOV_POSS_PCT": 0.1, "FGM": 70, "FGA": 160}
    team = pd.DataFrame([
        {**common, "SIDE": "offense", "TEAM_ABBREVIATION": "TOR", "PLAY_TYPE": "Spotup", "PPP": 1.10, "EFG_PCT": 0.55},
        {**common, "SIDE": "offense", "TEAM_ABBREVIATION": "TOR", "PLAY_TYPE": "Cut", "PPP": 1.00, "EFG_PCT": 0.44},
        {**common, "SIDE": "defense", "TEAM_ABBREVIATION": "BOS", "PLAY_TYPE": "Spotup", "PPP": 1.10, "EFG_PCT": 0.5},
        {**common, "SIDE": "defense", "TEAM_ABBREVIATION": "BOS", "PLAY_TYPE": "Cut", "PPP": 1.00, "EFG_PCT": 0.5},
    ])
    league = pd.DataFrame([{"SEASON": "2024-25", "PLAY_TYPE": p, "SIDE": s, "PPP": 1.0}
                           for p in ["Spotup", "Cut"] for s in ["offense", "defense"]])
    predictions = pd.DataFrame([
        {"SEASON": "2024-25", "TEAM_ABBREVIATION": "TOR", "PLAY_TYPE": "Spotup", "PPP_ML": 1.10},
        {"SEASON": "2024-25", "TEAM_ABBREVIATION": "TOR", "PLAY_TYPE": "Cut", "PPP_ML": 1.00},
    ])
    monkeypatch.setattr(context, "_rec", SimpleNamespace(team_df=team, league_df=league, raw_df=pd.DataFrame()))
    monkeypatch.setattr(context, "_get_ml_pred_df", lambda: predictions)
    monkeypatch.setattr(shot_context, "load_shot_context_model", lambda: _FakeModel())


def test_stage_two_multiplies_the_stage_one_prediction(matchup):
    ranked = context.rank_ml_with_context("2024-25", "TOR", "BOS", margin=-3, period=4, time_remaining_period_sec=30, k=2)
    rows = ranked.set_index("PLAY_TYPE")
    assert rows.loc["Spotup", "PPP_CONTEXT"] == pytest.approx(rows.loc["Spotup", "PPP_ML_BLEND"] * 0.8)
    assert rows.loc["Cut", "PPP_CONTEXT"] == pytest.approx(rows.loc["Cut", "PPP_ML_BLEND"])
    assert ranked["PLAY_TYPE"].tolist() == ["Cut", "Spotup"]
    assert rows.loc["Spotup", "SHOT_OPTIONS"][0]["expected_points"] == 1.05
    assert rows.loc["Cut", "SHOT_OPTIONS"] == []


def test_the_ranking_changes_with_the_situation(matchup):
    neutral = context.rank_ml_with_context("2024-25", "TOR", "BOS", margin=0, period=2, time_remaining_period_sec=360, k=2)
    late = context.rank_ml_with_context("2024-25", "TOR", "BOS", margin=-3, period=4, time_remaining_period_sec=30, k=2)
    assert neutral["PLAY_TYPE"].iloc[0] == "Spotup"
    assert late["PLAY_TYPE"].iloc[0] == "Cut"


def test_need_a_three_ranks_by_made_threes(matchup):
    ranked = context.rank_ml_with_context(
        "2024-25", "TOR", "BOS", margin=-3, period=4, time_remaining_period_sec=30, k=2,
        context={"need": "need3", "needs": ["need3"]},
    )
    assert ranked["PLAY_TYPE"].iloc[0] == "Spotup"
    # 2 x (0.55 x 160 - 70) = 36 made threes on 200 possessions, times 0.9 for the situation.
    assert ranked.iloc[0]["THREES_PER_POSS"] == pytest.approx(36 / 200 * 0.9)
    assert ranked.iloc[0]["CONDITIONS_APPLIED"]


def test_unsupported_conditions_are_noted_but_do_not_move_the_ranking(matchup):
    plain = context.rank_ml_with_context("2024-25", "TOR", "BOS", margin=-3, period=4, time_remaining_period_sec=30, k=2)
    noted = context.rank_ml_with_context(
        "2024-25", "TOR", "BOS", margin=-3, period=4, time_remaining_period_sec=30, k=2,
        context={"need": "stop", "needs": ["stop"], "defense_style": "switch"},
    )
    assert noted["PPP_CONTEXT"].tolist() == pytest.approx(plain["PPP_CONTEXT"].tolist())
    assert "stop" in noted.iloc[0]["CONDITIONS_NOTED"]
    assert noted.iloc[0]["CONDITIONS_APPLIED"] == ""


def test_situation_label():
    assert context._situation_label(4, 30, -3) == "Q4 0:30, down 3"
    assert context._situation_label(5, 125, 0) == "OT 2:05, tied"


def test_context_ml_pools_several_seasons(monkeypatch):
    """SCRUM-987: ML predictions are pooled by each season's offensive possessions."""
    rows = []
    for season, poss, ml in [("2023-24", 100, 1.0), ("2024-25", 300, 1.2)]:
        common = {"SEASON": season, "POSS": poss, "PTS": poss, "FGM": poss // 2, "FGA": poss, "GP": 10,
                  "EFG_PCT": 0.5, "SCORE_POSS_PCT": 0.5, "TOV_POSS_PCT": 0.1, "SF_POSS_PCT": 0.1,
                  "FT_POSS_PCT": 0.1, "PLUSONE_POSS_PCT": 0.05, "SHRINK_K": 400.0, "PLAY_TYPE": "Cut", "TEAM_NAME": "x"}
        rows += [{**common, "SIDE": "offense", "TEAM_ABBREVIATION": "TOR"},
                 {**common, "SIDE": "defense", "TEAM_ABBREVIATION": "BOS"}]
    team = pd.DataFrame(rows)
    from domain.baseline_recommendation.baseline_recommender import add_team_reliability_weights, build_league_averages
    team = add_team_reliability_weights(team)
    team["SHRINK_WEIGHT"] = team["POSS"] / (team["POSS"] + team["SHRINK_K"])
    predictions = pd.DataFrame([
        {"SEASON": "2023-24", "TEAM_ABBREVIATION": "TOR", "PLAY_TYPE": "Cut", "PPP_ML": 1.0},
        {"SEASON": "2024-25", "TEAM_ABBREVIATION": "TOR", "PLAY_TYPE": "Cut", "PPP_ML": 1.2},
    ])
    monkeypatch.setattr(context, "_rec", SimpleNamespace(team_df=team, league_df=build_league_averages(team), raw_df=pd.DataFrame()))
    monkeypatch.setattr(context, "_get_ml_pred_df", lambda: predictions)
    table = context.build_ml_matchup_table("2023-24,2024-25", "TOR", "BOS")
    assert table.iloc[0]["PPP_ML"] == pytest.approx((1.0 * 100 + 1.2 * 300) / 400)
    assert table.iloc[0]["POSS_OFF"] == 400


def test_stage2_keeps_the_dataset_versions_of_the_matchup_table():
    """The merge with the shot-model table must not drop the versions shown with the ranking."""
    import pandas as pd

    from domain.context_ml_recommendation.ml_context_recommender import apply_context_adjustments

    table = pd.DataFrame({"PLAY_TYPE": ["Spotup", "Cut"], "PPP_ML_BLEND": [1.05, 1.2], "PPP_BASELINE": [1.0, 1.1],
                          "PPP_LEAGUE_REF": [1.0, 1.15]})
    table.attrs["dataset_versions"] = {"synergy": "sha256:" + "a" * 64, "ml_predictions": "sha256:" + "b" * 64}
    out = apply_context_adjustments(table, margin=-2, period=4, time_remaining_period_sec=28)
    assert out.attrs["dataset_versions"] == table.attrs["dataset_versions"]
