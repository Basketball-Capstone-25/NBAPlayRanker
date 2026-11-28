import numpy as np
import pandas as pd
import pytest

from domain.baseline_recommendation.season_pooling import (
    parse_seasons,
    pool_seasons,
    pooled_label,
)

RATES = {"SCORE_POSS_PCT": 0.5, "TOV_POSS_PCT": 0.1, "SF_POSS_PCT": 0.1, "FT_POSS_PCT": 0.1, "PLUSONE_POSS_PCT": 0.05}


def _row(season, team, poss, pts, side="offense", play="Isolation", score=0.5):
    return {"SEASON": season, "TEAM_ABBREVIATION": team, "TEAM_NAME": team, "PLAY_TYPE": play,
            "SIDE": side, "POSS": poss, "PTS": pts, "FGM": poss // 2, "FGA": poss, "GP": 10,
            "EFG_PCT": 0.5, **{**RATES, "SCORE_POSS_PCT": score}, "SHRINK_K": 400.0}


def test_parse_seasons_accepts_lists_and_separators():
    assert parse_seasons("2024-25, 2023-24") == ["2023-24", "2024-25"]
    assert parse_seasons("2023-24+2024-25") == ["2023-24", "2024-25"]
    assert parse_seasons(["2024-25", "2024-25"]) == ["2024-25"]
    assert pooled_label(["2024-25", "2023-24"]) == "2023-24+2024-25"


def test_pooled_ppp_is_total_points_over_total_possessions():
    team = pd.DataFrame([
        _row("2023-24", "TOR", 100, 120, score=0.6),
        _row("2024-25", "TOR", 300, 270, score=0.4),
        _row("2023-24", "BOS", 200, 200),
        _row("2024-25", "BOS", 200, 220),
    ])
    pooled, league = pool_seasons(team, ["2023-24", "2024-25"])
    tor = pooled[pooled.TEAM_ABBREVIATION.eq("TOR")].iloc[0]
    assert tor["SEASON"] == "2023-24+2024-25"
    assert tor["POSS"] == 400
    assert tor["PPP"] == pytest.approx(390 / 400)
    assert tor["SCORE_POSS_PCT"] == pytest.approx((0.6 * 100 + 0.4 * 300) / 400)
    assert tor["SHRINK_WEIGHT"] == pytest.approx(400 / (400 + 400))
    assert league.iloc[0]["PPP"] == pytest.approx((390 + 420) / 800)


def test_one_season_pools_to_itself():
    team = pd.DataFrame([_row("2024-25", "TOR", 300, 270), _row("2024-25", "BOS", 200, 220)])
    pooled, _ = pool_seasons(team, ["2024-25"])
    assert pooled.set_index("TEAM_ABBREVIATION").loc["TOR", "PPP"] == pytest.approx(0.9)


def test_unknown_seasons_are_rejected():
    team = pd.DataFrame([_row("2024-25", "TOR", 300, 270)])
    with pytest.raises(ValueError):
        pool_seasons(team, ["2019-20"])
