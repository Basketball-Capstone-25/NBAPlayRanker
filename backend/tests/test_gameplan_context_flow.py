"""Parser → HTTP contract → real context adjustments, using a fixed matchup table."""
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from application.api_coordination.app import app
from domain.context_ml_recommendation import ml_context_recommender as ranker

client = TestClient(app)
MATCHUP = {"season": "2024-25", "our": "TOR", "opp": "BOS", "k": 3}


@pytest.fixture(autouse=True)
def fixed_matchup(strict_auth_by_default, monkeypatch):
    monkeypatch.setenv("ALLOW_INSECURE_DEV_AUTH", "true")
    # The endpoint and context adjustment code are real. Keep the learned
    # season estimates fixed so condition effects can be checked exactly.
    monkeypatch.setattr(ranker, "build_ml_matchup_table", lambda **kwargs: pd.DataFrame({
        "PLAY_TYPE": ["Spotup", "Postup", "Cut"],
        "PLAY_FAMILY": ["spot_up", "post_up", "cut"],
        "PPP_ML_BLEND": [1.0, 1.0, 1.0], "PPP_BASELINE": [1.0, 1.0, 1.0],
        "EFG_PCT_OFF": [0.55, 0.45, 0.6], "TOV_POSS_PCT_OFF": [0.1, 0.1, 0.1],
        "FGA": [160, 120, 100], "FGM": [70, 54, 60], "POSS_OFF": [200, 150, 120],
    }))


def request_rank(context, coaching=None):
    params = {**MATCHUP, **{key: context[key] for key in ["margin", "period", "time_remaining"]}}
    if coaching is not None:
        params["coaching"] = json.dumps(coaching)
    return client.get("/rank-plays/context-ml", params=params)


def test_first_and_second_requests_use_the_same_parsed_context():
    parsed = client.post("/nlp/parse", json={"text": "Q4 down 5 with 0:28 left", "defaults": {"margin": -2, "period": 4, "time_remaining": 180}})
    assert parsed.status_code == 200
    context = parsed.json()["context"]
    first = request_rank(context)
    second = request_rank(context)
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert first.json()["margin"] == -5
    assert first.json()["period"] == 4
    assert first.json()["time_remaining_period_sec"] == 28
    assert all("Q4 0:28, down 5" in row["RATIONALE"] for row in first.json()["rankings"])


def test_need_a_three_ranks_by_the_models_chance_of_a_made_three():
    """SCRUM-988: the condition is answered by the shot model, not by a hand-set bonus."""
    situation = {"margin": -3, "period": 4, "time_remaining": 28}
    normal = request_rank(situation).json()
    changed = request_rank(situation, {"need3": True}).json()
    threes = [row["THREES_PER_POSS"] for row in changed["rankings"]]
    assert threes == sorted(threes, reverse=True)
    assert changed["rankings"][0]["PLAY_TYPE"] == "Spotup"
    assert changed["rankings"][0]["CONDITIONS_APPLIED"]
    before = {row["PLAY_TYPE"]: row["PPP_CONTEXT"] for row in normal["rankings"]}
    assert all(row["PPP_CONTEXT"] == pytest.approx(before[row["PLAY_TYPE"]]) for row in changed["rankings"])


def test_conditions_the_data_cannot_answer_are_noted_only():
    situation = {"margin": -3, "period": 4, "time_remaining": 28}
    normal = request_rank(situation).json()
    changed = request_rank(situation, {"vs_switching": True}).json()
    assert [r["PLAY_TYPE"] for r in changed["rankings"]] == [r["PLAY_TYPE"] for r in normal["rankings"]]
    assert all("vs_switching" in r["CONDITIONS_NOTED"] for r in changed["rankings"])


def test_ot_survives_parser_to_ranker_and_rejects_an_invalid_clock():
    parsed = client.post("/nlp/parse", json={"text": "OT down 2 with 0:28 left"})
    context = parsed.json()["context"]
    result = request_rank(context)
    assert result.status_code == 200
    assert context["period"] == result.json()["period"] == 5
    assert result.json()["time_remaining_period_sec"] == 28
    assert request_rank({**context, "time_remaining": 301}).status_code == 422
    adjusted = client.post("/nlp/parse", json={"text": "OT down 2 with 6:00 left"}).json()
    assert adjusted["context"]["period"] == 5
    assert adjusted["context"]["time_remaining"] == 300
    assert any("300 seconds" in warning for warning in adjusted["warnings"])


@pytest.mark.parametrize("coaching", [{"need3": "yes"}, {"defense_style": "unknown"}, {"period": 1}, {"arbitrary": True}, {"shot_clock": 25}])
def test_invalid_conditions_are_rejected_instead_of_silently_ignored(coaching):
    assert request_rank({"margin": -3, "period": 4, "time_remaining": 28}, coaching).status_code == 422


def test_baseline_rationale_discloses_missing_context_for_every_row():
    result = client.get("/rank-plays/baseline", params={**MATCHUP, "k": 5})
    assert result.status_code == 200
    rows = result.json()["rankings"]
    assert len(rows) == 5
    assert all("score margin, period and clock do not affect this baseline ranking" in row["RATIONALE"] for row in rows)
    assert all("Shrink weight" in row["RATIONALE"] for row in rows)


@pytest.mark.parametrize("source, family", [("Spotup", "spot_up"), ("OffScreen", "off_screen"), ("PRBallHandler", "ball_screen"), ("PRRollMan", "ball_screen")])
def test_source_play_names_have_a_supported_context_family(source, family):
    assert ranker._play_family(source) == family


def test_each_ranked_play_carries_its_best_shot_zone():
    """SCRUM-795: the Context ML list shows a shot zone for every play."""
    from domain.baseline_recommendation.playtype_zones import best_shot_zone

    rows = request_rank({"margin": -3, "period": 4, "time_remaining": 28}).json()["rankings"]
    assert len(rows) == 3
    for row in rows:
        assert row["SHOT_ZONE"] == best_shot_zone(row["PLAY_TYPE"])
        assert row["SHOT_ZONE"].strip()


def test_quick_call_endpoint_is_gone():
    """SCRUM-795: Quick-Call Mode was folded into Context ML."""
    assert not [route.path for route in app.routes if "quick-call" in getattr(route, "path", "")]
