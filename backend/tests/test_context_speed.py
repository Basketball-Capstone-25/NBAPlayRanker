"""Context ML speed (SCRUM-989): warm requests within 1 s at p95, no table rebuild on first use."""
import time

import pytest
from fastapi.testclient import TestClient

from application.api_coordination import app as app_module
from domain.context_ml_recommendation import ml_context_recommender as context


@pytest.fixture(autouse=True)
def local_data_api_mode(strict_auth_by_default, monkeypatch):
    monkeypatch.setenv("ALLOW_INSECURE_DEV_AUTH", "true")


def _situation(opp, margin, period, clock):
    season = app_module.RECOMMENDATION_SEASONS[-1]
    return {"season": season, "our": "TOR", "opp": opp, "margin": margin,
            "period": period, "time_remaining": clock, "k": 5}


def test_context_ml_reuses_the_tables_the_app_loaded():
    assert context._rec is app_module.rec


def test_warm_context_requests_meet_the_one_second_target():
    client = TestClient(app_module.app)
    cases = [_situation("BOS", -3, 4, 30), _situation("MIA", 0, 2, 360), _situation("DEN", 4, 5, 60)]
    assert client.get("/rank-plays/context-ml", params=cases[0]).status_code == 200
    times = []
    for _ in range(4):
        for params in cases:
            start = time.perf_counter()
            response = client.get("/rank-plays/context-ml", params=params)
            times.append(time.perf_counter() - start)
            assert response.status_code == 200
    times.sort()
    p95 = times[int(0.95 * len(times)) - 1]
    assert p95 < 1.0, f"p95 {p95:.3f}s"
