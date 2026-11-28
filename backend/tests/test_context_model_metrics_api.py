"""The Model Performance page can read the Context ML Stage 2 holdout metrics (SCRUM-988)."""
import pytest
from fastapi.testclient import TestClient

from application.api_coordination.app import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def local_data_api_mode(strict_auth_by_default, monkeypatch):
    monkeypatch.setenv("ALLOW_INSECURE_DEV_AUTH", "true")


def test_context_model_metrics_report_the_holdout_season():
    response = client.get("/metrics/context-model")
    assert response.status_code == 200
    body = response.json()
    assert body["test_season"] not in body["train_seasons"]
    scores = body["holdout"]["subsets"]["all"]
    assert set(scores) >= {"shot only (no game context)", "shot + game context (Stage 2)", "log_loss_gain_from_context"}
    gain = scores["log_loss_gain_from_context"]
    assert gain["ci95"][0] <= gain["mean"] <= gain["ci95"][1]
