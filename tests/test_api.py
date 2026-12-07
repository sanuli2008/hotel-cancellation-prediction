"""
API tests. Run from the project root:
    pytest -v
"""

import pytest
from fastapi.testclient import TestClient

from api.main import MODEL_PATH, app

client = TestClient(app)
needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="Train the model first")


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@needs_model
def test_predict_default_booking():
    response = client.post("/predict", json={})
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["cancel_probability"] <= 1
    assert body["risk_level"] in {"Low", "Medium", "High"}
    assert body["revenue_at_risk"] <= body["booking_revenue"]


@needs_model
def test_non_refundable_long_lead_time_is_riskier():
    safe = client.post("/predict", json={"lead_time": 5, "total_of_special_requests": 2}).json()
    risky = client.post("/predict", json={"lead_time": 300, "deposit_type": "Non Refund"}).json()
    assert risky["cancel_probability"] > safe["cancel_probability"]


@needs_model
def test_batch_predict():
    response = client.post("/predict/batch", json=[{}, {"lead_time": 200}])
    assert response.status_code == 200
    assert len(response.json()) == 2


def test_invalid_input_rejected():
    response = client.post("/predict", json={"lead_time": -5, "hotel": "Beach Villa"})
    assert response.status_code == 422
