"""API behaviour: validation, prediction and explanation."""

import pytest
from fastapi.testclient import TestClient

from app.main import app

VALID = {
    "person_age": 30,
    "person_income": 55000,
    "person_home_ownership": "RENT",
    "person_emp_length": 5,
    "loan_intent": "PERSONAL",
    "loan_grade": "B",
    "loan_amnt": 10000,
    "loan_int_rate": 11.0,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 6,
}
RISKY = VALID | {"person_income": 30000, "loan_grade": "D", "loan_int_rate": 15.5, "loan_amnt": 15000}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_page(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert "riskForm" in client.get("/").text


def test_prediction_is_consistent(client):
    body = client.post("/predict", json=VALID).json()
    assert 0 <= body["default_probability"] <= 1
    assert body["default_prediction"] == int(body["default_probability"] >= body["threshold"])
    assert body["result"] == ("High Risk" if body["default_prediction"] else "Low Risk")


def test_model_separates_safe_and_risky(client):
    safe = client.post("/predict", json=VALID | {"loan_grade": "A", "loan_int_rate": 7, "loan_amnt": 3000}).json()
    risky = client.post("/predict", json=RISKY).json()
    assert safe["result"] == "Low Risk"
    assert risky["result"] == "High Risk"


def test_every_input_is_explained_once(client):
    contributions = client.post("/predict", json=VALID).json()["contributions"]
    assert {c["feature"] for c in contributions} == set(VALID) | {"loan_percent_income"}
    assert len(contributions) == len(VALID) + 1
    impacts = [abs(c["impact"]) for c in contributions]
    assert impacts == sorted(impacts, reverse=True)


def test_ratio_is_derived_not_accepted(client):
    body = client.post("/predict", json=VALID | {"loan_percent_income": 0.9}).json()
    ratio = next(c["value"] for c in body["contributions"] if c["feature"] == "loan_percent_income")
    assert ratio == 0.18


@pytest.mark.parametrize(
    "change",
    [
        {"person_age": 17},
        {"person_age": 101},
        {"person_income": 0},
        {"loan_amnt": 499},
        {"loan_amnt": 35001},
        {"loan_int_rate": 0},
        {"person_home_ownership": "rent"},
        {"loan_grade": "H"},
        {"loan_intent": "CAR"},
        {"cb_person_default_on_file": "maybe"},
        {"person_age": 20, "person_emp_length": 10},
        {"person_age": 20, "person_emp_length": 1, "cb_person_cred_hist_length": 10},
        {"person_income": None},
    ],
)
def test_invalid_input_is_rejected(client, change):
    assert client.post("/predict", json=VALID | change).status_code == 422


def test_unusual_input_warns(client):
    assert client.post("/predict", json=VALID).json()["warnings"] == []
    warnings = client.post("/predict", json=VALID | {"person_income": 900000, "loan_int_rate": 20}).json()["warnings"]
    assert any("Annual income" in w for w in warnings)
    assert any("Grade B" in w for w in warnings)
