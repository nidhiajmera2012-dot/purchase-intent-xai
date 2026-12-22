import json

import pytest
from fastapi.testclient import TestClient

from src.api.main import app, create_app
from src.api.schemas import EXAMPLE

client = TestClient(app)


def test_health_answers():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_good_session_returns_a_full_answer():
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["purchase_score"] <= 1
    assert body["decision"] in ("send_nudge", "no_nudge")
    assert body["confidence"] in ("high", "medium", "low")
    assert len(body["top_reasons"]) == 5
    # the decision must agree with the threshold
    assert (body["purchase_score"] >= body["threshold"]) == (body["prediction"] == 1)


def test_reasons_are_sorted_by_size():
    body = client.post("/predict", json=EXAMPLE).json()
    sizes = [abs(r["shap"]) for r in body["top_reasons"]]
    assert sizes == sorted(sizes, reverse=True)


@pytest.mark.parametrize(
    "change",
    [
        {"ProductRelated_Duration": -5},  # negative time
        {"ExitRates": "high"},  # text in a number field
        {"ExitRates": 1.5},  # a rate above 1
        {"Administrative": -1},  # negative count
        {"Month": ""},  # empty category
    ],
)
def test_bad_input_gives_422(change):
    response = client.post("/predict", json={**EXAMPLE, **change})
    assert response.status_code == 422


def test_missing_field_gives_422_and_names_the_field():
    session = {k: v for k, v in EXAMPLE.items() if k != "Browser"}
    response = client.post("/predict", json=session)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "Browser"]


def test_infinity_and_nan_are_rejected():
    for bad in ("Infinity", "NaN"):
        body = json.dumps(EXAMPLE).replace("1500.0", bad)
        response = client.post(
            "/predict", content=body, headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422


def test_unknown_category_does_not_crash():
    session = {**EXAMPLE, "Browser": 999, "Month": "Jan", "VisitorType": "Alien"}
    response = client.post("/predict", json=session)
    assert response.status_code == 200
    assert 0 <= response.json()["purchase_score"] <= 1


def test_extra_field_is_ignored():
    response = client.post("/predict", json={**EXAMPLE, "PageValues": 99.0})
    assert response.status_code == 200


def test_engaged_visitor_scores_higher_than_bouncer():
    engaged = {**EXAMPLE, "ProductRelated": 80, "ProductRelated_Duration": 3000.0}
    bouncer = {
        **EXAMPLE,
        "Administrative": 0,
        "Administrative_Duration": 0.0,
        "ProductRelated": 1,
        "ProductRelated_Duration": 5.0,
        "ExitRates": 0.2,
        "BounceRates": 0.2,
    }
    high = client.post("/predict", json=engaged).json()["purchase_score"]
    low = client.post("/predict", json=bouncer).json()["purchase_score"]
    assert high > low


def test_missing_model_file_gives_a_clear_error():
    with pytest.raises(RuntimeError, match="train_final"):
        create_app("models/does_not_exist.joblib")
